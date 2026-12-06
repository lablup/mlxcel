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

//! Real-model parity tests for the diffusion samplers, `ar_weight` mixing and
//! self-speculative decoding (#3792) against mlx-vlm 0.8.1.
//!
//! The reference is `testdata/mlx_vlm_reference_followups.json`, written by
//! `scripts/nld_oracle_trace.py` on the bf16
//! `nvidia/Nemotron-Labs-Diffusion-3B` with `MLX_ENABLE_TF32=0`, which
//! changes the reference's output (see the script). The tests below gave the
//! same tallies with the variable at 0 and unset:
//!
//! ```text
//! MLX_ENABLE_TF32=0 MLXCEL_NLD_MODEL=<checkpoint> cargo test --profile test-fast \
//!   --features cuda --lib models::nemotron_labs_diffusion::tests::real_model \
//!   -- --ignored --test-threads=1 --nocapture
//! ```
//!
//! As PR #3759 found for the `native` sampler, bf16 confidences only take a
//! few dozen levels and one ulp of a logit moves a confidence a level, so
//! free-running output is not comparable. The tests are teacher-forced: each
//! reference canvas is fed to mlxcel and the decisions on it are compared.

use std::collections::BTreeMap;

use mlxcel_core::dtype;
use serde_json::{Value, json};

use super::linear_spec::accept_length;
use super::tests::{head_pick, ids};
use super::{
    NemotronLabsDiffusionModel, NldAttention, NldGenerateOptions, NldSampler, NldSpecRound,
    NldStepTrace,
};

const FOLLOWUPS_FIXTURE: &str = include_str!("testdata/mlx_vlm_reference_followups.json");

/// A different token is allowed only where the reference's top two logits
/// are this close (two bf16 ulps at the logits' magnitude), as in PR #3759.
const TIE: f32 = 0.25;

/// Teacher-forced steps whose reveals may differ from the reference's, per
/// diffusion run (fixture order: `fixed` 1 and 4, `confidence_threshold_ref`,
/// `confidence_threshold_bound`, `cumulative_error`, `native` with
/// `ar_weight`) and prompt: three more than the larger of two measurements,
/// on this tree (0/0/2/0, 0/1/2/4, 0/0/2/4, 0/2/1/2, 0/0/2/4, 1/1/4/4) and
/// before main's CUDA RoPE kernel change, #3813 (0/1/5/0, 0/1/6/4, 0/1/6/4,
/// 0/3/0/2, 0/1/6/4, 1/1/2/3). Every such step has a confidence that
/// differs from the reference's, so these are the bf16 level flips PR #3759
/// describes, not rule differences: the rule itself is asserted exactly on
/// the reference's own confidences.
const MAX_DIFFERING_REVEAL_STEPS: [[usize; 4]; 6] = [
    [3, 4, 8, 3],
    [3, 4, 9, 7],
    [3, 4, 9, 7],
    [3, 6, 4, 5],
    [3, 4, 9, 7],
    [4, 4, 7, 7],
];

/// A confidence may sit this far from the reference's in log space: three
/// bf16 levels plus the rounding of `exp` (measured at most 0.311).
const CONFIDENCE_GAP: f32 = 0.375 + 1.0 / 128.0;

/// A diffusion token or a head pick that differs from the reference's away
/// from a reference near-tie must still be this close to mlxcel's own top
/// logit: the reference's token is at most this far below mlxcel's pick in
/// mlxcel's logits (two bf16 ulps, as [`TIE`]). Verify rows and the draft
/// rows a round accepted get no such allowance: they differ only at a
/// reference near-tie. Draft rows past the accepted count get
/// [`DRAFT_ROW_GAP`].
///
/// Why the reference margin alone is not enough: the bf16 rounding of an NLD
/// forward on CUDA is not mlx-vlm's, and a position whose reference margin
/// is just past [`TIE`] can flip where mlxcel's own top two logits are close.
/// Under #3813's unfused RoPE one diffusion position (prompt 1, past the EOS,
/// reference margin 0.375) flipped at an own gap of 0.000; with the RoPE FMA
/// sequence restored (#3825) no diffusion token or head pick needs the
/// allowance. The float32 cross-check,
/// `real_model_followups_match_mlx_vlm_end_to_end_in_f32`, stays identical
/// end to end, so these are rounding flips, not rule differences. Each run's
/// count of differences admitted this way is capped by
/// [`MAX_OWN_GAP_DIFFERENCES`] and [`MAX_OWN_GAP_DRAFT_ROWS`].
const OWN_LOGIT_GAP: f32 = 0.25;

/// A draft row past the round's accepted count that differs from the
/// reference's away from a reference near-tie must put the reference's
/// token at most this far below mlxcel's pick in mlxcel's logits: three bf16
/// levels, as [`CONFIDENCE_GAP`]. These rows are rejected by the round, so
/// they never reach the output. Measured at most 0.3125 (prompt 2, round 7,
/// row 5) with the RoPE FMA sequence restored (#3825).
const DRAFT_ROW_GAP: f32 = 0.375;

/// Diffusion tokens and head picks per run (order as
/// [`MAX_DIFFERING_REVEAL_STEPS`]) that differ from the reference's off a
/// reference near-tie and are admitted by [`OWN_LOGIT_GAP`]: the measured
/// count with the RoPE FMA sequence restored (#3825) plus two, the same
/// with `MLX_ENABLE_TF32=0` and unset. Measured: 0 in every run (under
/// #3813's unfused RoPE it was 1 for the first five runs of prompt 1).
const MAX_OWN_GAP_DIFFERENCES: [[usize; 4]; 6] = [[2; 4]; 6];

/// Draft rows past the accepted count (and the prefill head pick) per
/// self-speculative run and prompt admitted by [`DRAFT_ROW_GAP`] and
/// [`OWN_LOGIT_GAP`]: the measured count with the RoPE FMA sequence restored
/// (#3825) plus two, the same with `MLX_ENABLE_TF32=0` and unset. Measured:
/// 1 draft row of 137 on prompt 2 (own gap 0.3125) and 2 of 156 on prompt 4
/// (own gap at most 0.125), all past the accepted count, no prefill head
/// pick, 0 elsewhere.
const MAX_OWN_GAP_DRAFT_ROWS: [usize; 4] = [2, 3, 2, 4];

fn fixture() -> Value {
    serde_json::from_str(FOLLOWUPS_FIXTURE).expect("fixture is JSON")
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .expect("float list")
        .iter()
        .map(|x| x.as_f64().expect("float") as f32)
        .collect()
}

/// `row -> margin` for the rows of a sample the reference recorded as close.
fn near_ties(v: &Value) -> BTreeMap<usize, f32> {
    v.as_array()
        .map(|pairs| {
            pairs
                .iter()
                .map(|pair| {
                    (
                        pair[0].as_u64().expect("row") as usize,
                        pair[1].as_f64().expect("margin") as f32,
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

fn is_tie(ties: &BTreeMap<usize, f32>, row: usize) -> bool {
    ties.get(&row).is_some_and(|&margin| margin <= TIE)
}

fn bf16(values: &[f32]) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(values, &[values.len() as i32]),
        dtype::BFLOAT16,
    )
}

/// Engine options for a fixture run: the oracle's `BASE_KWARGS` plus the
/// run's own parameters.
fn run_options(fixture: &Value, params: &Value) -> NldGenerateOptions {
    let kwargs = &fixture["kwargs"];
    let sampler = params["sampler"]
        .as_str()
        .map(|name| NldSampler::parse(name).unwrap().unwrap());
    NldGenerateOptions {
        max_new_tokens: kwargs["gen_length"].as_u64().unwrap() as usize,
        block_length: kwargs["block_length"].as_u64().unwrap() as usize,
        steps: Some(kwargs["steps"].as_u64().unwrap() as usize),
        threshold: Some(kwargs["threshold"].as_f64().unwrap() as f32),
        min_threshold: Some(kwargs["min_threshold"].as_f64().unwrap() as f32),
        sampler,
        num_to_transfer: params["num_to_transfer"].as_u64().unwrap_or(1) as usize,
        ar_weight: params["ar_weight"].as_f64().unwrap_or(0.0) as f32,
        ..NldGenerateOptions::default()
    }
}

fn label(run: &Value) -> String {
    let params = &run["params"];
    match run["kind"].as_str().unwrap() {
        "linear_spec" => "linear_spec".to_string(),
        "ar_weight" => format!("native ar_weight={}", params["ar_weight"]),
        _ => match params.get("num_to_transfer") {
            Some(n) => format!("{} n={n}", params["sampler"].as_str().unwrap()),
            None => params["sampler"].as_str().unwrap().to_string(),
        },
    }
}

fn load_model(var: &str) -> NemotronLabsDiffusionModel {
    let dir = std::env::var(var).unwrap_or_else(|_| panic!("{var} is not set"));
    NemotronLabsDiffusionModel::load(&dir).unwrap()
}

/// The reference's tokens without the EOS it keeps at the end.
fn without_eos(model: &NemotronLabsDiffusionModel, tokens: &[i32]) -> Vec<i32> {
    match tokens.split_last() {
        Some((last, rest)) if model.eos_token_ids.contains(last) => rest.to_vec(),
        _ => tokens.to_vec(),
    }
}

fn ids_of(tokens: &mlxcel_core::MlxArray) -> Vec<i32> {
    let tokens = mlxcel_core::astype(tokens, dtype::INT32);
    mlxcel_core::eval(&tokens);
    mlxcel_core::array_to_raw_bytes(&tokens)
        .chunks_exact(4)
        .map(|b| i32::from_ne_bytes(b.try_into().unwrap()))
        .collect()
}

/// How far below mlxcel's pick `got` its own logits put the reference's
/// token `want`, in row `row` of `logits` `[1, R, vocab]`.
fn own_gap(
    model: &NemotronLabsDiffusionModel,
    logits: &mlxcel_core::MlxArray,
    row: usize,
    got: i32,
    want: i32,
) -> f32 {
    let r = row as i32;
    let row_logits = super::tests::host_f32(&mlxcel_core::slice(
        logits,
        &[0, r, 0],
        &[1, r + 1, model.vocab_size],
    ));
    row_logits[got as usize] - row_logits[want as usize]
}

/// How a head pick that differs from the reference's is explained.
#[derive(Clone, Copy, PartialEq)]
enum HeadDifference {
    /// The reference's top-1/top-2 margin is at most [`TIE`].
    Tie,
    /// Off a reference near-tie, mlxcel's own logits put the reference's
    /// token this far below its pick, within [`OWN_LOGIT_GAP`].
    OwnGap(f32),
    /// As `OwnGap`, but farther than [`OWN_LOGIT_GAP`].
    Unexplained(f32),
}

fn head_difference(
    model: &NemotronLabsDiffusionModel,
    hidden: &mlxcel_core::MlxArray,
    got: i32,
    want: i32,
    margin: &Value,
) -> HeadDifference {
    if margin.as_f64().is_some_and(|m| m as f32 <= TIE) {
        return HeadDifference::Tie;
    }
    let logits = super::tests::last_row_logits(model, hidden);
    let gap = own_gap(model, &logits, 0, got, want);
    if gap <= OWN_LOGIT_GAP {
        HeadDifference::OwnGap(gap)
    } else {
        HeadDifference::Unexplained(gap)
    }
}

fn equal_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[derive(Default)]
struct DiffusionTally {
    steps: usize,
    identical_steps: usize,
    differing_reveal_steps: usize,
    threshold_straddles: usize,
    other_reveals: usize,
    tie_order_steps: usize,
    scored: usize,
    token_differences: usize,
    token_differences_off_tie: usize,
    max_token_gap: f32,
    confidences: usize,
    exact_confidences: usize,
    max_log_gap: f32,
    head_picks: usize,
    head_differences: usize,
    head_ties: usize,
    head_differences_off_tie: usize,
    max_head_gap: f32,
}

impl DiffusionTally {
    fn count_head(&mut self, difference: HeadDifference) {
        self.head_differences += 1;
        match difference {
            HeadDifference::Tie => self.head_ties += 1,
            HeadDifference::OwnGap(gap) | HeadDifference::Unexplained(gap) => {
                self.head_differences_off_tie += 1;
                self.max_head_gap = self.max_head_gap.max(gap);
            }
        }
    }
}

/// Replay one reference diffusion run teacher-forced. Returns the tally and
/// the failures found.
fn replay_diffusion(
    model: &NemotronLabsDiffusionModel,
    prompt: &[i32],
    run: &Value,
    options: &NldGenerateOptions,
    name: &str,
) -> (DiffusionTally, Vec<String>) {
    let mut tally = DiffusionTally::default();
    let mut failures = Vec::new();
    let settings = model.resolve_diffusion_settings(options).unwrap();
    let mask = model.mask_token_id;
    let cut = mlxcel_core::item_f32(&mlxcel_core::astype(
        &mlxcel_core::full_f32(&[], settings.rule.threshold, dtype::BFLOAT16),
        dtype::FLOAT32,
    ));
    let events = run["trace"].as_array().unwrap();

    let mut caches = model.make_diffusion_caches();
    let hidden = model.prefill(prompt, &mut caches, settings.attention);
    let (first, _) = head_pick(model, &hidden, options);
    tally.head_picks += 1;
    let want_first = run["first_token"].as_i64().unwrap() as i32;
    if first != want_first {
        let difference = head_difference(model, &hidden, first, want_first, &run["first_margin"]);
        tally.count_head(difference);
        if let HeadDifference::Unexplained(gap) = difference {
            failures.push(format!(
                "{name}: the prefill head picked {first}, reference {want_first} ({gap} logits below, no near-tie)"
            ));
        }
    }

    for (index, event) in events.iter().enumerate() {
        let canvas = ids(&event["canvas"]);
        match event["kind"].as_str().unwrap() {
            "commit" => {
                let x = mlxcel_core::from_slice_i32(&canvas, &[1, canvas.len() as i32]);
                let hidden = model.hidden_append(&x, &mut caches, settings.attention);
                for cache in &caches {
                    cache.eval_state();
                }
                let (next, _) = head_pick(model, &hidden, options);
                tally.head_picks += 1;
                let want_next = event["next"].as_i64().unwrap() as i32;
                if next != want_next {
                    let difference =
                        head_difference(model, &hidden, next, want_next, &event["next_margin"]);
                    tally.count_head(difference);
                    if let HeadDifference::Unexplained(gap) = difference {
                        failures.push(format!(
                            "{name}: after block {} the head picked {next}, reference {want_next} ({gap} logits below, no near-tie)",
                            event["block"]
                        ));
                    }
                }
            }
            "denoise" => {
                tally.steps += 1;
                let block = event["block"].as_u64().unwrap();
                let after = events[index + 1..]
                    .iter()
                    .find(|e| e["block"].as_u64() == Some(block))
                    .map(|e| ids(&e["canvas"]))
                    .expect("a denoise step is followed by its block's next canvas");
                let masked: Vec<i32> = (0..canvas.len())
                    .filter(|&j| canvas[j] == mask)
                    .map(|j| j as i32)
                    .collect();
                let want_tokens = ids(&event["tokens"]);
                assert_eq!(masked.len(), want_tokens.len(), "{name} step {index}");
                let want_reveal: Vec<bool> =
                    masked.iter().map(|&j| after[j as usize] != mask).collect();
                let want_conf =
                    (!event["confidence"].is_null()).then(|| floats(&event["confidence"]));
                let ties = near_ties(&event["near_ties"]);

                // The rule on the reference's own confidences: exact, up to
                // the order the reference's argsort gave equal confidences.
                if let Some(conf) = &want_conf {
                    let ruled = settings.rule.select(&bf16(conf), conf, false);
                    if ruled != want_reveal {
                        let levels = |reveal: &[bool]| {
                            let mut kept: Vec<u32> = conf
                                .iter()
                                .zip(reveal)
                                .filter(|(_, r)| **r)
                                .map(|(c, _)| c.to_bits())
                                .collect();
                            kept.sort_unstable();
                            kept
                        };
                        if levels(&ruled) == levels(&want_reveal) {
                            tally.tie_order_steps += 1;
                        } else {
                            failures.push(format!(
                                "{name} step {index}: the rule on the reference confidences {conf:?} reveals {ruled:?}, reference {want_reveal:?}"
                            ));
                        }
                    }
                }

                let outcome = model.denoise_step(
                    &canvas,
                    &masked,
                    &caches,
                    &settings,
                    options,
                    want_conf.is_none(),
                );
                tally.scored += masked.len();
                // The step's logits, recomputed only for a difference that
                // is not at a reference near-tie.
                let mut step_logits = None;
                for (row, (&got, &want)) in outcome.tokens.iter().zip(&want_tokens).enumerate() {
                    if got != want {
                        tally.token_differences += 1;
                        if !is_tie(&ties, row) {
                            let logits = step_logits.get_or_insert_with(|| {
                                let x =
                                    mlxcel_core::from_slice_i32(&canvas, &[1, canvas.len() as i32]);
                                let hidden = model.denoise_hidden(
                                    &x,
                                    &caches,
                                    settings.attention,
                                    settings.ar_weight,
                                );
                                let rows =
                                    mlxcel_core::from_slice_i32(&masked, &[masked.len() as i32]);
                                model.project(&mlxcel_core::take(&hidden, &rows, 1))
                            });
                            let gap = own_gap(model, logits, row, got, want);
                            tally.token_differences_off_tie += 1;
                            tally.max_token_gap = tally.max_token_gap.max(gap);
                            if gap > OWN_LOGIT_GAP {
                                failures.push(format!(
                                    "{name} step {index}: position {} chose {got}, reference {want} ({gap} logits below, no near-tie)",
                                    masked[row]
                                ));
                            }
                        }
                    }
                }
                let Some(want_conf) = want_conf else {
                    assert!(outcome.confidence.is_none());
                    tally.identical_steps += usize::from(outcome.tokens == want_tokens);
                    continue;
                };
                let got_conf = outcome
                    .confidence
                    .expect("a comparing step has confidences");
                // The confidence keeps the logits' dtype: every value is a
                // bf16 value.
                let rounded = super::tests::host_f32(&bf16(&got_conf));
                assert_eq!(
                    rounded, got_conf,
                    "{name} step {index}: confidence is not bf16"
                );
                for (&got, &want) in got_conf.iter().zip(&want_conf) {
                    tally.confidences += 1;
                    tally.exact_confidences += usize::from(got == want);
                    if got > 0.0 && want > 0.0 {
                        tally.max_log_gap = tally.max_log_gap.max((got.ln() - want.ln()).abs());
                    }
                }
                if outcome.reveal == want_reveal {
                    tally.identical_steps += usize::from(outcome.tokens == want_tokens);
                    continue;
                }
                tally.differing_reveal_steps += 1;
                if got_conf == want_conf {
                    // Same confidences, different reveals: only the order of
                    // equal confidences can explain it, and it was counted.
                    let ruled = settings.rule.select(&bf16(&want_conf), &want_conf, false);
                    if ruled != outcome.reveal {
                        failures.push(format!(
                            "{name} step {index}: identical confidences reveal differently"
                        ));
                    }
                    continue;
                }
                for (row, (&got, &want)) in outcome.reveal.iter().zip(&want_reveal).enumerate() {
                    if got != want {
                        if (got_conf[row] >= cut) != (want_conf[row] >= cut) {
                            tally.threshold_straddles += 1;
                        } else {
                            tally.other_reveals += 1;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    (tally, failures)
}

#[derive(Default)]
struct SpecTally {
    rounds: usize,
    identical_rounds: usize,
    draft_rows: usize,
    draft_differences: usize,
    draft_differences_off_tie: usize,
    /// Of those, the ones before the round's accepted count (failures).
    accepted_draft_differences_off_tie: usize,
    /// Prefill head picks off a reference near-tie.
    head_differences_off_tie: usize,
    max_draft_gap: f32,
    verify_rows: usize,
    verify_differences: usize,
    verify_differences_off_tie: usize,
    accepted_differences: usize,
}

/// Replay one reference self-speculative run teacher-forced: every round
/// starts from the reference's cache state and reads the reference's draft
/// canvas.
fn replay_linear_spec(
    model: &NemotronLabsDiffusionModel,
    prompt: &[i32],
    run: &Value,
    options: &NldGenerateOptions,
    name: &str,
) -> (SpecTally, Vec<String>) {
    let mut tally = SpecTally::default();
    let mut failures = Vec::new();
    let lora = model.draft_lora().unwrap();
    let mask = model.mask_token_id;
    let mut caches = model.make_diffusion_caches();
    let hidden = model.prefill(prompt, &mut caches, NldAttention::Fast);
    let (first, _) = head_pick(model, &hidden, options);
    let want_first = run["first_token"].as_i64().unwrap() as i32;
    if first != want_first {
        let difference = head_difference(model, &hidden, first, want_first, &run["first_margin"]);
        tally.head_differences_off_tie += usize::from(difference != HeadDifference::Tie);
        if let HeadDifference::Unexplained(gap) = difference {
            failures.push(format!(
                "{name}: the prefill head picked {first}, reference {want_first} ({gap} logits below, no near-tie)"
            ));
        }
    }
    let mut total = 1usize;
    for (index, round) in run["trace"].as_array().unwrap().iter().enumerate() {
        tally.rounds += 1;
        let canvas = ids(&round["draft_canvas"]);
        let len = canvas.len();
        let want_verify = ids(&round["verify_tokens"]);
        let want_accepted = round["accepted"].as_u64().unwrap() as usize;
        let mut identical = true;

        if len > 1 {
            let mut block = vec![mask; len];
            block[0] = canvas[0];
            let x = mlxcel_core::from_slice_i32(&block, &[1, len as i32]);
            let logits = model.project(&model.hidden_draft(&x, &caches, lora));
            let (tokens, _) = model.choose(&logits, options, false);
            let draft = ids_of(&tokens);
            let ties = near_ties(&round["draft_near_ties"]);
            for row in 1..len {
                tally.draft_rows += 1;
                if draft[row] != canvas[row] {
                    tally.draft_differences += 1;
                    identical = false;
                    if !is_tie(&ties, row) {
                        let gap = own_gap(model, &logits, row, draft[row], canvas[row]);
                        tally.draft_differences_off_tie += 1;
                        tally.max_draft_gap = tally.max_draft_gap.max(gap);
                        // The rows before the accepted count are the ones
                        // the round reproduced: no relaxation there.
                        if row < want_accepted {
                            tally.accepted_draft_differences_off_tie += 1;
                            failures.push(format!(
                                "{name} round {index}: accepted draft row {row} is {}, reference {} (no near-tie)",
                                draft[row], canvas[row]
                            ));
                        } else if gap > DRAFT_ROW_GAP {
                            failures.push(format!(
                                "{name} round {index}: draft row {row} is {}, reference {} ({gap} logits below)",
                                draft[row], canvas[row]
                            ));
                        }
                    }
                }
            }
        }

        let offset_before = caches[0].offset;
        let x = mlxcel_core::from_slice_i32(&canvas, &[1, len as i32]);
        let logits = model.project(&model.hidden_append(&x, &mut caches, NldAttention::Fast));
        let (tokens, _) = model.choose(&logits, options, false);
        let verify = ids_of(&tokens);
        let ties = near_ties(&round["verify_near_ties"]);
        let mut tie_before_accept = false;
        for row in 0..len {
            tally.verify_rows += 1;
            if verify[row] != want_verify[row] {
                tally.verify_differences += 1;
                identical = false;
                // Verify rows decide the accepted count: no own-gap
                // allowance.
                if is_tie(&ties, row) {
                    tie_before_accept |= row <= want_accepted;
                } else {
                    tally.verify_differences_off_tie += 1;
                    failures.push(format!(
                        "{name} round {index}: verify row {row} is {}, reference {} (no near-tie)",
                        verify[row], want_verify[row]
                    ));
                }
            }
        }
        let accepted = accept_length(&verify, &canvas, options.max_new_tokens - total);
        if accepted != want_accepted {
            tally.accepted_differences += 1;
            identical = false;
            if !tie_before_accept {
                failures.push(format!(
                    "{name} round {index}: accepted {accepted}, reference {want_accepted}"
                ));
            }
        }
        tally.identical_rounds += usize::from(identical);

        // Continue from the reference's state.
        let excess = (len - want_accepted) as i32;
        for cache in caches.iter_mut() {
            if excess > 0 {
                cache.trim(excess);
            }
            cache.eval_state();
            assert_eq!(cache.offset, offset_before + want_accepted as i32);
        }
        total += want_accepted;
        mlxcel_core::clear_memory_cache();
    }
    (tally, failures)
}

/// Index of the first reference self-speculative token chosen at a near-tie.
fn first_spec_near_tie(run: &Value) -> usize {
    if run["first_margin"]
        .as_f64()
        .is_some_and(|m| m as f32 <= TIE)
    {
        return 0;
    }
    let mut total = 1usize;
    for round in run["trace"].as_array().unwrap() {
        let accepted = round["accepted"].as_u64().unwrap() as usize;
        let ties = near_ties(&round["verify_near_ties"]);
        if let Some(row) = (0..accepted).find(|&row| is_tie(&ties, row)) {
            return total + row;
        }
        total += accepted;
    }
    usize::MAX
}

/// Greedy tokens of mlxcel's autoregressive path, with each step's
/// top-1/top-2 logit margin.
fn greedy_ar(
    model: &NemotronLabsDiffusionModel,
    prompt: &[i32],
    count: usize,
) -> (Vec<i32>, Vec<f32>) {
    use mlxcel_core::generate::LanguageModel;
    let lm = model.language_model();
    let mut kv = lm.make_caches();
    let mut input = prompt.to_vec();
    let (mut tokens, mut margins) = (Vec::new(), Vec::new());
    while tokens.len() < count {
        let x = mlxcel_core::from_slice_i32(&input, &[1, input.len() as i32]);
        let logits = lm.forward(&x, &mut kv, None);
        let shape = mlxcel_core::array_shape(&logits);
        let last = mlxcel_core::slice(&logits, &[0, shape[1] - 1, 0], &[1, shape[1], shape[2]]);
        let top2 = super::tests::host_f32(&mlxcel_core::topk(&last, 2, -1));
        let token = mlxcel_core::item_i32(&mlxcel_core::astype(
            &mlxcel_core::argmax(&last, -1, false),
            dtype::INT32,
        ));
        tokens.push(token);
        margins.push((top2[0] - top2[1]).abs());
        input = vec![token];
        if model.eos_token_ids.contains(&token) {
            break;
        }
    }
    (tokens, margins)
}

fn free_run_diffusion(
    model: &NemotronLabsDiffusionModel,
    prompt: &[i32],
    options: &NldGenerateOptions,
) -> (Vec<i32>, usize) {
    let mut tokens = Vec::new();
    let mut steps = 0;
    model
        .generate_diffusion_traced(
            prompt,
            options,
            |t| {
                tokens.push(t);
                true
            },
            |event| steps += usize::from(matches!(event, NldStepTrace::Denoise { .. })),
        )
        .unwrap();
    (tokens, steps)
}

fn free_run_spec(
    model: &NemotronLabsDiffusionModel,
    prompt: &[i32],
    options: &NldGenerateOptions,
) -> (Vec<i32>, Vec<NldSpecRound>) {
    let mut tokens = Vec::new();
    let mut rounds = Vec::new();
    model
        .generate_linear_speculative_traced(
            prompt,
            options,
            |t| {
                tokens.push(t);
                true
            },
            |round| rounds.push(round.clone()),
        )
        .unwrap();
    (tokens, rounds)
}

/// Teacher-forced parity of the four new samplers, `native` with
/// `ar_weight = 0.5`, and self-speculative decoding with mlx-vlm on the bf16
/// checkpoint.
///
/// Diffusion runs, for every reference denoising step:
/// - the reveal rule applied to the reference's own confidences reveals the
///   reference's positions exactly, or the same number at each confidence
///   level (the reference's `argsort` ordered a tie differently; counted);
/// - from the reference's canvas and prefix, each masked position's chosen
///   token equals the reference's unless the reference's top-1/top-2 margin
///   there is at most 0.25 or mlxcel's own logits put the reference's token
///   within [`OWN_LOGIT_GAP`] of its pick, and the confidence is a bf16
///   value;
/// - a step whose reveals differ from the reference's has a confidence that
///   differs (a level flip), and each run has at most
///   [`MAX_DIFFERING_REVEAL_STEPS`] of them;
/// - the head's token after the prefill and after every reference commit
///   equals the reference's, under the same two allowances;
/// - each run has at most [`MAX_OWN_GAP_DIFFERENCES`] tokens and head picks
///   admitted by the own-gap allowance;
/// - every confidence is within [`CONFIDENCE_GAP`] of the reference's.
///
/// Self-speculative runs, for every reference round, from the reference's
/// cache state: the verify tokens and the draft tokens the round accepted
/// equal the reference's except at reference near-ties; a draft token past
/// the accepted count may also differ within [`DRAFT_ROW_GAP`], at most
/// [`MAX_OWN_GAP_DRAFT_ROWS`] per run; and the accepted count equals the
/// reference's unless a verify token differs at a near-tie at or before it.
/// Free-running, the tokens equal
/// the reference's up to its first near-tie and mlxcel's own greedy
/// autoregressive tokens up to their first near-tie.
///
/// Set `MLXCEL_NLD_MODEL` to the checkpoint directory. With
/// `MLXCEL_NLD_DUMP_DIR` set, the tallies are written to
/// `followups_report.json`.
///
/// The `#[test]` is `tests::real_model_followups_match_mlx_vlm_teacher_forced`,
/// beside the PR #3759 test, so one `tests::real_model` filter runs both.
pub(super) fn teacher_forced_followups() {
    let model = load_model("MLXCEL_NLD_MODEL");
    let fixture = fixture();
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 4);
    let mut failures = Vec::new();
    let mut report = Vec::new();
    for (case_index, case) in cases.iter().enumerate() {
        let prompt = ids(&case["prompt_ids"]);
        let (own_ar, own_margins) = greedy_ar(&model, &prompt, 96);
        let mut diffusion_index = 0;
        for run in case["runs"].as_array().unwrap() {
            let name = format!("prompt {} {}", case_index + 1, label(run));
            let options = run_options(&fixture, &run["params"]);
            let want = ids(&run["tokens"]);
            if run["kind"] == "linear_spec" {
                let (tally, found) = replay_linear_spec(&model, &prompt, run, &options, &name);
                failures.extend(found);
                let (tokens, rounds) = free_run_spec(&model, &prompt, &options);
                let want = without_eos(&model, &want);
                let reference_equal = equal_prefix(&tokens, &want);
                let reference_tie = first_spec_near_tie(run).min(want.len());
                if reference_equal < reference_tie.min(tokens.len()) {
                    failures.push(format!(
                        "{name}: free-running tokens leave the reference at {reference_equal}, before its first near-tie at {reference_tie}"
                    ));
                }
                let own = without_eos(&model, &own_ar);
                let own_equal = equal_prefix(&tokens, &own);
                let own_tie = own_margins
                    .iter()
                    .position(|&m| m <= TIE)
                    .unwrap_or(usize::MAX)
                    .min(own.len());
                if own_equal < own_tie.min(tokens.len()) {
                    failures.push(format!(
                        "{name}: free-running tokens leave mlxcel's own AR tokens at {own_equal}, before their first near-tie at {own_tie}"
                    ));
                }
                let own_gap_rows = tally.draft_differences_off_tie
                    - tally.accepted_draft_differences_off_tie
                    + tally.head_differences_off_tie;
                let cap = MAX_OWN_GAP_DRAFT_ROWS[case_index];
                if own_gap_rows > cap {
                    failures.push(format!(
                        "{name}: {own_gap_rows} draft rows and head picks differ off a near-tie, cap {cap}"
                    ));
                }
                let accepted: Vec<usize> = rounds.iter().map(|r| r.accepted).collect();
                eprintln!(
                    "{name}: rounds identical {}/{}, draft rows differing {}/{} ({} off a near-tie, {} of them accepted rows, max gap {:.3}), prefill head picks off a near-tie {}, verify rows differing {}/{} ({} off a near-tie), accepted differing {}; free-running {} tokens in {} rounds (reference {} in {}), equal to the reference for {reference_equal} (first near-tie {reference_tie}), to own AR for {own_equal} (first near-tie {own_tie})",
                    tally.identical_rounds,
                    tally.rounds,
                    tally.draft_differences,
                    tally.draft_rows,
                    tally.draft_differences_off_tie,
                    tally.accepted_draft_differences_off_tie,
                    tally.max_draft_gap,
                    tally.head_differences_off_tie,
                    tally.verify_differences,
                    tally.verify_rows,
                    tally.verify_differences_off_tie,
                    tally.accepted_differences,
                    tokens.len(),
                    rounds.len(),
                    want.len(),
                    tally.rounds,
                );
                report.push(json!({
                    "prompt": case_index + 1, "run": label(run),
                    "rounds": tally.rounds, "identical_rounds": tally.identical_rounds,
                    "draft_rows": tally.draft_rows, "draft_differences": tally.draft_differences,
                    "draft_differences_off_tie": tally.draft_differences_off_tie,
                    "accepted_draft_differences_off_tie":
                        tally.accepted_draft_differences_off_tie,
                    "verify_differences_off_tie": tally.verify_differences_off_tie,
                    "head_differences_off_tie": tally.head_differences_off_tie,
                    "max_draft_gap": tally.max_draft_gap,
                    "verify_rows": tally.verify_rows,
                    "verify_differences": tally.verify_differences,
                    "accepted_differences": tally.accepted_differences,
                    "free_tokens": tokens.len(), "free_rounds": rounds.len(),
                    "free_accepted": accepted, "reference_tokens": want.len(),
                    "equal_to_reference": reference_equal, "reference_first_tie": reference_tie,
                    "equal_to_own_ar": own_equal, "own_first_tie": own_tie,
                }));
                continue;
            }
            let (tally, found) = replay_diffusion(&model, &prompt, run, &options, &name);
            failures.extend(found);
            if tally.max_log_gap > CONFIDENCE_GAP {
                failures.push(format!(
                    "{name}: a confidence is {} from the reference's in log space",
                    tally.max_log_gap
                ));
            }
            let cap = MAX_DIFFERING_REVEAL_STEPS[diffusion_index][case_index];
            if tally.differing_reveal_steps > cap {
                failures.push(format!(
                    "{name}: {} steps reveal differently, cap {cap}",
                    tally.differing_reveal_steps
                ));
            }
            let own_gap_count = tally.token_differences_off_tie + tally.head_differences_off_tie;
            let cap = MAX_OWN_GAP_DIFFERENCES[diffusion_index][case_index];
            if own_gap_count > cap {
                failures.push(format!(
                    "{name}: {own_gap_count} tokens and head picks differ off a near-tie, cap {cap}"
                ));
            }
            diffusion_index += 1;
            let (tokens, steps) = free_run_diffusion(&model, &prompt, &options);
            let want = without_eos(&model, &want);
            let equal = equal_prefix(&tokens, &want);
            eprintln!(
                "{name}: steps identical {}/{}, differing reveal steps {} (threshold straddles {}, other {}), tie-order steps {}, token differences {}/{} ({} off a near-tie, max gap {:.3}), confidences exact {}/{} (max log gap {:.3}), head picks {} ({} differing: {} at a near-tie, {} off, max gap {:.4}); free-running {} tokens in {steps} steps (reference {} in {}), equal for {equal}",
                tally.identical_steps,
                tally.steps,
                tally.differing_reveal_steps,
                tally.threshold_straddles,
                tally.other_reveals,
                tally.tie_order_steps,
                tally.token_differences,
                tally.scored,
                tally.token_differences_off_tie,
                tally.max_token_gap,
                tally.exact_confidences,
                tally.confidences,
                tally.max_log_gap,
                tally.head_picks,
                tally.head_differences,
                tally.head_ties,
                tally.head_differences_off_tie,
                tally.max_head_gap,
                tokens.len(),
                want.len(),
                tally.steps,
            );
            report.push(json!({
                "prompt": case_index + 1, "run": label(run),
                "steps": tally.steps, "identical_steps": tally.identical_steps,
                "differing_reveal_steps": tally.differing_reveal_steps,
                "threshold_straddles": tally.threshold_straddles,
                "other_reveals": tally.other_reveals,
                "tie_order_steps": tally.tie_order_steps,
                "scored": tally.scored, "token_differences": tally.token_differences,
                "token_differences_off_tie": tally.token_differences_off_tie,
                "max_token_gap": tally.max_token_gap,
                "head_picks": tally.head_picks, "head_differences": tally.head_differences,
                "head_ties": tally.head_ties,
                "head_differences_off_tie": tally.head_differences_off_tie,
                "max_head_gap": tally.max_head_gap,
                "confidences": tally.confidences,
                "exact_confidences": tally.exact_confidences,
                "max_log_gap": tally.max_log_gap,
                "free_tokens": tokens.len(), "free_steps": steps,
                "reference_tokens": want.len(), "equal_to_reference": equal,
            }));
        }
        assert_eq!(diffusion_index, MAX_DIFFERING_REVEAL_STEPS.len());
    }
    if let Ok(out) = std::env::var("MLXCEL_NLD_DUMP_DIR") {
        let path = format!("{out}/followups_report.json");
        std::fs::write(path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// End-to-end equality with mlx-vlm in float32, where the bf16 confidence
/// levels do not split the two runs: for every run of the fixture, mlxcel on
/// a float32 copy of the checkpoint produces the reference's tokens, the
/// same number of denoising steps, and (self-speculative) the same accepted
/// count in every round.
///
/// `MLXCEL_NLD_F32_MODEL` is the float32 checkpoint directory and
/// `MLXCEL_NLD_F32_REFERENCE` the file `scripts/nld_oracle_trace.py --dtype
/// f32 --out <file>` wrote for it.
#[test]
#[ignore = "real-model f32 cross-check; needs MLXCEL_NLD_F32_MODEL and MLXCEL_NLD_F32_REFERENCE"]
fn real_model_followups_match_mlx_vlm_end_to_end_in_f32() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = load_model("MLXCEL_NLD_F32_MODEL");
    let path = std::env::var("MLXCEL_NLD_F32_REFERENCE").expect("MLXCEL_NLD_F32_REFERENCE");
    let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(fixture["dtype"], "f32");
    let mut failures = Vec::new();
    for (case_index, case) in fixture["cases"].as_array().unwrap().iter().enumerate() {
        let prompt = ids(&case["prompt_ids"]);
        for run in case["runs"].as_array().unwrap() {
            let name = format!("prompt {} {}", case_index + 1, label(run));
            let options = run_options(&fixture, &run["params"]);
            let want = without_eos(&model, &ids(&run["tokens"]));
            let trace = run["trace"].as_array().unwrap();
            if run["kind"] == "linear_spec" {
                let (tokens, rounds) = free_run_spec(&model, &prompt, &options);
                let accepted: Vec<usize> = rounds.iter().map(|r| r.accepted).collect();
                let want_accepted: Vec<usize> = trace
                    .iter()
                    .map(|r| r["accepted"].as_u64().unwrap() as usize)
                    .collect();
                eprintln!(
                    "{name}: {} tokens (reference {}), accepted per round {accepted:?} (reference {want_accepted:?})",
                    tokens.len(),
                    want.len()
                );
                if tokens != want {
                    failures.push(format!(
                        "{name}: tokens differ at {}",
                        equal_prefix(&tokens, &want)
                    ));
                }
                if accepted != want_accepted {
                    failures.push(format!("{name}: accepted counts differ"));
                }
                continue;
            }
            let want_steps = trace.iter().filter(|e| e["kind"] == "denoise").count();
            let (tokens, steps) = free_run_diffusion(&model, &prompt, &options);
            eprintln!(
                "{name}: {} tokens (reference {}), {steps} denoising steps (reference {want_steps})",
                tokens.len(),
                want.len()
            );
            if tokens != want {
                failures.push(format!(
                    "{name}: tokens differ at {}",
                    equal_prefix(&tokens, &want)
                ));
            }
            if steps != want_steps {
                failures.push(format!(
                    "{name}: {steps} denoising steps, reference {want_steps}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
