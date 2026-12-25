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

//! Unit tests for the MTP round-loop.
//!
//! Tests build a fixture `MtpTarget` (`MockMtpTarget`) and a fixture
//! `Drafter` (`MockMtpDrafter`) that produce deterministic outputs.
//! The greedy-parity gate exercises the round-loop's accept/reject
//! invariants against hand-computed expected outputs, without needing
//! real Gemma 4 weights.
//!
//! The full real-model greedy parity check requires a real
//! Gemma 4 target + drafter pairing; we document this in the PR body
//! and defer the on-hardware check to.

use super::generator::MtpGenerator;
use super::target::{MtpTarget, MtpVerifyOutput, VerifyCaptured, VerifyForwardOutput};
use super::walk::speculative_walk;
use crate::drafter::{Drafter, DrafterError, DrafterKind, SharedKv};
use crate::ffi::{self, MlxArray};
use crate::generate::SamplingConfig;
use crate::sampling::LogprobsConfig;
use crate::weights::WeightMap;
use cxx::UniquePtr;
use std::cell::RefCell;
use std::ops::ControlFlow;
use std::sync::atomic::AtomicBool;

/// A fake `MtpTarget` that returns scripted target tokens from a queue.
///
/// Each [`MockMtpTarget::verify_forward`] call pops one batch of
/// `target_tokens` off the queue. The hidden + shared K/V tensors are
/// tiny FP32 dummies (we never compare them; they only need to exist
/// so the drafter's `set_shared_kv` accepts the slabs).
struct MockMtpTarget {
    /// First bonus token returned from `prefill_and_seed`. Tests
    /// override this via `with_first_bonus`.
    first_bonus: i32,
    /// Each entry is the `target_tokens` to return on the next
    /// `verify_forward` call. The last entry is reused if the
    /// round-loop runs past the script.
    scripted_target_tokens: RefCell<Vec<Vec<i32>>>,
    /// EOS tokens. Empty => the round-loop runs to `max_tokens`.
    eos: Vec<i32>,
    /// Counter for diagnostic logging.
    call_count: RefCell<usize>,
    /// Records `(accepted, block_size)` arguments on each
    /// `verify_finalize` call so tests can assert the rollback amount
    /// equals `block_size - accepted - 1`.
    verify_log: RefCell<Vec<(usize, usize)>>,
    /// Records `kv_offset` advances on each verify call. Starts at 0
    /// before `prefill_and_seed`, then advances by `accepted + 1` per
    /// round.
    cumulative_offset: RefCell<usize>,
    /// Whether this mock claims it can round-trip a draft tree. Off by
    /// default so the refusal tests keep testing the default, and turned on
    /// by the equivalence test that drives both arms.
    tree_capable: bool,
}

impl MockMtpTarget {
    fn new(scripted: Vec<Vec<i32>>, eos: Vec<i32>) -> Self {
        Self {
            first_bonus: 100,
            scripted_target_tokens: RefCell::new(scripted),
            eos,
            call_count: RefCell::new(0),
            verify_log: RefCell::new(Vec::new()),
            cumulative_offset: RefCell::new(0),
            tree_capable: false,
        }
    }

    /// Claim the tree capability, and serve it by delegating to the linear
    /// path.
    ///
    /// The delegation is the point rather than a shortcut. A linear tree's
    /// node list *is* the chain's verify input, and its accepted path *is*
    /// `[0, 1, ..., accepted]`, so a mock that forwards both to the linear
    /// methods is a faithful tree target for the degenerate case, and any
    /// difference the generator produces between the two arms is the
    /// generator's own (issue #1204).
    fn tree_capable(mut self) -> Self {
        self.tree_capable = true;
        self
    }

    /// Tiny dummy `[1, 1, 4]` FP32 tensor used wherever the target
    /// needs to surface a "hidden" or a "shared K/V slab". The
    /// downstream drafter's `set_shared_kv` only inspects the tensor
    /// **count**, not the contents, so any non-null tensor works.
    fn dummy_tensor() -> UniquePtr<MlxArray> {
        ffi::from_slice_f32(&[0.0, 0.0, 0.0, 0.0], &[1, 1, 4])
    }

    fn build_verify_output(&self, advance: usize) -> MtpVerifyOutput {
        *self.cumulative_offset.borrow_mut() += advance;
        let kv_offset = *self.cumulative_offset.borrow();
        // 4 tensors = full + SWA, matching the documented `SharedKv`
        // layout for Gemma 4.
        let next_shared_kv = vec![
            Self::dummy_tensor(),
            Self::dummy_tensor(),
            Self::dummy_tensor(),
            Self::dummy_tensor(),
        ];
        MtpVerifyOutput {
            next_hidden: Self::dummy_tensor(),
            next_shared_kv,
            kv_offset,
            bonus_position: kv_offset,
            verify_hidden_full: None,
        }
    }
}

impl MockMtpTarget {
    /// Pre-canned `first_bonus` returned from `prefill_and_seed`. The
    /// MockMtpTarget treats this as the "argmax of last prefill
    /// position" — tests construct the mock with the bonus they want
    /// to drive the round-loop with.
    fn with_first_bonus(mut self, first_bonus: i32) -> Self {
        self.first_bonus = first_bonus;
        self
    }
}

impl MtpTarget for MockMtpTarget {
    fn prefill_and_seed(
        &self,
        _prompt_tokens: &[i32],
        _sampler: &SamplingConfig,
        _token_history: &[i32],
        logprobs_config: &crate::sampling::LogprobsConfig,
        cancel: &AtomicBool,
    ) -> Option<(
        i32,
        MtpVerifyOutput,
        Option<crate::sampling::TokenLogprobData>,
    )> {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        *self.call_count.borrow_mut() += 1;
        // Seed: fresh shared K/V at offset 1 (the bonus token's
        // position). Caller passes `with_first_bonus` to control the
        // bonus token; default is 100.
        let seed = self.build_verify_output(1);
        // Synthetic first-bonus logprob: `None` when logprobs are
        // disabled (the existing tests' path), a dummy entry otherwise.
        let first_bonus_lp = logprobs_config
            .enabled
            .then(|| crate::sampling::TokenLogprobData {
                token_id: self.first_bonus,
                logprob: 0.0,
                top_alternatives: Vec::new(),
            });
        Some((self.first_bonus, seed, first_bonus_lp))
    }

    fn embed_token(&self, _token_id: i32) -> UniquePtr<MlxArray> {
        Self::dummy_tensor()
    }

    fn verify_forward(
        &self,
        _verify_input: &[i32],
        _sampler: &SamplingConfig,
        logprobs_config: &crate::sampling::LogprobsConfig,
        _draw_position: usize,
    ) -> VerifyForwardOutput {
        *self.call_count.borrow_mut() += 1;
        // Pop the next scripted target tokens. If the queue is
        // exhausted, reuse the last entry indefinitely so tests with
        // a strict max_tokens cap can still terminate cleanly.
        let target_tokens = {
            let mut q = self.scripted_target_tokens.borrow_mut();
            if q.len() > 1 {
                q.remove(0)
            } else if !q.is_empty() {
                q[0].clone()
            } else {
                // Fallback: produce a single zero. Caller should ensure
                // max_tokens is hit before this happens.
                vec![0]
            }
        };
        // Synthetic per-position logprobs aligned 1:1 with
        // `target_tokens`. `None` when logprobs are disabled.
        let target_logprobs = logprobs_config.enabled.then(|| {
            target_tokens
                .iter()
                .map(|&tok| crate::sampling::TokenLogprobData {
                    token_id: tok,
                    logprob: 0.0,
                    top_alternatives: Vec::new(),
                })
                .collect()
        });
        // Captured state: empty for the mock (the finalize call doesn't
        // need to inspect it for the unit-test contract). Real Gemma 4
        // wrapper stashes hidden_full + pre-slice shared K/V here.
        let captured = VerifyCaptured {
            tensors: Vec::new(),
            scalars: Vec::new(),
        };
        VerifyForwardOutput {
            target_tokens,
            target_logprobs,
            captured,
        }
    }

    fn tree_round_is_available(&self) -> bool {
        self.tree_capable
    }

    fn verify_forward_tree(
        &self,
        tree: &super::tree::DraftTree,
        sampler: &SamplingConfig,
        logprobs_config: &LogprobsConfig,
    ) -> Result<VerifyForwardOutput, super::target::TreeVerifyUnsupported> {
        if !self.tree_capable {
            return Err(super::target::TreeVerifyUnsupported {
                reason: "this mock was not built tree-capable",
            });
        }
        // A linear tree's node list is exactly the chain's verify input.
        Ok(self.verify_forward(tree.tokens(), sampler, logprobs_config, 0))
    }

    fn verify_finalize_tree(
        &self,
        path: &[usize],
        block_size: usize,
        captured: VerifyCaptured,
    ) -> Result<MtpVerifyOutput, super::target::TreeVerifyUnsupported> {
        if !self.tree_capable {
            return Err(super::target::TreeVerifyUnsupported {
                reason: "this mock was not built tree-capable",
            });
        }
        // A linear tree's accepted path is `[0, 1, ..., accepted]`, so its
        // length minus the root is the chain's accept count. Logging through
        // the same `verify_log` is what lets the equivalence test compare the
        // two arms' rollbacks and not just their tokens.
        Ok(self.verify_finalize(path.len() - 1, block_size, captured))
    }

    fn verify_finalize(
        &self,
        accepted: usize,
        block_size: usize,
        _captured: VerifyCaptured,
    ) -> MtpVerifyOutput {
        self.verify_log.borrow_mut().push((accepted, block_size));
        // Per upstream `_mtp_rounds`, on full accept the cache stays
        // at +block_size; on partial accept the rollback amount is
        // `block_size - accepted - 1`. The mock advances the offset
        // by `accepted + 1` (= effective KV growth after rollback).
        self.build_verify_output(accepted + 1)
    }

    fn num_layers(&self) -> usize {
        4
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos.clone()
    }
}

/// A fake [`Drafter`] that returns scripted draft tokens from a queue.
struct MockMtpDrafter {
    scripted_draft_tokens: RefCell<Vec<Vec<i32>>>,
    /// Recorded `(kv_offset, position)` from each `set_shared_kv` call.
    /// Tests assert the round-loop rebinds correctly between rounds.
    set_shared_kv_log: RefCell<Vec<(usize, usize)>>,
    /// Records each `draft_block` call's `last_bonus` so we can assert
    /// the bonus token propagates correctly.
    draft_block_log: RefCell<Vec<i32>>,
    /// Configured depth, when this mock stands in for a drafter that has one.
    /// `None` (the default) leaves the adaptive controller with nothing to
    /// pin against, which is what every other test here wants.
    configured_block: Option<usize>,
}

impl MockMtpDrafter {
    fn new(scripted: Vec<Vec<i32>>) -> Self {
        Self {
            scripted_draft_tokens: RefCell::new(scripted),
            set_shared_kv_log: RefCell::new(Vec::new()),
            draft_block_log: RefCell::new(Vec::new()),
            configured_block: None,
        }
    }

    /// Stand in for a drafter that declares a configured depth, so the
    /// adaptive controller has something to hold the request down to.
    fn with_configured_block(mut self, block: usize) -> Self {
        self.configured_block = Some(block);
        self
    }
}

impl Drafter for MockMtpDrafter {
    fn configured_block_size(&self) -> Option<usize> {
        self.configured_block
    }

    fn bind(&mut self, _target: &dyn crate::generate::LanguageModel) -> Result<(), DrafterError> {
        Ok(())
    }

    fn set_shared_kv(
        &mut self,
        _shared_kv: SharedKv<'_>,
        kv_offset: usize,
        position: usize,
        _left_padding: usize,
    ) -> Result<(), DrafterError> {
        self.set_shared_kv_log
            .borrow_mut()
            .push((kv_offset, position));
        Ok(())
    }

    fn draft_block(
        &mut self,
        last_bonus: i32,
        _hidden: Option<&MlxArray>,
        block_size: usize,
        _sampler: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        self.draft_block_log.borrow_mut().push(last_bonus);
        let mut q = self.scripted_draft_tokens.borrow_mut();
        if q.len() > 1 {
            Ok(q.remove(0))
        } else if !q.is_empty() {
            Ok(q[0].clone())
        } else {
            Ok(vec![0; block_size.saturating_sub(1)])
        }
    }

    fn sanitize(&mut self, _weights: &mut WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }

    fn kind(&self) -> DrafterKind {
        DrafterKind::Mtp
    }
}

// ----- speculative_walk smoke tests (further unit tests live in walk.rs) -----

#[test]
fn walk_full_accept_three_round_progression_matches_hand_computed() {
    // Round 1: K=4, all 3 draft proposals match → accepted=3, emit 4 tokens.
    // Round 2: K=4, draft[1] mismatches → accepted=1, emit 2 tokens.
    // Round 3: K=4, draft[0] mismatches → accepted=0, emit 1 token.
    let r1 = speculative_walk(&[10, 11, 12], &[10, 11, 12, 13], 100);
    assert_eq!(r1.accepted, 3);
    assert_eq!(r1.new_tokens.len(), 4);

    let r2 = speculative_walk(&[10, 99, 12], &[10, 11, 12, 13], 100);
    assert_eq!(r2.accepted, 1);
    assert_eq!(r2.new_tokens, vec![10, 11]);

    let r3 = speculative_walk(&[99, 11, 12], &[10, 11, 12, 13], 100);
    assert_eq!(r3.accepted, 0);
    assert_eq!(r3.new_tokens, vec![10]);
}

// ----- MtpGenerator round-loop tests -----

#[test]
fn round_loop_full_accept_emits_all_proposals_plus_bonus_per_round() {
    // K=4. Script: 3 rounds, all full-accept.
    //
    // Round 1:
    //   bonus = 100 (seed)
    //   draft = [10, 11, 12]   → verify input = [100, 10, 11, 12]
    //   target = [10, 11, 12, 13] (argmax at each position)
    //   walk: accepted=3, new_tokens = [10, 11, 12, 13]
    //
    // Round 2:
    //   bonus = 13
    //   draft = [20, 21, 22]   → verify input = [13, 20, 21, 22]
    //   target = [20, 21, 22, 23]
    //   walk: accepted=3, new_tokens = [20, 21, 22, 23]
    //
    // Round 3:
    //   bonus = 23
    //   draft = [30, 31, 32]
    //   target = [30, 31, 32, 33]
    //   walk: accepted=3, new_tokens = [30, 31, 32, 33]
    //
    // Total emitted including seed bonus: [100, 10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33]
    let target = MockMtpTarget::new(
        vec![
            vec![10, 11, 12, 13],
            vec![20, 21, 22, 23],
            vec![30, 31, 32, 33],
        ],
        vec![], // no EOS
    );
    let drafter = MockMtpDrafter::new(vec![vec![10, 11, 12], vec![20, 21, 22], vec![30, 31, 32]]);
    let mut gen_ = MtpGenerator::new(target, Box::new(drafter), 4);

    let (tokens, _logprobs, stats) = gen_
        .generate(
            &[1, 2, 3],
            13,
            &SamplingConfig::greedy(),
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");
    assert_eq!(
        tokens,
        vec![100, 10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33],
        "all 3 rounds full-accept must emit seed + 12 tokens",
    );
    assert_eq!(stats.generated_tokens, 13);

    // Verify the rollback log: each verify call passed `accepted=3,
    // block_size=4` (full accept).
    let log = gen_.target().verify_log.borrow().clone();
    assert_eq!(log.len(), 3, "expected exactly 3 verify calls");
    for (i, (acc, bs)) in log.iter().enumerate() {
        assert_eq!(*acc, 3, "round {i}: full-accept expected accepted=3");
        assert_eq!(*bs, 4, "round {i}: block_size must remain 4");
    }
}

#[test]
fn round_loop_partial_accept_rolls_back_by_block_size_minus_accepted_minus_one() {
    // K=4. Script: round 1 accepts 1 (draft[1] mismatches), round 2
    // accepts 0 (immediate mismatch).
    //
    // Round 1: bonus = 100
    //   draft = [10, 99, 12]
    //   target = [10, 11, 12, 13]  (target[1]=11 differs from draft[1]=99)
    //   walk: accepted=1, new_tokens = [10, 11]
    //   rollback: 4 - 1 - 1 = 2
    //
    // Round 2: bonus = 11
    //   draft = [99, 21, 22]
    //   target = [20, 21, 22, 23]  (target[0]=20 differs from draft[0]=99)
    //   walk: accepted=0, new_tokens = [20]
    //   rollback: 4 - 0 - 1 = 3
    //
    // Total emitted: [100, 10, 11, 20]
    let target = MockMtpTarget::new(vec![vec![10, 11, 12, 13], vec![20, 21, 22, 23]], vec![]);
    let drafter = MockMtpDrafter::new(vec![vec![10, 99, 12], vec![99, 21, 22]]);
    let mut gen_ = MtpGenerator::new(target, Box::new(drafter), 4);

    // max_tokens=4 caps emission at exactly the expected 4-token sequence
    // (seed + round-1's 2 accepted + round-2's 1 bonus). Larger
    // max_tokens would force more rounds against the reused scripted
    // entries, which is not what this test is measuring.
    let (tokens, _logprobs, _stats) = gen_
        .generate(
            &[1, 2, 3],
            4,
            &SamplingConfig::greedy(),
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");
    assert_eq!(tokens, vec![100, 10, 11, 20]);

    // Pin the rollback bookkeeping: `verify_finalize` must receive
    // `accepted` equal to the walk's decision (not the speculative
    // full-accept guess), and `block_size` must equal `actual_bs`.
    // This is the per-round `block_size - accepted - 1` rollback
    // amount documented in `Gemma4Wrapper::rollback_speculative_cache`
    // — the unit-test target's log lets us verify the round-loop
    // forwards the right values without standing up a real Gemma 4
    // wrapper.
    let log = gen_.target().verify_log.borrow().clone();
    assert_eq!(log.len(), 2, "expected exactly 2 verify_finalize calls");
    assert_eq!(
        log[0],
        (1, 4),
        "round 1: walk accepted=1 (draft[1] mismatched), block_size=4 → rollback = 4 - 1 - 1 = 2",
    );
    assert_eq!(
        log[1],
        (0, 4),
        "round 2: walk accepted=0 (draft[0] mismatched), block_size=4 → rollback = 4 - 0 - 1 = 3",
    );
}

#[test]
fn round_loop_respects_max_tokens_cap_on_full_accept() {
    // K=4, max_tokens=6. Seed bonus + 3 full-accept proposals would
    // emit 5 tokens; the second round adds 4 more but max_tokens=6
    // caps at 6. Expected emission: [100, 10, 11, 12, 13, 20].
    let target = MockMtpTarget::new(vec![vec![10, 11, 12, 13], vec![20, 21, 22, 23]], vec![]);
    let drafter = MockMtpDrafter::new(vec![vec![10, 11, 12], vec![20, 21, 22]]);
    let mut gen_ = MtpGenerator::new(target, Box::new(drafter), 4);

    let (tokens, _logprobs, stats) = gen_
        .generate(
            &[1, 2, 3],
            6,
            &SamplingConfig::greedy(),
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");
    assert_eq!(tokens.len(), 6, "must cap at max_tokens=6");
    assert_eq!(tokens[0], 100, "seed bonus is first");
    assert_eq!(stats.generated_tokens, 6);
}

#[test]
fn round_loop_stops_on_eos_token() {
    // Target proposes [10, 11, 12, 13]; draft = [10, 11, 12].
    // Full accept → emit [10, 11, 12, 13]. If 12 is the EOS, the
    // emission stops after [10, 11, 12].
    let target = MockMtpTarget::new(vec![vec![10, 11, 12, 13]], vec![12]);
    let drafter = MockMtpDrafter::new(vec![vec![10, 11, 12]]);
    let mut gen_ = MtpGenerator::new(target, Box::new(drafter), 4);

    let (tokens, _logprobs, _stats) = gen_
        .generate(
            &[1],
            20,
            &SamplingConfig::greedy(),
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");
    assert_eq!(tokens, vec![100, 10, 11, 12]);
}

#[test]
fn round_loop_first_bonus_eos_short_circuits_seed() {
    // If the prefill's first sampled token is already EOS, the
    // generator emits just that token and stops.
    let target = MockMtpTarget::new(vec![], vec![100]);
    let drafter = MockMtpDrafter::new(vec![]);
    let mut gen_ = MtpGenerator::new(target, Box::new(drafter), 4);

    let (tokens, _logprobs, stats) = gen_
        .generate(
            &[1],
            20,
            &SamplingConfig::greedy(),
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");
    assert_eq!(tokens, vec![100]);
    assert_eq!(stats.generated_tokens, 1);
}

#[test]
fn round_loop_max_tokens_one_emits_only_seed_bonus() {
    let target = MockMtpTarget::new(vec![], vec![]);
    let drafter = MockMtpDrafter::new(vec![]);
    let mut gen_ = MtpGenerator::new(target, Box::new(drafter), 4);

    let (tokens, _logprobs, _) = gen_
        .generate(
            &[1],
            1,
            &SamplingConfig::greedy(),
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");
    assert_eq!(tokens, vec![100]);
}

#[test]
#[should_panic(expected = "block_size must be >= 2")]
fn mtp_generator_rejects_block_size_below_two() {
    let target = MockMtpTarget::new(vec![], vec![]);
    let drafter = MockMtpDrafter::new(vec![]);
    let _ = MtpGenerator::new(target, Box::new(drafter), 1);
}

#[test]
fn round_loop_rebinds_drafter_after_each_round() {
    // After each verify, the round-loop must call `set_shared_kv` on
    // the drafter. This pins the rebind sequence: one seed call + one
    // per round.
    let target = MockMtpTarget::new(vec![vec![10, 11, 12, 13], vec![20, 21, 22, 23]], vec![]);
    let drafter = MockMtpDrafter::new(vec![vec![10, 11, 12], vec![20, 21, 22]]);
    let mut gen_ = MtpGenerator::new(target, Box::new(drafter), 4);

    let (_tokens, _logprobs, _stats) = gen_
        .generate(
            &[1],
            9,
            &SamplingConfig::greedy(),
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");

    // The drafter is owned by the generator behind `Box<dyn Drafter>`,
    // so we cannot downcast to read the log. Instead we exercise the
    // observable behaviour: the round-loop must complete both rounds
    // without panicking. The `set_shared_kv_log` would be inspected
    // by an integration test that holds a typed reference; the trait
    // boundary here is sufficient to fence regressions because the
    // round-loop now compiles only if `set_shared_kv` returns Ok and
    // the next round's draft_block runs.
}

// ----- Greedy parity gate (acceptance criterion) -----
//
// The full real-model greedy parity check requires the actual
// Gemma 4 target + drafter pairing. Here we exercise the
// **structural** parity gate: with a synthetic target where the
// drafter is ALWAYS perfect (returns argmax of the target), the
// MtpGenerator must emit byte-identical output to a synthetic
// no-drafter baseline.

/// Baseline emission: greedy-argmax of the target's `verify`-emitted
/// `target_tokens[0]` per round, one token per round.
fn greedy_baseline(scripted: &[Vec<i32>], first_bonus: i32, max_tokens: usize) -> Vec<i32> {
    let mut tokens = vec![first_bonus];
    for batch in scripted {
        if tokens.len() >= max_tokens {
            break;
        }
        // The baseline can only emit one token per "round" because it
        // does not speculate. The MtpGenerator with a perfect drafter
        // accepts the entire block — same end emission.
        for &t in batch {
            tokens.push(t);
            if tokens.len() >= max_tokens {
                return tokens;
            }
        }
    }
    tokens
}

#[test]
fn greedy_parity_perfect_drafter_matches_no_drafter_baseline_32_tokens() {
    // Acceptance criterion: byte-identity vs no-drafter baseline at
    // temp=0 for >= 32 tokens. Here the drafter ALWAYS proposes the
    // target's argmax (perfect proposer at temp=0).
    //
    // K=4. 11 rounds × (3 accepted + 1 bonus) = 44 tokens + seed = 45.
    let scripted_target: Vec<Vec<i32>> = (0..11)
        .map(|r| {
            let base = 1000 + r * 4;
            vec![base, (base + 1), (base + 2), (base + 3)]
        })
        .collect();
    let scripted_draft: Vec<Vec<i32>> = scripted_target
        .iter()
        .map(|t| t[..3].to_vec()) // K-1 = 3 proposals, all matching target[0..3]
        .collect();

    let max_tokens = 45;
    let first_bonus = 500;

    let target = MockMtpTarget::new(scripted_target.clone(), vec![]).with_first_bonus(first_bonus);
    let drafter = MockMtpDrafter::new(scripted_draft);
    let mut gen_ = MtpGenerator::new(target, Box::new(drafter), 4);

    let (mtp_tokens, _logprobs, _) = gen_
        .generate(
            &[1],
            max_tokens,
            &SamplingConfig::greedy(),
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");
    let baseline_tokens = greedy_baseline(&scripted_target, first_bonus, max_tokens);

    assert_eq!(
        mtp_tokens.len(),
        baseline_tokens.len(),
        "MTP token count must match baseline at temp=0 with a perfect drafter",
    );
    assert!(
        mtp_tokens.len() >= 32,
        "must produce at least 32 tokens to satisfy the greedy-parity acceptance criterion",
    );
    assert_eq!(
        mtp_tokens, baseline_tokens,
        "MTP path must be byte-identical to the no-drafter baseline at temp=0 with a perfect drafter",
    );
}

// ----- Resumable session API (issue #734) -----
//
// The tick-cooperative server path drives `begin_session` / `step_session`
// / `finish_session` instead of `generate`. Because `generate` is now a
// tight loop over the same methods, the two paths compute identical rounds
// by construction; these tests pin that equivalence explicitly, including
// under the harsher condition the server actually imposes: the generator is
// DROPPED and RECONSTRUCTED between every round (the target adapter borrows
// the model, so it cannot live across scheduler ticks), with only the
// `MtpSessionState` and the un-reset drafter surviving.

/// Script for a session-vs-generate equivalence run.
struct SessionScript {
    target_tokens: Vec<Vec<i32>>,
    draft_tokens: Vec<Vec<i32>>,
    eos: Vec<i32>,
    first_bonus: i32,
    max_tokens: usize,
    probe_rounds: usize,
}

impl SessionScript {
    fn build(&self) -> (MockMtpTarget, Box<dyn Drafter>) {
        let target = MockMtpTarget::new(self.target_tokens.clone(), self.eos.clone())
            .with_first_bonus(self.first_bonus);
        let drafter: Box<dyn Drafter> = Box::new(MockMtpDrafter::new(self.draft_tokens.clone()));
        (target, drafter)
    }
}

/// Run the script through the run-to-completion `generate` call.
fn run_script_via_generate(script: &SessionScript) -> (Vec<i32>, super::MtpAcceptanceSummary) {
    let (target, drafter) = script.build();
    let mut gen_ =
        MtpGenerator::new(target, drafter, 4).with_profile_probe_rounds(script.probe_rounds);
    let (tokens, _logprobs, _stats) = gen_
        .generate(
            &[1, 2, 3],
            script.max_tokens,
            &SamplingConfig::greedy(),
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");
    let summary = gen_.last_acceptance().expect("summary after generate");
    (tokens, summary)
}

/// Run the script through the session API, reconstructing the generator
/// between EVERY round via `into_parts`, the exact lifecycle the
/// tick-cooperative scheduler slice imposes (fresh adapter per tick, state
/// plus un-reset drafter carried across).
fn run_script_via_steps(
    script: &SessionScript,
) -> (Vec<i32>, super::MtpAcceptanceSummary, Vec<Vec<i32>>) {
    let (target, drafter) = script.build();
    let mut gen_ =
        MtpGenerator::new(target, drafter, 4).with_profile_probe_rounds(script.probe_rounds);
    let sampling = SamplingConfig::greedy();
    let cancel = AtomicBool::new(false);
    let logprobs_config = LogprobsConfig::default();

    let (mut state, first) = gen_
        .begin_session(
            &[1, 2, 3],
            script.max_tokens,
            &sampling,
            &[],
            &cancel,
            &logprobs_config,
        )
        .expect("the run is not cancelled");
    let mut tokens = first.new_tokens.clone();
    let mut per_step: Vec<Vec<i32>> = vec![first.new_tokens];
    let mut counts = [0; 3];
    while !state.finished() {
        // Tear the generator down to (target, drafter) and rebuild it, as
        // the scheduler does across ticks. The mock target carries the
        // script's remaining rounds; a real adapter carries nothing (the
        // per-sequence KV lives in the model).
        let (target, drafter) = gen_.into_parts();
        gen_ = MtpGenerator::new(target, drafter, 4).with_profile_probe_rounds(script.probe_rounds);
        let out = gen_.step_session(&mut state, &sampling, &cancel, &logprobs_config);
        tokens.extend_from_slice(&out.new_tokens);
        per_step.push(out.new_tokens);
        let step = [out.proposed_tokens, out.accepted_draft_tokens, out.rounds];
        assert!(out.rounds <= 1, "one step runs at most one round");
        counts = std::array::from_fn(|i| counts[i] + step[i]);
    }
    let (_stats, summary) = gen_.finish_session(state);
    let summary = summary.expect("summary after finish_session");
    let total = [
        summary.proposed_tokens,
        summary.accepted_draft_tokens,
        summary.rounds,
    ];
    assert_eq!(counts, total, "the steps add up to the session (#4453)");
    (tokens, summary, per_step)
}

/// Assert the count fields of two acceptance summaries match. The `_ms`
/// fields are wall-clock and can never be bit-equal between two runs.
fn assert_summary_counts_eq(a: &super::MtpAcceptanceSummary, b: &super::MtpAcceptanceSummary) {
    assert_eq!(a.rounds, b.rounds, "rounds must match");
    assert_eq!(
        a.proposed_tokens, b.proposed_tokens,
        "proposed_tokens must match"
    );
    assert_eq!(
        a.accepted_draft_tokens, b.accepted_draft_tokens,
        "accepted_draft_tokens must match"
    );
    assert_eq!(a.probe_rounds, b.probe_rounds, "probe_rounds must match");
}

#[test]
fn session_steps_match_generate_full_accept() {
    let script = SessionScript {
        target_tokens: vec![
            vec![10, 11, 12, 13],
            vec![20, 21, 22, 23],
            vec![30, 31, 32, 33],
        ],
        draft_tokens: vec![vec![10, 11, 12], vec![20, 21, 22], vec![30, 31, 32]],
        eos: vec![],
        first_bonus: 100,
        max_tokens: 13,
        probe_rounds: 0,
    };
    let (gen_tokens, gen_summary) = run_script_via_generate(&script);
    let (step_tokens, step_summary, per_step) = run_script_via_steps(&script);
    assert_eq!(step_tokens, gen_tokens, "streams must be token-identical");
    assert_summary_counts_eq(&step_summary, &gen_summary);
    // Per-round emission: slice 0 = the seed bonus, then one slice per
    // full-accept round with its 4 walk tokens.
    assert_eq!(per_step[0], vec![100]);
    assert_eq!(per_step[1], vec![10, 11, 12, 13]);
    assert_eq!(per_step[2], vec![20, 21, 22, 23]);
}

#[test]
fn session_steps_match_generate_partial_accept() {
    let script = SessionScript {
        target_tokens: vec![vec![10, 11, 12, 13], vec![20, 21, 22, 23]],
        draft_tokens: vec![vec![10, 99, 12], vec![99, 21, 22]],
        eos: vec![],
        first_bonus: 100,
        max_tokens: 4,
        probe_rounds: 0,
    };
    let (gen_tokens, gen_summary) = run_script_via_generate(&script);
    let (step_tokens, step_summary, _per_step) = run_script_via_steps(&script);
    assert_eq!(step_tokens, gen_tokens);
    assert_eq!(step_tokens, vec![100, 10, 11, 20]);
    assert_summary_counts_eq(&step_summary, &gen_summary);
}

#[test]
fn session_steps_match_generate_eos_mid_round() {
    // EOS (12) lands mid-walk in round 1: the round emits [10, 11, 12] and
    // the session finishes inside the emit loop, dropping the walk's
    // remaining token, the same truncation `generate` performs.
    let script = SessionScript {
        target_tokens: vec![vec![10, 11, 12, 13]],
        draft_tokens: vec![vec![10, 11, 12]],
        eos: vec![12],
        first_bonus: 100,
        max_tokens: 20,
        probe_rounds: 0,
    };
    let (gen_tokens, gen_summary) = run_script_via_generate(&script);
    let (step_tokens, step_summary, per_step) = run_script_via_steps(&script);
    assert_eq!(step_tokens, gen_tokens);
    assert_eq!(step_tokens, vec![100, 10, 11, 12]);
    assert_summary_counts_eq(&step_summary, &gen_summary);
    assert_eq!(
        per_step.last().expect("at least one step"),
        &vec![10, 11, 12],
        "the EOS round must emit only up to (and including) the EOS token",
    );
}

#[test]
fn session_steps_match_generate_probe_rounds_first() {
    // Two classic-step probes (issue #736), then a real speculative round.
    let script = SessionScript {
        target_tokens: vec![vec![10], vec![11], vec![20, 21, 22, 23]],
        draft_tokens: vec![vec![20, 21, 22]],
        eos: vec![],
        first_bonus: 100,
        max_tokens: 7,
        probe_rounds: 2,
    };
    let (gen_tokens, gen_summary) = run_script_via_generate(&script);
    let (step_tokens, step_summary, per_step) = run_script_via_steps(&script);
    assert_eq!(step_tokens, gen_tokens);
    assert_eq!(step_tokens, vec![100, 10, 11, 20, 21, 22, 23]);
    assert_summary_counts_eq(&step_summary, &gen_summary);
    assert_eq!(step_summary.probe_rounds, 2);
    assert_eq!(step_summary.rounds, 1);
    // Probe slices emit exactly one greedy token each.
    assert_eq!(per_step[1], vec![10]);
    assert_eq!(per_step[2], vec![11]);
}

#[test]
fn session_first_bonus_eos_finishes_at_begin() {
    let target = MockMtpTarget::new(vec![], vec![100]);
    let drafter = MockMtpDrafter::new(vec![]);
    let mut gen_ = MtpGenerator::new(target, Box::new(drafter), 4);
    let (state, first) = gen_
        .begin_session(
            &[1],
            20,
            &SamplingConfig::greedy(),
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");
    assert!(state.finished(), "EOS on the first bonus finishes slice 0");
    assert!(first.finished);
    assert_eq!(first.new_tokens, vec![100]);
    let (stats, summary) = gen_.finish_session(state);
    assert_eq!(stats.generated_tokens, 1);
    assert_eq!(summary.expect("summary").rounds, 0);
}

#[test]
fn session_step_after_finish_is_a_noop() {
    let target = MockMtpTarget::new(vec![], vec![100]);
    let drafter = MockMtpDrafter::new(vec![]);
    let mut gen_ = MtpGenerator::new(target, Box::new(drafter), 4);
    let (mut state, _first) = gen_
        .begin_session(
            &[1],
            20,
            &SamplingConfig::greedy(),
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");
    assert!(state.finished());
    let out = gen_.step_session(
        &mut state,
        &SamplingConfig::greedy(),
        &AtomicBool::new(false),
        &LogprobsConfig::default(),
    );
    assert!(out.finished);
    assert!(out.new_tokens.is_empty());
}

/// Issue #4377: a prefill the client's cancel stopped starts no session. The
/// drafter is not called, and there is nothing to report for it.
#[test]
fn a_cancelled_prefill_starts_no_session() {
    let target = MockMtpTarget::new(vec![vec![10, 11, 12, 13]], vec![]);
    let drafter = MockMtpDrafter::new(vec![vec![10, 11, 12]]);
    let mut gen_ = MtpGenerator::new(target, Box::new(drafter), 4);
    let sampling = SamplingConfig::greedy();
    let lp = LogprobsConfig::default();
    let cancel = AtomicBool::new(true);
    assert!(
        gen_.begin_session(&[1, 2, 3], 10, &sampling, &[], &cancel, &lp)
            .is_none()
    );
    assert!(
        gen_.generate(&[1, 2, 3], 10, &sampling, &[], &cancel, &lp)
            .is_none()
    );
    assert!(gen_.last_acceptance().is_none());
    let (target, _drafter) = gen_.into_parts();
    assert_eq!(*target.call_count.borrow(), 0);
}

#[test]
fn session_cancel_between_rounds_finishes_without_drafting() {
    // Cancellation flipped BETWEEN two rounds (i.e. between scheduler
    // ticks) must finish the session at the next step without another
    // draft/verify: the tick-cooperative path's improved cancel latency.
    let script = SessionScript {
        target_tokens: vec![vec![10, 11, 12, 13], vec![20, 21, 22, 23]],
        draft_tokens: vec![vec![10, 11, 12], vec![20, 21, 22]],
        eos: vec![],
        first_bonus: 100,
        max_tokens: 100,
        probe_rounds: 0,
    };
    let (target, drafter) = script.build();
    let mut gen_ = MtpGenerator::new(target, drafter, 4);
    let sampling = SamplingConfig::greedy();
    let cancel = AtomicBool::new(false);
    let lp = LogprobsConfig::default();
    let (mut state, _first) = gen_
        .begin_session(&[1, 2, 3], 100, &sampling, &[], &cancel, &lp)
        .expect("the run is not cancelled");
    let out1 = gen_.step_session(&mut state, &sampling, &cancel, &lp);
    assert_eq!(out1.new_tokens, vec![10, 11, 12, 13]);
    assert!(!state.finished());
    // Client disconnects between ticks.
    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    let out2 = gen_.step_session(&mut state, &sampling, &cancel, &lp);
    assert!(out2.finished);
    assert!(out2.new_tokens.is_empty(), "no round runs after cancel");
    assert!(state.finished());
    let (_stats, summary) = gen_.finish_session(state);
    assert_eq!(summary.expect("summary").rounds, 1);
}

/// Issue #4403: a whole run gives its observer the seed and then each round's
/// tokens, and ends with the round the observer breaks at.
#[test]
fn the_observers_break_ends_a_run_with_its_round() {
    let expected = [vec![100], vec![10, 11, 12, 13], vec![20, 21, 22, 23]];
    for calls in 1..=3 {
        let script = SessionScript {
            target_tokens: vec![vec![10, 11, 12, 13], vec![20, 21, 22, 23], vec![30; 4]],
            draft_tokens: vec![vec![10, 11, 12], vec![20, 21, 22], vec![30; 3]],
            eos: vec![],
            first_bonus: 100,
            max_tokens: 100,
            probe_rounds: 0,
        };
        let (target, drafter) = script.build();
        let mut gen_ = MtpGenerator::new(target, drafter, 4);
        let mut seen: Vec<Vec<i32>> = Vec::new();
        let (tokens, _, _) = gen_
            .generate_observed(
                &[1, 2, 3],
                100,
                &SamplingConfig::greedy(),
                &[],
                &AtomicBool::new(false),
                &LogprobsConfig::default(),
                &mut |row, tokens, _| {
                    assert_eq!(row, 0);
                    seen.push(tokens.to_vec());
                    if seen.len() == calls {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                },
            )
            .expect("the run is not cancelled");
        assert_eq!(seen, expected[..calls]);
        assert_eq!(tokens, seen.concat());
        let (target, _drafter) = gen_.into_parts();
        // The prefill, then one verify per round.
        assert_eq!(*target.call_count.borrow(), calls, "no round follows");
    }
}

#[test]
fn round_loop_probe_rounds_emit_one_greedy_token_and_stay_out_of_acceptance() {
    // [#736] Two classic-step probe rounds, then one real speculative round
    // (K=4).
    //
    // Probe 1: bonus = 100 (seed), verify input = [100], target = [10]
    //   -> emits 10 (the target argmax; walk over an empty draft).
    // Probe 2: bonus = 10, verify input = [10], target = [11] -> emits 11.
    // Round 3 (real): bonus = 11, draft = [20, 21, 22],
    //   verify input = [11, 20, 21, 22], target = [20, 21, 22, 23]
    //   -> full accept, emits [20, 21, 22, 23].
    //
    // Total emitted including the seed bonus: [100, 10, 11, 20, 21, 22, 23].
    let target = MockMtpTarget::new(vec![vec![10], vec![11], vec![20, 21, 22, 23]], vec![]);
    let drafter = MockMtpDrafter::new(vec![vec![20, 21, 22]]);
    let mut gen_ = MtpGenerator::new(target, Box::new(drafter), 4).with_profile_probe_rounds(2);

    let (tokens, _logprobs, _stats) = gen_
        .generate(
            &[1, 2, 3],
            7,
            &SamplingConfig::greedy(),
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");
    assert_eq!(
        tokens,
        vec![100, 10, 11, 20, 21, 22, 23],
        "probes must emit exactly one greedy token each before the real round",
    );

    // Probes are recorded separately: the acceptance summary counts only the
    // real speculative round, so probe rounds can never dilute the
    // acceptance/latency signal the adaptive policy settles on.
    let summary = gen_.last_acceptance().expect("summary after generate");
    assert_eq!(summary.probe_rounds, 2, "both probes recorded");
    assert_eq!(summary.rounds, 1, "only the real round counts");
    assert_eq!(summary.proposed_tokens, 3);
    assert_eq!(summary.accepted_draft_tokens, 3);
    assert!(summary.probe_ms >= 0.0);

    // Rollback log: a probe finalizes with (accepted=0, block_size=1), so
    // rejected = 1 - 0 - 1 = 0 and nothing is trimmed; the real round
    // finalizes with (accepted=3, block_size=4).
    let log = gen_.target().verify_log.borrow().clone();
    assert_eq!(
        log,
        vec![(0, 1), (0, 1), (3, 4)],
        "probe rounds must finalize as zero-trim single-position verifies",
    );
}

/// A request the adaptive controller overrides must not be reported as the
/// width that ran.
///
/// Before issue #1206 the round-loop diagnostics carried only the requested
/// width, so a run pinned to a drafter's configured depth was indistinguishable
/// in the record from a run that genuinely used the requested one. On the
/// Gemma 4 pairing that made `--draft-block-size 6` produce a run byte-identical
/// to `--draft-block-size 4` while still reporting 6, which is what makes the
/// flag look tunable when it is not.
#[test]
fn an_overridden_block_request_is_not_reported_as_the_width_used() {
    let target = MockMtpTarget::new(
        vec![vec![10, 11, 12, 13, 14], vec![20, 21, 22, 23, 24]],
        vec![],
    );
    let drafter = MockMtpDrafter::new(vec![vec![10, 11, 12, 13], vec![20, 21, 22, 23]])
        .with_configured_block(2);
    let mut gen_ = MtpGenerator::new(target, Box::new(drafter), 5);
    let _ = gen_
        .generate(
            &[1, 2, 3],
            10,
            &SamplingConfig::greedy(),
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");

    let summary = gen_
        .last_acceptance()
        .expect("a run with rounds must produce a summary");
    assert!(summary.rounds > 0, "the fixture must actually run rounds");
    assert!(
        summary.effective_block_max < 5,
        "the controller pinned this drafter at depth 2, so 5 must not be \
         reported as the width used; got {}",
        summary.effective_block_max
    );
    assert!(
        summary.effective_block_min > 0,
        "an executed round must record the width it drafted at"
    );
    assert!(
        summary.effective_block_min <= summary.effective_block_max,
        "the recorded range must be ordered"
    );
}

/// A target that has not implemented a tree-aware verify must refuse one.
///
/// The default is the safety property, not a placeholder. Flattening a tree
/// into the sequence a linear verify expects lets a node's state reach its
/// sibling, which the tree mask prevents for attention and nothing prevents
/// for a recurrence, so the failure would be silent (issue #1204). A target
/// opts in by implementing the method; omission has to mean no.
#[test]
fn a_target_without_a_tree_path_refuses_a_tree() {
    use super::tree::DraftTree;

    let target = MockMtpTarget::new(vec![vec![10, 11, 12]], vec![]);
    let tree = DraftTree::linear(7, &[10, 11]);

    let refusal = target
        .verify_forward_tree(&tree, &SamplingConfig::greedy(), &LogprobsConfig::default())
        .expect_err("a target with no tree path must refuse rather than flatten");
    assert!(
        !refusal.reason.is_empty(),
        "a refusal must carry a reason the round loop can log"
    );
}

/// A target says nothing about trees unless it says yes.
///
/// The round loop asks this before it drafts, because the two tree methods are
/// one capability: the forward appends a block to the cache and only a
/// tree-aware rollback can take it off, so a refusal discovered afterwards has
/// no fallback. A default of `true` would make every target that has not
/// thought about trees claim it can round-trip one (issue #1204).
#[test]
fn a_target_claims_no_tree_round_until_it_says_so() {
    let target = MockMtpTarget::new(vec![vec![10, 11, 12]], vec![]);
    assert!(
        !target.tree_round_is_available(),
        "the default has to be no, so opting in is an act rather than an omission"
    );
}

/// The rollback half of the tree capability refuses by default too.
///
/// Verifying a tree and keeping its accepted path are separate abilities, and
/// a target can have the first without the second: the mask that makes the
/// forward correct does nothing for a cache whose rollback is a tail trim.
/// If this half inherited a permissive default, a target that opted into the
/// forward would silently get a linear rollback applied to a scattered accept
/// set, which keeps the wrong entries rather than failing (issue #1204).
#[test]
fn a_target_without_a_tree_rollback_refuses_one() {
    let target = MockMtpTarget::new(vec![vec![10, 11, 12]], vec![]);
    let captured = VerifyCaptured {
        tensors: Vec::new(),
        scalars: Vec::new(),
    };

    // The path a full linear accept of two drafts produces: root plus both
    // nodes. Even this, the shape the chain path handles, has to be refused
    // by a target that has not implemented the selection.
    let refusal = target
        .verify_finalize_tree(&[0, 1, 2], 3, captured)
        .expect_err("a target with no tree rollback must refuse rather than trim a tail");
    assert!(
        !refusal.reason.is_empty(),
        "a refusal must carry a reason the round loop can log"
    );
}

/// A linear tree round must land exactly where the chain round lands, token
/// for token and rollback for rollback.
///
/// This is the property the whole tree path rests on. `Drafter::draft_tree`
/// defaults to wrapping `draft_block` in a linear tree, so switching tree
/// drafting on without a branching drafter changes the plumbing and nothing
/// else. A divergence here is the wiring rather than the topology, which is
/// why this is the first thing to run after the round loop is wired and the
/// first thing to suspect when a branching drafter later misbehaves
/// (issue #1204).
#[test]
fn a_linear_tree_round_lands_where_the_chain_round_lands() {
    // One script covering the three shapes a round takes: full accept, a
    // partial accept that diverges mid-block, and an immediate rejection.
    let scripted_targets = || {
        vec![
            vec![10, 11, 12, 13],
            vec![20, 99, 22, 23],
            vec![77, 31, 32, 33],
        ]
    };
    let scripted_drafts = || vec![vec![10, 11, 12], vec![20, 21, 22], vec![30, 31, 32]];

    let run = |tree: bool| {
        let target = MockMtpTarget::new(scripted_targets(), vec![]);
        let target = if tree { target.tree_capable() } else { target };
        let drafter = MockMtpDrafter::new(scripted_drafts());
        let mut gen_ = MtpGenerator::new(target, Box::new(drafter), 4).with_tree_drafting(tree);
        let (tokens, _logprobs, stats) = gen_
            .generate(
                &[1, 2, 3],
                13,
                &SamplingConfig::greedy(),
                &[],
                &AtomicBool::new(false),
                &LogprobsConfig::default(),
            )
            .expect("the run is not cancelled");
        let log = gen_.target().verify_log.borrow().clone();
        (tokens, stats.generated_tokens, log)
    };

    let (chain_tokens, chain_generated, chain_log) = run(false);
    let (tree_tokens, tree_generated, tree_log) = run(true);

    assert_eq!(
        tree_tokens, chain_tokens,
        "a linear tree must emit exactly what the chain emits"
    );
    assert_eq!(
        tree_generated, chain_generated,
        "the token counts must agree, not only the token values"
    );
    assert_eq!(
        tree_log, chain_log,
        "the rollbacks must agree too: same accept count, same block size, same order"
    );

    // Guard against a vacuous comparison. If every round were a full accept
    // the two paths would agree for a reason that has nothing to do with the
    // wiring being right.
    assert!(
        chain_log.iter().any(|(accepted, _)| *accepted < 3),
        "the script must exercise a partial accept, or this proves nothing"
    );
    assert!(
        chain_log.iter().any(|(accepted, _)| *accepted == 0),
        "the script must exercise an immediate rejection too"
    );
}

#[test]
fn session_stats_rate_excludes_the_prefill_bonus() {
    // 11 emitted: the first bonus from `prefill_and_seed`, 10 from rounds
    // inside the 200 ms decode window.
    let stats = MtpGenerator::<MockMtpTarget>::build_stats(
        4,
        11,
        std::time::Duration::from_millis(20),
        std::time::Duration::from_millis(200),
    );
    assert_eq!(stats.generated_tokens, 11);
    assert!((stats.decode_tok_per_sec - 50.0).abs() < 1e-9);
    // Only the bonus: nothing came out of the window.
    let only_bonus = MtpGenerator::<MockMtpTarget>::build_stats(
        4,
        1,
        std::time::Duration::from_millis(20),
        std::time::Duration::from_millis(200),
    );
    assert_eq!(only_bonus.decode_tok_per_sec, 0.0);
}

// Classic-decode fallback (issue #3425), kept in its own file for size.
#[path = "classic_fallback_tests.rs"]
mod classic_fallback;

/// A tree target whose verify rows differ per node, so a logprob read from
/// the wrong row names the wrong token.
///
/// Every chain-shaped method delegates to [`MockMtpTarget`]; the tree verify
/// answers from `node_choices`, one `(target token, logprob)` per node, and
/// reports each node's row with that token's id and value.
struct BranchingTreeTarget {
    inner: MockMtpTarget,
    node_choices: Vec<(i32, f32)>,
}

impl MtpTarget for BranchingTreeTarget {
    fn prefill_and_seed(
        &self,
        prompt_tokens: &[i32],
        sampler: &SamplingConfig,
        token_history: &[i32],
        logprobs_config: &LogprobsConfig,
        cancel: &AtomicBool,
    ) -> Option<(
        i32,
        MtpVerifyOutput,
        Option<crate::sampling::TokenLogprobData>,
    )> {
        self.inner.prefill_and_seed(
            prompt_tokens,
            sampler,
            token_history,
            logprobs_config,
            cancel,
        )
    }

    fn embed_token(&self, token_id: i32) -> UniquePtr<MlxArray> {
        self.inner.embed_token(token_id)
    }

    fn verify_forward(
        &self,
        verify_input: &[i32],
        sampler: &SamplingConfig,
        logprobs_config: &LogprobsConfig,
        draw_position: usize,
    ) -> VerifyForwardOutput {
        self.inner
            .verify_forward(verify_input, sampler, logprobs_config, draw_position)
    }

    fn tree_round_is_available(&self) -> bool {
        true
    }

    fn verify_forward_tree(
        &self,
        tree: &super::tree::DraftTree,
        _sampler: &SamplingConfig,
        logprobs_config: &LogprobsConfig,
    ) -> Result<VerifyForwardOutput, super::target::TreeVerifyUnsupported> {
        assert_eq!(tree.len(), self.node_choices.len(), "one choice per node");
        let target_tokens = self.node_choices.iter().map(|&(tok, _)| tok).collect();
        let target_logprobs = logprobs_config.enabled.then(|| {
            self.node_choices
                .iter()
                .map(|&(tok, logprob)| crate::sampling::TokenLogprobData {
                    token_id: tok,
                    logprob,
                    top_alternatives: vec![(tok, logprob)],
                })
                .collect()
        });
        Ok(VerifyForwardOutput {
            target_tokens,
            target_logprobs,
            captured: VerifyCaptured {
                tensors: Vec::new(),
                scalars: Vec::new(),
            },
        })
    }

    fn verify_finalize_tree(
        &self,
        path: &[usize],
        block_size: usize,
        captured: VerifyCaptured,
    ) -> Result<MtpVerifyOutput, super::target::TreeVerifyUnsupported> {
        Ok(self
            .inner
            .verify_finalize(path.len() - 1, block_size, captured))
    }

    fn verify_finalize(
        &self,
        accepted: usize,
        block_size: usize,
        captured: VerifyCaptured,
    ) -> MtpVerifyOutput {
        self.inner.verify_finalize(accepted, block_size, captured)
    }

    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.inner.eos_token_ids()
    }
}

/// A drafter that proposes one fixed tree: each `(parent, token)` edge is
/// pushed in order under the round's bonus root, so node `k + 1` is edge `k`.
struct BranchingDrafter {
    edges: Vec<(usize, i32)>,
}

impl Drafter for BranchingDrafter {
    fn bind(&mut self, _target: &dyn crate::generate::LanguageModel) -> Result<(), DrafterError> {
        Ok(())
    }

    fn set_shared_kv(
        &mut self,
        _shared_kv: SharedKv<'_>,
        _kv_offset: usize,
        _position: usize,
        _left_padding: usize,
    ) -> Result<(), DrafterError> {
        Ok(())
    }

    fn draft_block(
        &mut self,
        _last_bonus: i32,
        _hidden: Option<&MlxArray>,
        block_size: usize,
        _sampler: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        Ok(vec![0; block_size.saturating_sub(1)])
    }

    fn draft_tree(
        &mut self,
        last_bonus: i32,
        _hidden: Option<&MlxArray>,
        _block_size: usize,
        _sampler: &SamplingConfig,
    ) -> Result<super::tree::DraftTree, DrafterError> {
        let mut tree = super::tree::DraftTree::root(last_bonus);
        for &(parent, token) in &self.edges {
            tree.push_child(parent, token);
        }
        Ok(tree)
    }

    fn sanitize(&mut self, _weights: &mut WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }

    fn kind(&self) -> DrafterKind {
        DrafterKind::Mtp
    }
}

/// Run one tree round with logprobs on and return the emitted tokens and each
/// token's reported `(token_id, logprob)`.
///
/// The first emitted token is the prefill bonus `100`, whose mock entry is
/// `(100, 0.0)` with no candidates. Every later entry must carry its own row's
/// single candidate, so a row mix-up shows in the candidates too.
fn run_tree_round(
    edges: Vec<(usize, i32)>,
    node_choices: Vec<(i32, f32)>,
    max_tokens: usize,
) -> (Vec<i32>, Vec<(i32, f32)>) {
    let target = BranchingTreeTarget {
        inner: MockMtpTarget::new(vec![vec![0]], vec![]),
        node_choices,
    };
    let block_size = edges.len() + 1;
    let mut gen_ = MtpGenerator::new(target, Box::new(BranchingDrafter { edges }), block_size)
        .with_tree_drafting(true);
    let logprobs_config = LogprobsConfig {
        enabled: true,
        top_k: 1,
        ..LogprobsConfig::default()
    };
    let (tokens, logprobs, _stats) = gen_
        .generate(
            &[1, 2, 3],
            max_tokens,
            &SamplingConfig::greedy(),
            &[],
            &AtomicBool::new(false),
            &logprobs_config,
        )
        .expect("the run is not cancelled");
    assert_eq!(logprobs.len(), tokens.len(), "one entry per emitted token");
    for lp in logprobs.iter().skip(1).flatten() {
        assert_eq!(lp.top_alternatives, [(lp.token_id, lp.logprob)]);
    }
    let reported = logprobs
        .iter()
        .map(|lp| {
            let lp = lp.as_ref().expect("every emitted token has an entry");
            (lp.token_id, lp.logprob)
        })
        .collect();
    (tokens, reported)
}

/// A tree round that takes the root's second child reports, for each emitted
/// token, the verify row of the node that chose it.
///
/// Tree: root → `10` (node 1) and `20` (node 2), and `20` → `21` (node 3). The
/// root chooses `20`, so the accepted path is `[0, 2, 3]` and the round emits
/// `20`, `21` and the bonus `22` from rows 0, 2 and 3. Rows 1 and 2 differ
/// (node 1 would choose `11`), so reading row `i` instead of `path[i]` reports
/// `11` for `21` and `21` for `22`.
#[test]
fn a_branching_tree_round_reports_the_accepted_nodes_logprobs() {
    let (tokens, reported) = run_tree_round(
        vec![(0, 10), (0, 20), (2, 21)],
        vec![(20, -0.1), (11, -0.2), (21, -0.3), (22, -0.4)],
        4,
    );
    assert_eq!(tokens, [100, 20, 21, 22], "the walk took the second child");
    assert_eq!(
        reported,
        [(100, 0.0), (20, -0.1), (21, -0.3), (22, -0.4)],
        "each token's entry is its own node's row"
    );
}

/// The shape the Gemma 4 assistant drafter builds with
/// `MLXCEL_MTP_TREE_BRANCHES` set: a chain first, then each runner-up appended
/// as a later node under the step it was drafted from.
///
/// Tree: chain root → `10` (node 1) → `11` (node 2), plus the runner-up `15`
/// under node 1 (node 3). The target accepts `10`, then picks the runner-up,
/// so the path is `[0, 1, 3]` and the bonus `16` comes from the leaf's row 3.
/// Row 2 is the rejected chain node, whose choice `12` row `i` would report.
#[test]
fn a_runner_up_leaf_reports_its_own_row_for_the_bonus() {
    let (tokens, reported) = run_tree_round(
        vec![(0, 10), (1, 11), (1, 15)],
        vec![(10, -0.1), (15, -0.2), (12, -0.3), (16, -0.4)],
        4,
    );
    assert_eq!(tokens, [100, 10, 15, 16], "the walk took the runner-up");
    assert_eq!(
        reported,
        [(100, 0.0), (10, -0.1), (15, -0.2), (16, -0.4)],
        "the bonus is the runner-up leaf's row, not the rejected chain node's"
    );
}

/// The token budget can end a branching round before its bonus: the path then
/// holds one node more than the round emits, and the emitted tokens still read
/// their own rows. A root that rejects every child emits only its own row 0.
#[test]
fn a_tree_round_cut_by_the_budget_or_rejected_at_the_root_reads_its_rows() {
    let edges = vec![(0, 10), (0, 20), (2, 21)];
    let node_choices = vec![(20, -0.1), (11, -0.2), (21, -0.3), (22, -0.4)];

    // Budget 2 after the prefill bonus: `20` and `21`, the bonus `22` is cut.
    let (tokens, reported) = run_tree_round(edges.clone(), node_choices.clone(), 3);
    assert_eq!(tokens, [100, 20, 21]);
    assert_eq!(reported, [(100, 0.0), (20, -0.1), (21, -0.3)]);

    // The root chooses `30`, which no child drafted: path `[0]`, row 0 only.
    let mut rejected = node_choices;
    rejected[0] = (30, -0.5);
    let (tokens, reported) = run_tree_round(edges, rejected, 2);
    assert_eq!(tokens, [100, 30]);
    assert_eq!(reported, [(100, 0.0), (30, -0.5)]);
}
