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

//! The classic handoff of the B = 1 round loop and the rollback of the round
//! a run ends on (issue #4421).
//!
//! The target here is a token chain whose state is the list of tokens it was
//! fed, so a test can compare the state the loop leaves with the state a
//! classic decode of the same tokens leaves: every committed token but the
//! last. A verify row costs a fixed sleep, which is what the width policy
//! times, so its decisions do not depend on the host.

use std::cell::{Cell, RefCell};
use std::ops::ControlFlow;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use cxx::UniquePtr;

use super::{
    ClassicHandoff, DFlashGenerator, DFlashRunOutput, HANDOFF_MIN_STEPS, SpeculativeTarget,
};
use crate::cache::KVCache;
use crate::drafter::{Drafter, DrafterError, DrafterKind, SharedKv};
use crate::ffi::{self, MlxArray};
use crate::generate::{LanguageModel, SamplingConfig};
use crate::sampling::{LogprobsConfig, TokenLogprobData};

const VOCAB: i32 = 512;
const HIDDEN: i32 = 4;
const ROW_COST: Duration = Duration::from_millis(3);
const FIRST_BONUS: i32 = 7;

/// The token classic decode emits after `token`.
fn next(token: i32) -> i32 {
    (token * 5 + 3) % VOCAB
}

/// `len` tokens of the chain after `first`.
fn chain(first: i32, len: usize) -> Vec<i32> {
    std::iter::successors(Some(next(first)), |&t| Some(next(t)))
        .take(len)
        .collect()
}

/// A target whose one cache is the list of tokens it was fed.
struct ChainTarget {
    adapts: bool,
    final_rollback: bool,
    row_cost: Duration,
}

struct ChainOut {
    logits: UniquePtr<MlxArray>,
    hidden: UniquePtr<MlxArray>,
    rows: i32,
}

impl SpeculativeTarget for ChainTarget {
    type Cache = Vec<i32>;
    type VerifyOut = ChainOut;

    fn capture_layer_ids(&self) -> &[usize] {
        &[]
    }

    fn verify_forward(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
    ) -> Self::VerifyOut {
        let rows = ffi::array_shape(verify_input)[1];
        ffi::eval(verify_input);
        let input: Vec<i32> =
            ffi::array_to_raw_bytes(&ffi::astype(verify_input, crate::dtype::INT32))
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().expect("4 bytes")))
                .collect();
        std::thread::sleep(self.row_cost * rows as u32);
        let mut logits = vec![-10.0f32; (rows * VOCAB) as usize];
        for (row, &token) in input.iter().enumerate() {
            logits[row * VOCAB as usize + next(token) as usize] = 10.0;
        }
        caches[0].extend_from_slice(&input);
        ChainOut {
            logits: ffi::from_slice_f32(&logits, &[1, rows, VOCAB]),
            hidden: ffi::zeros(&[1, rows, HIDDEN], crate::dtype::FLOAT32),
            rows,
        }
    }

    fn adapts_over_probed_widths(&self) -> bool {
        self.adapts
    }

    fn rolls_back_final_round(&self) -> bool {
        self.final_rollback
    }

    fn rollback_partial(
        &self,
        caches: &mut [Self::Cache],
        verify_out: &Self::VerifyOut,
        accepted: i32,
        block_size: i32,
    ) {
        assert_eq!(verify_out.rows, block_size);
        let keep = caches[0].len() - (block_size - accepted - 1) as usize;
        caches[0].truncate(keep);
    }

    fn concat_hidden_for_drafter(&self, verify_out: &Self::VerifyOut) -> UniquePtr<MlxArray> {
        crate::copy(&verify_out.hidden)
    }

    fn verify_logits<'a>(&self, verify_out: &'a Self::VerifyOut) -> &'a MlxArray {
        &verify_out.logits
    }
}

struct Lm;

impl LanguageModel for Lm {
    fn forward(
        &self,
        _: &MlxArray,
        _: &mut [KVCache],
        _: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        ffi::zeros(&[1, 1, 1], crate::dtype::FLOAT32)
    }
    fn make_caches(&self) -> Vec<KVCache> {
        Vec::new()
    }
    fn num_layers(&self) -> usize {
        0
    }
    fn eos_token_ids(&self) -> Vec<i32> {
        Vec::new()
    }
}

/// What the drafter saw, readable after the generator owns it.
#[derive(Default)]
struct Seen {
    /// Context rows of each draft call.
    rows: RefCell<Vec<i32>>,
    drafts: Cell<usize>,
}

/// Proposes the chain from draft call `right_from` on (counted from 1), and
/// a token the chain never emits before that.
struct ScriptedDrafter {
    right_from: usize,
    seen: Rc<Seen>,
}

impl Drafter for ScriptedDrafter {
    fn bind(&mut self, _: &dyn LanguageModel) -> Result<(), DrafterError> {
        Ok(())
    }
    fn set_shared_kv(
        &mut self,
        _: SharedKv<'_>,
        _: usize,
        _: usize,
        _: usize,
    ) -> Result<(), DrafterError> {
        Ok(())
    }
    fn prefer_requested_block_size(&self) -> bool {
        true
    }
    fn draft_block(
        &mut self,
        bonus: i32,
        hidden: Option<&MlxArray>,
        width: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        let hidden = hidden.expect("a draft reads the rows committed since the last one");
        self.seen
            .rows
            .borrow_mut()
            .push(ffi::array_shape(hidden)[1]);
        self.seen.drafts.set(self.seen.drafts.get() + 1);
        Ok(if self.seen.drafts.get() >= self.right_from {
            chain(bonus, width - 1)
        } else {
            vec![VOCAB + 1; width - 1]
        })
    }
    fn sanitize(&mut self, _: &mut crate::weights::WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }
    fn kind(&self) -> DrafterKind {
        DrafterKind::Dflash
    }
}

struct Run {
    generator: DFlashGenerator,
    target: ChainTarget,
    caches: Vec<Vec<i32>>,
    seen: Rc<Seen>,
    /// Tokens the observer was shown.
    observed: Rc<RefCell<Vec<i32>>>,
    max_tokens: usize,
    eos: Vec<i32>,
}

impl Run {
    fn new(
        target: ChainTarget,
        block: u32,
        probed: &[usize],
        right_from: usize,
        max: usize,
    ) -> Self {
        let seen = Rc::new(Seen::default());
        let mut generator = DFlashGenerator::new(
            Box::new(ScriptedDrafter {
                right_from,
                seen: seen.clone(),
            }),
            SamplingConfig::greedy(),
            block,
            0,
        );
        generator.set_probed_widths(probed.to_vec());
        Self {
            generator,
            target,
            // The prompt is not modelled: the state starts empty and the
            // first bonus is the first token fed.
            caches: vec![Vec::new()],
            seen,
            observed: Rc::default(),
            max_tokens: max,
            eos: Vec::new(),
        }
    }

    fn start(&mut self, logprobs: &LogprobsConfig) -> DFlashRunOutput {
        let observed = self.observed.clone();
        let mut observer = move |_: usize, tokens: &[i32], _: &[Option<TokenLogprobData>]| {
            observed.borrow_mut().extend_from_slice(tokens);
            ControlFlow::Continue(())
        };
        self.generator
            .run_observed(
                &self.target,
                &Lm,
                &mut self.caches,
                FIRST_BONUS,
                ffi::zeros(&[1, 1, HIDDEN], crate::dtype::FLOAT32),
                &self.eos,
                self.max_tokens,
                &AtomicBool::new(false),
                logprobs,
                &mut observer,
            )
            .expect("the round loop runs")
    }

    /// The caller's classic steps: feed the last token, take the next, and
    /// capture one hidden row per step.
    fn caller_steps(
        &mut self,
        mut last: i32,
        steps: usize,
    ) -> (Vec<i32>, UniquePtr<MlxArray>, f64) {
        let started = Instant::now();
        let mut tokens = Vec::with_capacity(steps);
        for _ in 0..steps {
            std::thread::sleep(self.target.row_cost);
            self.caches[0].push(last);
            last = next(last);
            tokens.push(last);
        }
        let rows = ffi::zeros(&[1, steps as i32, HIDDEN], crate::dtype::FLOAT32);
        (tokens, rows, started.elapsed().as_secs_f64() * 1000.0)
    }

    fn resume(&mut self, tokens: &[i32], rows: UniquePtr<MlxArray>, ms: f64) -> DFlashRunOutput {
        let observed = self.observed.clone();
        let mut observer = move |_: usize, tokens: &[i32], _: &[Option<TokenLogprobData>]| {
            observed.borrow_mut().extend_from_slice(tokens);
            ControlFlow::Continue(())
        };
        self.generator
            .resume_observed(
                &self.target,
                &mut self.caches,
                tokens,
                rows,
                ms,
                &self.eos,
                self.max_tokens,
                &AtomicBool::new(false),
                &LogprobsConfig::default(),
                &mut observer,
            )
            .expect("the round loop resumes")
    }
}

fn adaptive_target() -> ChainTarget {
    ChainTarget {
        adapts: true,
        final_rollback: true,
        row_cost: ROW_COST,
    }
}

/// A drafter that never lands a draft: the policy measures a drafted round
/// and three classic steps, then asks for the five more that complete its
/// first classic run. Those go to the caller, the loop resumes after them on
/// the state the caller left, and every token is classic decode's. The
/// drafter's context has no hole: the re-try after the resume reads the rows
/// the loop had pending, its own classic rows and the caller's. From its
/// fourth call on the drafter is right, so rounds after a resume accept.
#[test]
fn a_long_classic_run_is_handed_to_the_caller_and_the_loop_resumes() {
    let max = 64;
    let mut run = Run::new(adaptive_target(), 3, &[2, 3], 4, max);
    run.generator.set_classic_handoff(true);
    let mut out = run.start(&LogprobsConfig::default());
    let mut all = vec![FIRST_BONUS];
    let mut handoffs = Vec::new();
    let mut handed_tokens = 0;
    while let Some(handoff) = out.handoff {
        assert!(run.generator.is_suspended());
        assert!(out.tokens.is_empty(), "a suspended run keeps its tokens");
        handoffs.push(handoff);
        all.extend(run.observed.borrow_mut().drain(..));
        // The state a classic step leaves: every committed token but the last.
        assert_eq!(run.caches[0], all[..all.len() - 1], "state at the handoff");
        let last = *all.last().expect("a token");
        let (tokens, rows, ms) = run.caller_steps(last, handoff.steps);
        all.extend_from_slice(&tokens);
        handed_tokens += tokens.len();
        out = run.resume(&tokens, rows, ms);
    }
    all.extend(run.observed.borrow_mut().drain(..));

    assert_eq!(all.len(), max);
    assert_eq!(
        all[1..],
        chain(FIRST_BONUS, max - 1),
        "classic decode's tokens"
    );
    assert_eq!(
        out.tokens,
        all[1..],
        "the final output carries the whole run"
    );
    assert_eq!(run.caches[0], all[..max - 1], "state at the end of the run");
    assert!(!run.generator.is_suspended());

    // The first handed run completes the policy's first classic run of eight
    // after the three steps that timed a decode step.
    assert_eq!(
        handoffs[0],
        ClassicHandoff {
            steps: 5,
            resumes: true
        }
    );
    assert!(handoffs.len() >= 2, "{handoffs:?}");
    assert!(handoffs.iter().all(|h| h.steps >= HANDOFF_MIN_STEPS));
    assert_eq!(out.diagnostics.handed_classic_steps, handed_tokens);
    assert!(
        out.diagnostics.classic_steps > handed_tokens,
        "the loop's own classic steps"
    );
    assert_eq!(out.diagnostics.emitted_tokens, max - 1);

    // No row is lost across a handoff: the third draft, the re-try after the
    // first resume, reads the row of the round before the classic run, the
    // loop's three classic rows and the caller's five; and over the run the
    // drafter is given one row per token that was fed to the target before
    // its last draft.
    let rows = run.seen.rows.borrow();
    assert_eq!(rows[..3], [1, 1, 9], "{rows:?}");
    assert!(rows.iter().all(|&r| r >= 1));
    assert!((rows.iter().sum::<i32>() as usize) < max, "{rows:?}");
    assert!(
        out.diagnostics.accepted_tokens > 0,
        "a round drafted after a resume"
    );
}

/// Without the handoff the same run keeps every classic step in the loop.
#[test]
fn the_loop_keeps_its_classic_steps_unless_asked() {
    let max = 48;
    let mut run = Run::new(adaptive_target(), 3, &[2, 3], usize::MAX, max);
    let out = run.start(&LogprobsConfig::default());
    assert!(out.handoff.is_none());
    assert!(!run.generator.is_suspended());
    assert_eq!(out.tokens, chain(FIRST_BONUS, max - 1));
    assert!(out.diagnostics.classic_steps >= 8);
    assert_eq!(out.diagnostics.handed_classic_steps, 0);
}

/// A run whose caller wants per-token logprobs is not handed: the caller's
/// tokens would arrive without them.
#[test]
fn a_run_with_logprobs_is_not_handed() {
    let max = 48;
    let mut run = Run::new(adaptive_target(), 3, &[2, 3], usize::MAX, max);
    run.generator.set_classic_handoff(true);
    let logprobs = LogprobsConfig {
        enabled: true,
        ..LogprobsConfig::default()
    };
    let out = run.start(&logprobs);
    assert!(out.handoff.is_none());
    assert_eq!(out.tokens, chain(FIRST_BONUS, max - 1));
    assert_eq!(out.logprobs.len(), max - 1);
}

/// The emission budget narrows the last block to a width the gate never
/// probed: the rest of the budget is classic steps, handed with no resume.
/// The caller decodes them and ends the run.
#[test]
fn an_unprobed_tail_is_handed_without_a_resume() {
    let target = ChainTarget {
        adapts: false,
        final_rollback: true,
        row_cost: Duration::ZERO,
    };
    // Emitted counts 1, 9; the next block would be 7 rows wide.
    let mut run = Run::new(target, 8, &[8], 1, 15);
    run.generator.set_classic_handoff(true);
    let out = run.start(&LogprobsConfig::default());
    assert_eq!(
        out.handoff,
        Some(ClassicHandoff {
            steps: 6,
            resumes: false
        })
    );
    let emitted: Vec<i32> = run.observed.borrow().clone();
    assert_eq!(emitted, chain(FIRST_BONUS, 8));
    let mut fed = vec![FIRST_BONUS];
    fed.extend_from_slice(&emitted[..7]);
    assert_eq!(run.caches[0], fed, "every committed token but the last");

    // Hidden rows that do not match the tokens are refused, and the run
    // stays suspended for the caller to end.
    let mut unseen =
        |_: usize, _: &[i32], _: &[Option<TokenLogprobData>]| ControlFlow::Continue(());
    let mismatch = run.generator.resume_observed(
        &run.target,
        &mut run.caches,
        &[1, 2],
        ffi::zeros(&[1, 1, HIDDEN], crate::dtype::FLOAT32),
        1.0,
        &[],
        15,
        &AtomicBool::new(false),
        &LogprobsConfig::default(),
        &mut unseen,
    );
    assert!(matches!(mismatch, Err(DrafterError::DraftFailed { .. })));
    assert!(run.generator.is_suspended());

    let (tokens, _rows, ms) = run.caller_steps(emitted[7], 6);
    assert_eq!([emitted, tokens].concat(), chain(FIRST_BONUS, 14));
    let diagnostics = run
        .generator
        .abandon_suspended(6, ms)
        .expect("a suspended run");
    assert_eq!(diagnostics.handed_classic_steps, 6);
    assert_eq!(diagnostics.classic_steps, 6);
    assert_eq!(diagnostics.emitted_tokens, 14);
    assert!(!run.generator.is_suspended());
    assert!(run.generator.abandon_suspended(0, 0.0).is_none());
}

/// A run that ends inside a round whose drafts were rejected: a target that
/// keeps its state gets the rejected rows rolled back, so the state holds
/// what classic decode forwarded; a target that drops its caches is left as
/// before.
#[test]
fn the_round_a_run_ends_on_is_rolled_back_only_for_a_target_that_keeps_its_state() {
    for final_rollback in [true, false] {
        let target = ChainTarget {
            adapts: false,
            final_rollback,
            row_cost: Duration::ZERO,
        };
        // The drafter is never right, so each round emits one token; the
        // second round is the last and rejects its draft.
        let mut run = Run::new(target, 4, &[2, 3, 4], usize::MAX, 3);
        let out = run.start(&LogprobsConfig::default());
        assert_eq!(out.tokens, chain(FIRST_BONUS, 2));
        let classic = vec![FIRST_BONUS, out.tokens[0]];
        if final_rollback {
            assert_eq!(run.caches[0], classic);
        } else {
            assert_eq!(
                run.caches[0].len(),
                classic.len() + 1,
                "{:?}",
                run.caches[0]
            );
            assert_eq!(run.caches[0][..2], classic);
        }
    }
}

/// Resuming or abandoning a run that is not suspended is an error or a
/// no-op, never a panic.
#[test]
fn resuming_without_a_suspended_run_is_an_error() {
    let mut run = Run::new(adaptive_target(), 3, &[2, 3], usize::MAX, 8);
    let observed = run.observed.clone();
    let mut observer = move |_: usize, tokens: &[i32], _: &[Option<TokenLogprobData>]| {
        observed.borrow_mut().extend_from_slice(tokens);
        ControlFlow::Continue(())
    };
    let result = run.generator.resume_observed(
        &run.target,
        &mut run.caches,
        &[1],
        ffi::zeros(&[1, 1, HIDDEN], crate::dtype::FLOAT32),
        1.0,
        &[],
        8,
        &AtomicBool::new(false),
        &LogprobsConfig::default(),
        &mut observer,
    );
    assert!(matches!(result, Err(DrafterError::DraftFailed { .. })));
    assert!(run.generator.abandon_suspended(1, 1.0).is_none());
}

/// A classic run of the policy that the emission budget ends is handed with
/// no resume: the caller finishes the request, so it need not capture the
/// drafter's rows for a draft that never comes.
#[test]
fn a_classic_run_the_budget_ends_is_handed_without_a_resume() {
    // The schedule of the first test: two drafted rounds and three classic
    // steps that time a step leave five of the eleven tokens to emit, which
    // is the rest of the policy's first classic run of eight.
    let max = 11;
    let mut run = Run::new(adaptive_target(), 3, &[2, 3], usize::MAX, max);
    run.generator.set_classic_handoff(true);
    let out = run.start(&LogprobsConfig::default());
    let handoff = out.handoff.expect("the classic run is handed");
    let emitted = 1 + run.observed.borrow().len();
    assert_eq!(emitted + handoff.steps, max, "{handoff:?} after {emitted}");
    assert_eq!(
        handoff,
        ClassicHandoff {
            steps: 5,
            resumes: false
        }
    );
    let last = *run.observed.borrow().last().expect("a token");
    let (tokens, _rows, ms) = run.caller_steps(last, handoff.steps);
    let mut all = vec![FIRST_BONUS];
    all.extend(run.observed.borrow().iter());
    all.extend_from_slice(&tokens);
    assert_eq!(all[1..], chain(FIRST_BONUS, max - 1));
    let diagnostics = run
        .generator
        .abandon_suspended(handoff.steps, ms)
        .expect("a suspended run");
    assert_eq!(diagnostics.handed_classic_steps, 5);
    assert_eq!(diagnostics.emitted_tokens, max - 1);
    assert!(!run.generator.is_suspended());
}

/// A classic run inside the loop that ends on EOS has already queued the
/// step after it, which forwarded the EOS token. A target that keeps its
/// state gets that step rolled back, so the state holds what classic decode
/// forwarded (every token before the EOS); a target that drops its caches
/// keeps the row, as before.
#[test]
fn a_classic_run_that_ends_on_eos_leaves_the_state_classic_decode_leaves() {
    for final_rollback in [true, false] {
        let target = ChainTarget {
            adapts: true,
            final_rollback,
            row_cost: ROW_COST,
        };
        let max = 48;
        let mut run = Run::new(target, 3, &[2, 3], usize::MAX, max);
        // The seventh token: the second step of the policy's second classic
        // run, after two drafted rounds and the three steps that time one.
        let tokens = chain(FIRST_BONUS, max - 1);
        let eos = tokens[6];
        assert!(!tokens[..6].contains(&eos));
        run.eos = vec![eos];
        let out = run.start(&LogprobsConfig::default());
        assert!(out.handoff.is_none());
        assert_eq!(out.tokens, tokens[..7], "final_rollback {final_rollback}");
        assert_eq!(run.seen.drafts.get(), 2, "the EOS lands in a classic run");
        let mut classic = vec![FIRST_BONUS];
        classic.extend_from_slice(&tokens[..6]);
        if final_rollback {
            assert_eq!(run.caches[0], classic, "the EOS is not forwarded");
        } else {
            classic.push(eos);
            assert_eq!(run.caches[0], classic, "the queued step stays");
        }
    }
}

/// A fresh run on a generator that waits for a resume ends the suspended
/// run: its loop state describes caches and a drafter context the new run
/// resets, so it can be neither resumed nor reported afterwards.
#[test]
fn a_fresh_run_ends_a_suspended_one() {
    let mut run = Run::new(adaptive_target(), 3, &[2, 3], usize::MAX, 64);
    run.generator.set_classic_handoff(true);
    assert!(run.start(&LogprobsConfig::default()).handoff.is_some());
    assert!(run.generator.is_suspended());

    run.generator.set_classic_handoff(false);
    run.caches = vec![Vec::new()];
    run.max_tokens = 3;
    let out = run.start(&LogprobsConfig::default());
    assert!(out.handoff.is_none());
    assert_eq!(out.tokens, chain(FIRST_BONUS, 2));
    assert!(!run.generator.is_suspended());
    let mut unseen =
        |_: usize, _: &[i32], _: &[Option<TokenLogprobData>]| ControlFlow::Continue(());
    let resumed = run.generator.resume_observed(
        &run.target,
        &mut run.caches,
        &[1],
        ffi::zeros(&[1, 1, HIDDEN], crate::dtype::FLOAT32),
        1.0,
        &[],
        3,
        &AtomicBool::new(false),
        &LogprobsConfig::default(),
        &mut unseen,
    );
    assert!(matches!(resumed, Err(DrafterError::DraftFailed { .. })));
    assert!(run.generator.abandon_suspended(0, 0.0).is_none());
}
