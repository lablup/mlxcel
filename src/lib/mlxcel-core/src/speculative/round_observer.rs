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

//! The hook a speculative run gives its caller after every round.
//!
//! A run-to-completion loop owns the thread until its rows end, so what ends a
//! request beyond its EOS ids and budget (stop strings, generation bounds, loop
//! detection) has to reach the loop while it runs. The loop hands each row's
//! new tokens to the observer as soon as they are committed, and the observer's
//! answer ends the row the way an EOS token does (issue #4403).

use std::ops::ControlFlow;

use crate::sampling::TokenLogprobData;

/// Called with a row's index and the tokens one round committed for it, with
/// their log-probabilities when the run captures them (empty otherwise).
/// [`ControlFlow::Break`] ends the row: it takes part in no later round.
///
/// Every token a run commits is passed exactly once, in order, and none after
/// a `Break` or after the row's own end. The tokens are on the host already, so
/// the call costs no device work.
///
/// Used by: `DFlashGenerator::run_observed`,
/// `DFlashRowsGenerator::run_observed`,
/// `DFlashBatchedGenerator::run_batched_observed`,
/// `MtpGenerator::generate_observed`,
/// `MtpGenerator::step_session_observed`,
/// `MtpBatchedGenerator::run_batched_observed`; implemented by the server's
/// speculative bursts and its MTP tick slice.
pub type RoundObserver<'a> =
    dyn FnMut(usize, &[i32], &[Option<TokenLogprobData>]) -> ControlFlow<()> + 'a;

/// The observer of a caller that reads the tokens from the run's output: every
/// row runs to its EOS token or its budget.
pub fn run_to_end(_: usize, _: &[i32], _: &[Option<TokenLogprobData>]) -> ControlFlow<()> {
    ControlFlow::Continue(())
}
