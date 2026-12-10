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

//! Admissions join the pipelined decode loop without tearing it down
//! (issue #3669, item 2).
//!
//! Before this, every admission (a queued prompt's prefill, a chunk of a
//! parked prefill, a budgeted step with prefill pieces) dropped the stored
//! lookahead: the in-flight step n+1 was waited for, its speculative append
//! unwound, and the next decode tick re-ran step n+1 synchronously over the
//! new membership. Step n+1's forward was computed twice.
//!
//! Now, on a pipelined decode-graph tick (CUDA), step n+1 keeps the old
//! membership and its result is kept:
//!
//! 1. [`BatchScheduler::prepare_admission`] runs before the prefill. It reads
//!    the in-flight step's tokens to the host (the prefill's forward would
//!    wait for the step anyway, since both run on the generation stream) and
//!    stores them with the lookahead. Its speculative append stays: the
//!    lookahead still covers its rows.
//! 2. The admission runs. It does not touch the old rows' caches.
//! 3. The next decode tick sees the stored lookahead's rows plus the new
//!    ones. [`BatchScheduler::pipelined_join_decode`] commits step n+1's
//!    tokens to the old rows, then primes step n+2 over the whole batch, in
//!    which the new rows decode their first token. From the tick after, the
//!    steady pipeline runs over the joined batch.
//!
//! Teardown remains for a preemption (`preempt_sequence` tears the lookahead
//! down first), a cancellation or any other finish (`finalize_completed`),
//! a released decode pad row (the step read it), and a row that stops on
//! step n+1's token (the tick unwinds the old rows and runs synchronously,
//! as the stale path does).
//!
//! `MLXCEL_PIPELINE_ADMISSION_JOIN=0` restores the teardown. Off CUDA the
//! decode-graph mode is off, so no tick is a pipelined graph tick and every
//! admission tears down as before.

use mlxcel_core::engine::StepTokens;

use super::graph_pipeline::LookaheadRead;
use super::*;

/// Environment switch for joining admissions into the pipelined decode loop:
/// `0`/`false`/`off`/`no` turns it off. Unset means on wherever pipelined
/// decode graphs are on (CUDA).
pub(crate) const ADMISSION_JOIN_ENV: &str = "MLXCEL_PIPELINE_ADMISSION_JOIN";

/// Whether [`ADMISSION_JOIN_ENV`] leaves the join on, read once. The
/// scheduler combines it with pipelined decode graphs, as
/// [`admission_join_from`] does.
///
/// Used by: `BatchScheduler` construction
pub(crate) fn admission_join_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| admission_join_from(std::env::var(ADMISSION_JOIN_ENV).ok().as_deref(), true))
}

fn env_off(env: Option<&str>) -> bool {
    matches!(
        env.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Pure resolution of the join: it needs pipelined decode graphs
/// (`BatchScheduler::pipelined_graphs`, false on every backend but CUDA)
/// and the environment not turning it off.
#[must_use]
pub(crate) fn admission_join_from(env: Option<&str>, pipelined_graphs: bool) -> bool {
    pipelined_graphs && !env_off(env)
}

impl BatchScheduler {
    /// Whether admissions join the pipelined decode loop instead of tearing
    /// it down.
    pub(super) fn admission_joins_pipeline(&self) -> bool {
        self.admission_join && self.pipelined_graphs()
    }

    /// Prepare the stored lookahead for an admission or a prefill chunk.
    ///
    /// Without the join (or for an eager lookahead, or with a preemption
    /// pending) this is the old teardown, [`Self::discard_lookahead`]. With
    /// it, a decode-graph lookahead is kept: its step is read now
    /// ([`Self::settle_lookahead`]), so the admission's prefill runs on a
    /// quiet stream and a failure of that step is answered against its own
    /// rows, and the next decode tick joins the new rows to it.
    ///
    /// Used by: the run loop's Prefill arm, `execute_budgeted_step`
    pub(super) fn prepare_admission(&mut self) {
        let Some(la) = self.decode_lookahead.as_ref() else {
            return;
        };
        let graph = matches!(la.read, LookaheadRead::Graph(_));
        let keep = graph && self.admission_joins_pipeline() && !self.should_preempt();
        if keep {
            self.settle_lookahead();
        } else {
            self.discard_lookahead();
            if graph {
                self.batch_observability.record_admission_teardown();
            }
        }
    }

    /// Read a stored lookahead's in-flight decode-graph step to the host and
    /// keep its tokens with it, so nothing of it is in flight any more. Its
    /// speculative append stays. A failed read fails the step's rows as a
    /// failed steady read does. No-op for an idle pipeline or a step already
    /// on the host.
    ///
    /// Used by: [`Self::prepare_admission`], `release_decode_pad_rows`
    pub(super) fn settle_lookahead(&mut self) {
        if !self
            .decode_lookahead
            .as_ref()
            .is_some_and(|la| matches!(la.read, LookaheadRead::Graph(StepTokens::Pending(_))))
        {
            return;
        }
        let mut la = self.decode_lookahead.take().expect("checked above");
        match self.read_lookahead(&mut la) {
            Ok(tokens) => {
                self.decode_lookahead = Some(DecodeLookahead {
                    read: LookaheadRead::Graph(StepTokens::Host(tokens)),
                    ..la
                });
            }
            Err(msg) => self.fail_lookahead_readback(la, None, &msg),
        }
    }

    /// Whether this tick joins newly admitted rows to the stored lookahead
    /// `la`: the join is on, the tick is an armed decode-graph tick and `la`
    /// a decode-graph step (so both run the replayable structure), and
    /// `seq_ids` is `la.ids` plus rows `la` does not cover, each live with
    /// its first token committed.
    pub(super) fn admission_join_applies(
        &self,
        la: &DecodeLookahead,
        seq_ids: &[SequenceId],
    ) -> bool {
        if !self.admission_joins_pipeline()
            || !self.decode_graphs_armed()
            || !matches!(la.read, LookaheadRead::Graph(_))
        {
            return false;
        }
        admission_join_membership(&la.ids, seq_ids, |id| {
            self.active_batch
                .get(id)
                .is_some_and(|seq| !seq.state.is_finished() && !seq.generated_tokens.is_empty())
        })
    }

    /// The join tick: commit step n+1 (`la`) to its rows, then prime step
    /// n+2 over `seq_ids`, `la`'s rows and the newly admitted ones, whose
    /// first token (from their prefill) step n+2 forwards. A row that stops
    /// on step n+1's token unwinds `la`'s rows and runs the tick
    /// synchronously, as a stale lookahead does: only `la`'s rows hold a
    /// speculative append.
    pub(super) fn pipelined_join_decode(
        &mut self,
        mut la: DecodeLookahead,
        seq_ids: &[SequenceId],
    ) {
        let toks = match self.read_lookahead(&mut la) {
            Ok(tokens) => tokens,
            Err(msg) => {
                self.fail_lookahead_readback(la, None, &msg);
                return;
            }
        };
        let mut finishing = toks.len() != la.ids.len();
        if !finishing {
            for (i, &seq_id) in la.ids.iter().enumerate() {
                let Some(seq) = self.active_batch.get(seq_id) else {
                    finishing = true;
                    break;
                };
                if lookahead_token_finishes(
                    toks[i],
                    seq.generated_tokens.len(),
                    seq.max_tokens,
                    &seq.merged_eos,
                    seq.cancelled.load(Ordering::Relaxed),
                ) {
                    finishing = true;
                    break;
                }
            }
        }
        if finishing {
            self.recycle_lookahead_tokens(true, toks);
            let failed = self.apply_lookahead_trim(&la.ids, lookahead_teardown_positions(false));
            drop(la);
            let live = Self::without_failed(seq_ids, &failed);
            if live.is_empty() {
                return;
            }
            self.dispatch_sync_decode(&live);
            self.maybe_prime_lookahead(&live);
            return;
        }
        let committed = la.ids.clone();
        drop(la);
        self.apply_fused_decode_tokens(&committed, &toks);
        self.recycle_lookahead_tokens(true, toks);
        self.batch_observability.record_lookahead_step();
        self.batch_observability.record_admission_join();
        #[cfg(test)]
        {
            self.admission_joins += 1;
        }
        self.maybe_prime_lookahead(seq_ids);
    }
}

/// Both slices contain one id per batch row. Remove retained rows as we
/// visit them and check readiness only for the newly admitted rows.
fn admission_join_membership(
    lookahead_ids: &[SequenceId],
    seq_ids: &[SequenceId],
    mut ready: impl FnMut(SequenceId) -> bool,
) -> bool {
    if lookahead_ids.len() >= seq_ids.len() {
        return false;
    }
    let mut remaining: HashSet<SequenceId> = lookahead_ids.iter().copied().collect();
    seq_ids.iter().all(|&id| remaining.remove(&id) || ready(id)) && remaining.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_teardowns_count_only_graph_lookaheads() {
        let mut sched = super::super::request_memory_tests::scheduler();
        sched.decode_graph_mode = mlxcel_core::step_graph::DecodeGraphMode::Replay;
        sched.decode_graph_pipeline = true;
        sched.admission_join = admission_join_from(Some("0"), sched.pipelined_graphs());

        for (read, count) in [
            (LookaheadRead::Lazy, 0),
            (LookaheadRead::Graph(StepTokens::Host(Vec::new())), 1),
        ] {
            sched.decode_lookahead = Some(DecodeLookahead {
                ids: Vec::new(),
                tokens: UniquePtr::null(),
                read,
            });
            sched.prepare_admission();
            assert!(sched.decode_lookahead.is_none());
            assert_eq!(
                sched
                    .batch_observability
                    .snapshot()
                    .decode_lookahead_admission_teardowns,
                count
            );
        }
    }

    #[test]
    fn admission_join_checks_membership_at_256_rows() {
        let mut rows: Vec<_> = (0..256).map(SequenceId::from_raw).collect();
        let old = rows[..128].to_vec();
        rows.reverse();

        let mut checked = 0;
        assert!(admission_join_membership(&old, &rows, |id| {
            assert!(!old.contains(&id));
            checked += 1;
            true
        }));
        assert_eq!(checked, 128);
        assert!(!admission_join_membership(&old, &rows, |id| id != rows[0]));
        rows[255] = SequenceId::from_raw(256);
        assert!(!admission_join_membership(&old, &rows, |_| true));
    }

    #[test]
    fn admission_join_needs_pipelined_graphs_and_has_a_kill_switch() {
        // Off CUDA the decode-graph mode is off, so `pipelined_graphs` is
        // false and no environment turns the join on.
        for env in [None, Some("1"), Some("on"), Some("0")] {
            assert!(!admission_join_from(env, false), "{env:?}");
        }
        assert!(admission_join_from(None, true));
        assert!(admission_join_from(Some("1"), true));
        for off in ["0", "false", " OFF ", "no"] {
            assert!(!admission_join_from(Some(off), true), "{off}");
        }
    }
}
