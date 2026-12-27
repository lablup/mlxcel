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

//! Unit tests for the per-step token budget planner (issue #3670).
//!
//! Like `tick_policy_tests`, these call the shipped planner and dispatcher,
//! never a copy of them.

use super::*;

fn id(raw: u64) -> SequenceId {
    SequenceId::from_raw(raw)
}

fn prompt(raw: u64, remaining: usize) -> PrefillCandidate {
    PrefillCandidate {
        seq_id: id(raw),
        start: 0,
        remaining,
        chunkable: true,
    }
}

fn state(budget: usize, decode_rows: usize) -> BudgetState {
    BudgetState {
        budget,
        decode_rows,
        free_slots: 8,
        max_prefill_seqs: 4,
        chunk_ceiling: 0,
        parked: None,
        queued: Vec::new(),
        admission_open: true,
    }
}

/// Every boolean `TickState`, for the counter and interval given.
fn all_tick_states(counter: u32, interval: u32) -> Vec<TickState> {
    (0u16..256)
        .map(|bits| TickState {
            speculative_pending: bits & 1 != 0,
            speculative_yielded: bits & 2 != 0,
            chunked_prefill_in_progress: bits & 4 != 0,
            active_is_empty: bits & 8 != 0,
            active_is_full: bits & 16 != 0,
            queue_is_empty: bits & 32 != 0,
            should_preempt: bits & 64 != 0,
            mixed_step_enabled: bits & 128 != 0,
            decode_ticks_since_prefill_grant: counter,
            prefill_grant_interval: interval,
        })
        .collect()
}

#[test]
fn budget_unset_reproduces_decide_tick_over_the_full_state_space() {
    // Every boolean state, on both sides of the #1011 grant threshold, with
    // the grant disabled, and at the saturation edge of the counter.
    for (counter, interval) in [
        (0, 0),
        (0, 16),
        (15, 16),
        (16, 16),
        (17, 16),
        (1, 1),
        (u32::MAX, 16),
        (u32::MAX, u32::MAX),
    ] {
        for tick in all_tick_states(counter, interval) {
            assert_eq!(
                decide_scheduler_tick(&tick, None),
                SchedulerTick::Classic(decide_tick(&tick)),
                "unset budget diverged from decide_tick on {tick:?}"
            );
        }
    }
}

#[test]
fn shipped_default_is_unset_on_every_backend() {
    // Metal (and every other backend) keeps today's alternation by default;
    // the CUDA default waits on the B200 sweep.
    assert_eq!(max_num_batched_tokens_default(), None);
}

#[test]
fn decode_rows_are_always_scheduled() {
    for decode_rows in [0, 1, 7, 32, 64] {
        for budget in [1, 16, 32, 512, 4096] {
            let mut s = state(budget, decode_rows);
            s.queued = vec![prompt(1, 600), prompt(2, 300)];
            s.parked = Some(prompt(9, 1000));
            assert_eq!(plan_budgeted_step(&s).decode_rows, decode_rows);
        }
    }
}

#[test]
fn budget_splits_across_a_parked_prefill_and_two_queued_prompts() {
    let mut s = state(2048, 32);
    s.parked = Some(PrefillCandidate {
        seq_id: id(9),
        start: 1536,
        remaining: 512,
        chunkable: true,
    });
    s.queued = vec![prompt(1, 512), prompt(2, 3000), prompt(3, 512)];
    let step = plan_budgeted_step(&s);
    // 2048 - 32 = 2016 for prefill: 512 to the parked tail, 512 to the first
    // queued prompt, and the 992 left to the second, which is longer than any
    // step's budget, stays partial and so ends the plan ahead of the third.
    assert_eq!(step.decode_rows, 32);
    assert_eq!(
        step.prefill,
        vec![
            PlannedChunk {
                seq_id: id(9),
                start: 1536,
                len: 512,
                admit: false,
                completes: true,
            },
            PlannedChunk {
                seq_id: id(1),
                start: 0,
                len: 512,
                admit: true,
                completes: true,
            },
            PlannedChunk {
                seq_id: id(2),
                start: 0,
                len: 992,
                admit: true,
                completes: false,
            },
        ]
    );
    assert_eq!(step.prefill_tokens() + step.decode_rows, 2048);
}

#[test]
fn a_prompt_that_fits_a_step_of_its_own_is_not_split() {
    // 4096 - 8 leaves room for seven 514-token prompts and 490 tokens of the
    // eighth. The eighth and everything behind it wait for the next step,
    // where the eighth is first in line and runs whole.
    let mut s = state(4096, 8);
    s.max_prefill_seqs = 32;
    s.free_slots = 24;
    s.queued = (1..=9).map(|i| prompt(i, 514)).collect();
    let step = plan_budgeted_step(&s);
    assert_eq!(step.prefill.len(), 7);
    assert!(step.prefill.iter().all(|c| c.completes));

    s.queued.drain(..7);
    let step = plan_budgeted_step(&s);
    assert_eq!(step.prefill[0].seq_id, id(8));
    assert!(step.prefill[0].completes);

    // Nor is it split behind the parked prefill's last piece.
    s.parked = Some(prompt(100, 3800));
    let step = plan_budgeted_step(&s);
    assert_eq!(step.prefill.len(), 1);
    assert!(!step.prefill[0].admit);

    // First in line it starts even when the decode rows leave too little.
    let mut s = state(600, 100);
    s.queued = vec![prompt(1, 514)];
    let step = plan_budgeted_step(&s);
    assert_eq!(step.prefill[0].len, 500);
    assert!(!step.prefill[0].completes);
}

#[test]
fn admission_proceeds_while_a_prefill_is_parked() {
    // A live decode batch, a parked chunked prefill, and a short queued
    // prompt. The classic policy decodes (and holds every admission behind
    // the parked prompt); the budgeted step finishes the parked prompt and
    // admits the queued one in the same tick.
    let tick = TickState {
        chunked_prefill_in_progress: true,
        active_is_empty: false,
        active_is_full: false,
        queue_is_empty: false,
        prefill_grant_interval: PREFILL_GRANT_INTERVAL_DEFAULT,
        ..TickState::default()
    };
    assert_eq!(decide_tick(&tick).choice, TickChoice::Decode);

    let mut s = state(4096, 8);
    s.parked = Some(PrefillCandidate {
        seq_id: id(9),
        start: 2048,
        remaining: 600,
        chunkable: true,
    });
    s.queued = vec![prompt(1, 512)];
    let SchedulerTick::Budgeted(step) = decide_scheduler_tick(&tick, Some(&s)) else {
        panic!("a configured budget must plan a budgeted step");
    };
    assert_eq!(step.decode_rows, 8);
    assert!(step.prefill.iter().any(|c| c.admit && c.seq_id == id(1)));
}

#[test]
fn budget_below_decode_rows_is_decode_only() {
    let mut s = state(16, 32);
    s.parked = Some(prompt(9, 100));
    s.queued = vec![prompt(1, 10)];
    let step = plan_budgeted_step(&s);
    assert_eq!(step.decode_rows, 32);
    assert!(step.prefill.is_empty());
}

#[test]
fn a_prompt_longer_than_the_budget_is_chunked_over_several_steps() {
    let mut s = state(1024, 0);
    s.queued = vec![prompt(1, 3000)];
    let step = plan_budgeted_step(&s);
    assert_eq!(step.prefill.len(), 1);
    assert_eq!(step.prefill[0].len, 1024);
    assert!(!step.prefill[0].completes);
}

#[test]
fn only_the_uncached_suffix_counts_against_the_budget() {
    let mut s = state(1024, 0);
    s.queued = vec![
        PrefillCandidate {
            seq_id: id(1),
            start: 3900,
            remaining: 100,
            chunkable: true,
        },
        prompt(2, 900),
    ];
    let step = plan_budgeted_step(&s);
    assert_eq!(step.prefill.len(), 2);
    assert_eq!(step.prefill[0].start, 3900);
    assert_eq!(step.prefill[0].len, 100);
    assert_eq!(step.prefill[1].len, 900);
}

#[test]
fn an_unsplittable_prompt_runs_whole_or_waits() {
    // Fits the budget left: admitted whole.
    let mut s = state(2048, 4);
    s.queued = vec![
        prompt(1, 512),
        PrefillCandidate {
            seq_id: id(2),
            start: 0,
            remaining: 1200,
            chunkable: false,
        },
    ];
    let step = plan_budgeted_step(&s);
    assert_eq!(step.prefill.len(), 2);
    assert_eq!(step.prefill[1].len, 1200);

    // Does not fit what is left after another prompt: it waits, and nothing
    // behind it is admitted ahead of it.
    let mut s = state(1024, 4);
    s.queued = vec![
        prompt(1, 512),
        PrefillCandidate {
            seq_id: id(2),
            start: 0,
            remaining: 1200,
            chunkable: false,
        },
        prompt(3, 10),
    ];
    let step = plan_budgeted_step(&s);
    assert_eq!(step.prefill.len(), 1);
    assert_eq!(step.prefill[0].seq_id, id(1));

    // Longer than the whole budget but first in line: admitted whole so it
    // cannot wait forever.
    let mut s = state(1024, 4);
    s.queued = vec![PrefillCandidate {
        seq_id: id(2),
        start: 0,
        remaining: 5000,
        chunkable: false,
    }];
    let step = plan_budgeted_step(&s);
    assert_eq!(step.prefill.len(), 1);
    assert_eq!(step.prefill[0].len, 5000);
    assert!(step.prefill[0].completes);
}

#[test]
fn slots_and_the_prefill_sequence_cap_bound_admission() {
    let mut s = state(100_000, 0);
    s.queued = (1..=6).map(|i| prompt(i, 10)).collect();
    s.free_slots = 2;
    assert_eq!(plan_budgeted_step(&s).prefill.len(), 2);

    s.free_slots = 8;
    s.max_prefill_seqs = 3;
    assert_eq!(plan_budgeted_step(&s).prefill.len(), 3);

    // The parked prefill counts against --max-batch-prefill.
    s.parked = Some(prompt(9, 10));
    let step = plan_budgeted_step(&s);
    assert_eq!(step.prefill.len(), 3);
    assert!(!step.prefill[0].admit);
}

#[test]
fn closed_admission_still_advances_the_parked_prefill() {
    let mut s = state(4096, 4);
    s.parked = Some(prompt(9, 100));
    s.queued = vec![prompt(1, 10)];
    s.admission_open = false;
    let step = plan_budgeted_step(&s);
    assert_eq!(step.prefill.len(), 1);
    assert!(!step.prefill[0].admit);
}

#[test]
fn the_chunk_ceiling_caps_each_prompt() {
    let mut s = state(8192, 0);
    s.chunk_ceiling = 2048;
    s.queued = vec![prompt(1, 1000), prompt(2, 5000), prompt(3, 10)];
    let step = plan_budgeted_step(&s);
    assert_eq!(step.prefill.len(), 2);
    assert_eq!(step.prefill[1].len, 2048);
    assert!(!step.prefill[1].completes);
}

/// Invariants over a swept space of planner states.
#[test]
fn planner_invariants_hold_over_a_swept_state_space() {
    let remainders = [1usize, 7, 512, 3000];
    for budget in [1usize, 8, 64, 1024, 4096] {
        for decode_rows in [0usize, 1, 8, 32, 128] {
            for parked in [None, Some(5usize), Some(700), Some(5000)] {
                for queued_n in 0..=4u64 {
                    for ceiling in [0usize, 512] {
                        for free_slots in [0usize, 1, 4] {
                            let mut s = state(budget, decode_rows);
                            s.chunk_ceiling = ceiling;
                            s.free_slots = free_slots;
                            s.parked = parked.map(|r| prompt(100, r));
                            s.queued = (0..queued_n)
                                .map(|i| prompt(i, remainders[i as usize % remainders.len()]))
                                .collect();
                            check_invariants(&s, &plan_budgeted_step(&s));
                        }
                    }
                }
            }
        }
    }
}

fn check_invariants(s: &BudgetState, step: &BudgetedStep) {
    assert_eq!(step.decode_rows, s.decode_rows);
    // Never more prefill than the budget left after decode (every candidate
    // here is splittable).
    assert!(step.prefill_tokens() <= s.budget.saturating_sub(s.decode_rows));
    assert!(step.prefill.len() <= s.max_prefill_seqs);
    assert!(step.prefill.iter().all(|c| c.len > 0));
    if s.chunk_ceiling > 0 {
        assert!(step.prefill.iter().all(|c| c.len <= s.chunk_ceiling));
    }
    // At most one prompt left mid-prefill, and it is the last piece.
    let partial: Vec<usize> = step
        .prefill
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.completes)
        .map(|(i, _)| i)
        .collect();
    assert!(partial.len() <= 1);
    if let Some(&i) = partial.first() {
        assert_eq!(i, step.prefill.len() - 1);
    }
    // The parked prefill, when scheduled, comes first; admissions are a FIFO
    // prefix of the queue and fit the free slots.
    let admits: Vec<&PlannedChunk> = step.prefill.iter().filter(|c| c.admit).collect();
    if step.prefill.first().is_some_and(|c| !c.admit) {
        assert_eq!(step.prefill[0].seq_id, s.parked.unwrap().seq_id);
    }
    assert!(step.prefill.iter().skip(1).all(|c| c.admit));
    assert!(admits.len() <= s.free_slots);
    for (planned, queued) in admits.iter().zip(&s.queued) {
        assert_eq!(planned.seq_id, queued.seq_id);
        assert_eq!(planned.start, queued.start);
    }
    // An unfinished parked prefill blocks admissions behind it.
    if step
        .prefill
        .first()
        .is_some_and(|c| !c.admit && !c.completes)
    {
        assert!(admits.is_empty());
    }
}
