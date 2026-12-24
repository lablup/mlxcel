// Copyright 2026 Lablup Inc.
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

//! The two burst runners with a real plain DFlash drafter on a real (tiny)
//! target: one that fits drafts, one that does not is a request error and stays
//! in its slot (issue #4061).

use super::*;
use crate::models::dense_speculative::tests::{self as dense, plain_drafter, tiny_qwen3};
use crate::models::qwen3_5_tests::two_layer_model;
use crate::server::SpeculativeDispatch;
use mlxcel_core::prefill_plan::PrefillSplits;

/// Run both runners and return what each gave, with the slot checked.
fn bursts<T: DFlashTargetModel>(
    target: &T,
    drafter: impl Fn() -> Box<dyn Drafter>,
) -> [Result<Vec<Vec<i32>>, String>; 2] {
    let prompts = vec![vec![1, 2, 3], vec![3, 2, 1]];
    let sampling = SamplingConfig::greedy();
    let finish = |slot: &mut WorkerDrafterSlot, result: Result<_, BurstOutcome>| {
        let drafter = slot.take().expect("the drafter is back in its slot");
        assert_eq!(drafter.kind(), DrafterKind::Dflash);
        result.map_err(|outcome| match outcome {
            BurstOutcome::Error(reason) => reason,
            BurstOutcome::DeclineToClassic | BurstOutcome::Cancelled => {
                panic!("this outcome hides the reason")
            }
        })
    };

    let mut slot = WorkerDrafterSlot::from_dispatch(&SpeculativeDispatch::Disabled);
    let mut tokens = Vec::new();
    let single = run_dflash_on_target(
        target,
        &prompts[0],
        &sampling,
        &[],
        &[],
        drafter(),
        4,
        6,
        &mut slot,
        &AtomicBool::new(false),
        &Default::default(),
        (prompts[0].len().into(), PrefillSplits::NONE),
        None,
        &mut collect_rows(&mut tokens),
    )
    .map(|_| ());
    let single = finish(&mut slot, single).map(|()| std::mem::take(&mut tokens));
    let batched = run_dflash_batched_on_target(
        target,
        &prompts,
        &sampling,
        &[],
        drafter(),
        4,
        6,
        Vec::new(),
        &mut slot,
        &mut collect_rows(&mut tokens),
    );
    let batched = finish(&mut slot, batched).map(|()| tokens);
    [single, batched]
}

/// Both runners refuse the drafter with a reason that has `parts`.
fn assert_refused<T: DFlashTargetModel>(
    target: &T,
    (width, vocab, taps): (i32, i32, &[usize]),
    parts: [&str; 2],
) {
    let drafter = || plain_drafter(width, vocab, taps);
    // First, because MLX ends the process when a burst runs such a pairing.
    drafter()
        .validate_target_compat(target)
        .expect_err("the pairing must be refused");
    for result in bursts(target, || Box::new(drafter())) {
        let reason = result.expect_err("the burst must fail");
        assert!(parts.iter().all(|part| reason.contains(part)), "{reason}");
    }
}

#[test]
fn a_plain_drafter_for_another_target_is_a_request_error() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let qwen35 = two_layer_model();
    let width = ["hidden_size is 16", "target's is 8"];
    assert_refused(&qwen35, (16, 8, &[0, 1]), width);
    assert_refused(&qwen35, (8, 8, &[0, 2]), ["layer index 2 ", "2 layers"]);
    let width = ["hidden_size is 16", "target's is 64"];
    assert_refused(&tiny_qwen3(), (16, dense::VOCAB, &[1, 3]), width);
}

#[test]
fn a_plain_drafter_for_this_target_drafts() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let [single, batched] = bursts(&two_layer_model(), || {
        Box::new(plain_drafter(8, 8, &[0, 1]))
    });
    let (single, batched) = (single.expect("B = 1"), batched.expect("batched"));
    assert_eq!((single.len(), batched.len()), (1, 2));
    for row in single.iter().chain(&batched) {
        assert!(!row.is_empty() && row.iter().all(|id| (0..8).contains(id)));
    }
}
