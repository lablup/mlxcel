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

//! The prompt prefill of a Muse Glimmer burst and window through the server's
//! runners (issue #4308): the forwards it makes, and the context rows and
//! positions the drafter is handed.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use mlxcel_core::drafter::{DrafterError, RowDraftInput, RowDrafts};
use mlxcel_core::prefill_plan::{PrefillCaps, PrefillChunk, PrefillPlan, PrefillSplits};
use mlxcel_core::speculative::round_observer::run_to_end;
use mlxcel_core::weights::WeightMap;

use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::muse_glimmer::speculative_tests::spec_model;
use crate::models::muse_glimmer::{cancel_during_prefill_forward, take_prefill_forwards};
use crate::server::SpeculativeDispatch;
use crate::server::batch::dflash_rows::{RowRequest, run_dflash_rows_on_target};

/// The first context a row (0 at B = 1) was handed: rows left out, and values.
type Context = (usize, usize, Vec<f32>);

/// Proposes token 0 and records the first context of every row.
struct ContextRecorder {
    window: Option<usize>,
    skipped: usize,
    seen: Rc<RefCell<Vec<Context>>>,
}

impl ContextRecorder {
    fn record(&self, row: usize, skipped: usize, hidden: &MlxArray) {
        let mut seen = self.seen.borrow_mut();
        if seen.iter().all(|(known, ..)| *known != row) {
            seen.push((row, skipped, mlxcel_core::utils::array_to_vec_f32(hidden)));
        }
    }
}

impl Drafter for ContextRecorder {
    fn bind(&mut self, _target: &dyn LanguageModel) -> Result<(), DrafterError> {
        Ok(())
    }
    fn dflash_target_layer_ids(&self) -> Option<&[usize]> {
        Some(&[0, 1])
    }
    fn configured_block_size(&self) -> Option<usize> {
        Some(4)
    }
    fn is_muse_assistant(&self) -> bool {
        true
    }
    fn context_window(&self) -> Option<usize> {
        self.window
    }
    fn skip_context(&mut self, positions: usize) {
        self.skipped += positions;
    }
    fn draft_block(
        &mut self,
        _last_bonus: i32,
        hidden: Option<&MlxArray>,
        block_size: usize,
        _sampler: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        self.record(0, self.skipped, hidden.expect("context rows"));
        Ok(vec![0; block_size - 1])
    }
    fn drafts_rows(&self) -> bool {
        true
    }
    fn draft_rows(
        &mut self,
        rows: &[RowDraftInput<'_>],
        block_size: usize,
        _sampler: &SamplingConfig,
    ) -> Result<RowDrafts, DrafterError> {
        for row in rows {
            self.record(row.row, row.skipped, row.hidden);
        }
        let n = rows.len();
        Ok(RowDrafts {
            tokens: mlxcel_core::from_slice_i32(
                &vec![0; n * (block_size - 1)],
                &[n as i32, block_size as i32 - 1],
            ),
            finite: mlxcel_core::from_slice_i32(&vec![1; n], &[n as i32]),
        })
    }
    fn sanitize(&mut self, _weights: &mut WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }
    fn kind(&self) -> DrafterKind {
        DrafterKind::Dflash
    }
}

struct Run {
    /// Input length of every prefill forward, in order.
    forwards: Vec<usize>,
    contexts: Vec<Context>,
}

fn prompts() -> Vec<(Vec<i32>, PrefillSplits)> {
    let prompt = |len: usize, stride: usize| (0..len).map(move |i| ((i * stride + 1) % 8) as i32);
    vec![
        (prompt(3, 3).collect(), PrefillSplits::NONE),
        (prompt(17, 5).collect(), PrefillSplits::NONE),
        (prompt(22, 3).collect(), PrefillSplits::from_points(&[15])),
        (prompt(8, 7).collect(), PrefillSplits::from_points(&[7])),
    ]
}

fn single(
    target: &MuseGlimmerTextWrapper,
    prompt: &[i32],
    splits: PrefillSplits,
    chunk: PrefillChunk,
    window: Option<usize>,
) -> Run {
    let seen = Rc::<RefCell<Vec<Context>>>::default();
    let drafter = Box::new(ContextRecorder {
        window,
        skipped: 0,
        seen: seen.clone(),
    });
    let mut slot = WorkerDrafterSlot::from_dispatch(&SpeculativeDispatch::Disabled);
    take_prefill_forwards();
    let run = run_dflash_on_target(
        target,
        prompt,
        &SamplingConfig::greedy(),
        &[],
        &[],
        drafter,
        4,
        6,
        &mut slot,
        &AtomicBool::new(false),
        &Default::default(),
        (chunk, splits),
        None,
        &mut run_to_end,
    );
    assert!(run.is_ok(), "the burst runs");
    Run {
        forwards: take_prefill_forwards(),
        contexts: seen.take(),
    }
}

fn window_run(target: &MuseGlimmerTextWrapper, chunk: PrefillChunk, window: Option<usize>) -> Run {
    let rows: Vec<RowRequest> = prompts()
        .into_iter()
        .map(|(prompt, prefill_splits)| RowRequest {
            prompt,
            prefill_splits,
            max_tokens: 6,
            cancel: Arc::default(),
        })
        .collect();
    let seen = Rc::<RefCell<Vec<Context>>>::default();
    let drafter = Box::new(ContextRecorder {
        window,
        skipped: 0,
        seen: seen.clone(),
    });
    let mut slot = WorkerDrafterSlot::from_dispatch(&SpeculativeDispatch::Disabled);
    take_prefill_forwards();
    let run = run_dflash_rows_on_target(
        target,
        &rows,
        &SamplingConfig::greedy(),
        &[],
        drafter,
        chunk,
        4,
        vec![vec![2, 3, 4]; rows.len() + 1],
        &mut slot,
        &mut run_to_end,
        &mut |_, _| {},
    );
    assert!(run.is_ok(), "the window runs");
    Run {
        forwards: take_prefill_forwards(),
        contexts: seen.take(),
    }
}

/// At B = 1 and for every row of a window the prefill forwards the ranges of
/// the scheduler's plan, none longer than an explicit chunk.
#[test]
fn bursts_and_windows_forward_the_plans_pieces() {
    let _guard = mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let target = MuseGlimmerTextWrapper::new(spec_model(4));
    let chunk = PrefillChunk::fixed(5);
    let mut every_row = Vec::new();
    for (prompt, splits) in prompts() {
        let caps = PrefillCaps::for_model(&target, false);
        let planned: Vec<usize> = PrefillPlan::with_prefix(prompt.len(), 0, splits, chunk, caps)
            .ranges()
            .iter()
            .map(ExactSizeIterator::len)
            .collect();
        assert!(planned.iter().all(|&len| len <= 5), "{planned:?}");
        let run = single(&target, &prompt, splits, chunk, Some(4));
        assert_eq!(run.forwards, planned, "{} tokens", prompt.len());
        every_row.extend(planned);
    }
    assert!(every_row.len() > prompts().len(), "a prompt has pieces");
    assert_eq!(window_run(&target, chunk, Some(4)).forwards, every_row);
}

/// The burst prefill hands back the one logits row the first token is sampled
/// from.
#[test]
fn the_burst_prefill_projects_the_last_row_only() {
    let _guard = mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let target = MuseGlimmerTextWrapper::new(spec_model(4));
    for (prompt, splits) in prompts() {
        for chunk in [5, 2048] {
            let mut caches = target.make_dflash_caches();
            let out = target.prefill_burst(
                &mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]),
                &mut caches,
                &[0, 1],
                PrefillChunk::fixed(chunk),
                splits,
                None,
                &AtomicBool::new(false),
            );
            let out = out.expect("not cancelled");
            assert_eq!(mlxcel_core::array_shape(&out.logits)[..2], [1, 1]);
        }
    }
}

/// Whatever the partition and the drafter's window, the drafter's context is
/// the tail of the unchunked, unbounded one, and the rows left out are
/// counted, for prompts shorter and longer than the window.
#[test]
fn the_drafter_sees_the_same_context_rows_at_the_same_positions() {
    let _guard = mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let target = MuseGlimmerTextWrapper::new(spec_model(4));
    let whole = PrefillChunk::fixed(0);
    let expected: Vec<Vec<f32>> = prompts()
        .iter()
        .map(|(prompt, _)| {
            let run = single(&target, prompt, PrefillSplits::NONE, whole, None);
            assert_eq!(run.forwards, [prompt.len()]);
            assert_eq!(run.contexts[0].1, 0);
            run.contexts[0].2.clone()
        })
        .collect();
    let check = |name: &str, len: usize, context: &Context, all: &[f32], window: usize| {
        let (_, skipped, values) = context;
        assert_eq!(*skipped, len.saturating_sub(window), "{name}: skipped");
        let tail = &all[all.len() / len * skipped..];
        assert_eq!(values.len(), tail.len(), "{name}: rows");
        for (got, want) in values.iter().zip(tail) {
            assert!((got - want).abs() < 1e-4, "{name}: {got} vs {want}");
        }
    };
    for window in [6, 64] {
        for chunk in [5, 2048] {
            let chunk = PrefillChunk::fixed(chunk);
            for ((prompt, splits), all) in prompts().iter().zip(&expected) {
                let run = single(&target, prompt, *splits, chunk, Some(window));
                check("B = 1", prompt.len(), &run.contexts[0], all, window);
            }
            let run = window_run(&target, chunk, Some(window));
            assert_eq!(run.contexts.len(), prompts().len());
            for context in &run.contexts {
                let (prompt, _) = &prompts()[context.0];
                let name = format!("window row {}", context.0);
                check(&name, prompt.len(), context, &expected[context.0], window);
            }
        }
    }
}

/// A request cancelled while a piece of its prefill runs forwards no further
/// piece, as a B = 1 burst and as a window row (issue #4308). It hands the
/// drafter no context and emits no token, the drafter is back in its slot, and
/// the other rows get the tokens they get without the cancel.
#[test]
fn a_cancel_during_the_prefill_stops_at_the_next_piece() {
    let _guard = mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let target = MuseGlimmerTextWrapper::new(spec_model(4));
    let chunk = PrefillChunk::fixed(5);
    let recorder = |seen: &Rc<RefCell<Vec<Context>>>| {
        Box::new(ContextRecorder {
            window: Some(4),
            skipped: 0,
            seen: seen.clone(),
        })
    };
    let pieces: Vec<Vec<usize>> = prompts()
        .iter()
        .map(|(prompt, splits)| single(&target, prompt, *splits, chunk, Some(4)).forwards)
        .collect();
    let long = 1;
    assert!(pieces[long].len() > 2, "{pieces:?}");

    let (prompt, splits) = &prompts()[long];
    let cancel = Arc::new(AtomicBool::new(false));
    let seen = Rc::<RefCell<Vec<Context>>>::default();
    let mut slot = WorkerDrafterSlot::from_dispatch(&SpeculativeDispatch::Disabled);
    take_prefill_forwards();
    cancel_during_prefill_forward(2, cancel.clone());
    let run = run_dflash_on_target(
        &target,
        prompt,
        &SamplingConfig::greedy(),
        &[],
        &[],
        recorder(&seen),
        4,
        6,
        &mut slot,
        &cancel,
        &Default::default(),
        (chunk, *splits),
        None,
        &mut run_to_end,
    );
    assert!(matches!(run, Err(BurstOutcome::Cancelled)));
    assert_eq!(take_prefill_forwards(), pieces[long][..2]);
    assert!(seen.borrow().is_empty());
    assert!(slot.take().is_some(), "the drafter is back in its slot");

    let window = |leaves: Option<usize>| {
        let rows: Vec<RowRequest> = prompts()
            .into_iter()
            .map(|(prompt, prefill_splits)| RowRequest {
                prompt,
                prefill_splits,
                max_tokens: 6,
                cancel: Arc::default(),
            })
            .collect();
        let seen = Rc::<RefCell<Vec<Context>>>::default();
        let mut slot = WorkerDrafterSlot::from_dispatch(&SpeculativeDispatch::Disabled);
        let mut tokens = vec![Vec::new(); rows.len()];
        let mut ended = vec![false; rows.len()];
        take_prefill_forwards();
        if let Some(row) = leaves {
            let before: usize = pieces[..row].iter().map(Vec::len).sum();
            cancel_during_prefill_forward(before + 2, rows[row].cancel.clone());
        }
        let run = run_dflash_rows_on_target(
            &target,
            &rows,
            &SamplingConfig::greedy(),
            &[],
            recorder(&seen),
            chunk,
            4,
            vec![vec![2, 3, 4]; rows.len() + 1],
            &mut slot,
            &mut collect_rows(&mut tokens),
            &mut |row, _| ended[row] = true,
        );
        assert!(
            ended
                .iter()
                .zip(&tokens)
                .all(|(&ended, row)| ended != row.is_empty())
        );
        assert!(run.is_ok(), "the window runs");
        assert!(slot.take().is_some(), "the drafter is back in its slot");
        (take_prefill_forwards(), tokens)
    };
    let (_, mut expected) = window(None);
    assert!(expected.iter().all(|row| !row.is_empty()));
    let (forwards, tokens) = window(Some(long));
    let mut planned = pieces.clone();
    planned[long].truncate(2);
    assert_eq!(forwards, planned.concat());
    expected[long].clear();
    assert_eq!(tokens, expected);
}
