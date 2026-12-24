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

//! The Glimmer burst stops drafting where the drafter does not pay (issue
//! #4260), on the synthetic two-layer decoder with a scripted drafter.

use std::sync::atomic::AtomicBool;
use std::time::Duration;

use super::speculative_tests::spec_model;
use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use mlxcel_core::drafter::dflash::{DFlashGenerator, SpeculativeTarget};
use mlxcel_core::drafter::{
    Drafter, DrafterError, DrafterKind, RowDraftInput, RowDrafts, SharedKv,
};
use mlxcel_core::generate::SamplingConfig;

/// Proposes `propose(bonus, i)` for draft position `i`, after `cost`.
pub(crate) struct ScriptedDrafter {
    pub(crate) propose: Box<dyn Fn(i32, usize) -> i32>,
    pub(crate) cost: Duration,
    /// The context window it declares.
    pub(crate) window: Option<usize>,
    /// `(row, skipped, hidden rows)` of every row draft.
    pub(crate) seen: std::rc::Rc<std::cell::RefCell<Vec<(usize, usize, i32)>>>,
}

impl Drafter for ScriptedDrafter {
    fn bind(&mut self, _target: &dyn LanguageModel) -> Result<(), DrafterError> {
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

    fn dflash_target_layer_ids(&self) -> Option<&[usize]> {
        Some(&[0, 1])
    }

    fn configured_block_size(&self) -> Option<usize> {
        Some(4)
    }

    fn draft_block(
        &mut self,
        last_bonus: i32,
        _hidden: Option<&MlxArray>,
        block_size: usize,
        _sampler: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        std::thread::sleep(self.cost);
        Ok((1..block_size)
            .map(|i| (self.propose)(last_bonus, i))
            .collect())
    }

    fn context_window(&self) -> Option<usize> {
        self.window
    }

    fn is_muse_assistant(&self) -> bool {
        true
    }

    /// The script never reads the sampler, like the assistant.
    fn supports_sampled_verify(&self) -> bool {
        true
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
        std::thread::sleep(self.cost);
        self.seen.borrow_mut().extend(rows.iter().map(|row| {
            let hidden = mlxcel_core::array_shape(row.hidden)[1];
            (row.row, row.skipped, hidden)
        }));
        let tokens: Vec<i32> = rows
            .iter()
            .flat_map(|row| (1..block_size).map(|i| (self.propose)(row.last_bonus, i)))
            .collect();
        let n = rows.len() as i32;
        Ok(RowDrafts {
            tokens: mlxcel_core::from_slice_i32(&tokens, &[n, block_size as i32 - 1]),
            finite: mlxcel_core::from_slice_i32(&vec![1; rows.len()], &[n]),
        })
    }

    fn sanitize(&mut self, _weights: &mut WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }

    fn kind(&self) -> DrafterKind {
        DrafterKind::Dflash
    }
}

/// The greedy continuation of `prompt` by single-token steps, first bonus
/// included.
pub(crate) fn greedy_chain(
    wrapper: &MuseGlimmerTextWrapper,
    prompt: &[i32],
    tokens: usize,
) -> Vec<i32> {
    let mut caches = wrapper.make_speculative_caches();
    let mut input = prompt.to_vec();
    (0..tokens)
        .map(|_| {
            let ids = mlxcel_core::from_slice_i32(&input, &[1, input.len() as i32]);
            let out = wrapper.prefill_forward_with_capture_layers(&ids, &mut caches, &[]);
            let last = last_argmax(&out.logits);
            input = vec![last];
            last
        })
        .collect()
}

fn last_argmax(logits: &MlxArray) -> i32 {
    let shape = mlxcel_core::array_shape(logits);
    let row = mlxcel_core::slice(logits, &[0, shape[1] - 1, 0], &[1, shape[1], shape[2]]);
    mlxcel_core::item_i32(&mlxcel_core::astype(
        &mlxcel_core::argmax_last_axis(&row),
        mlxcel_core::dtype::INT32,
    ))
}

/// Issue #4260 item 1. A drafter whose proposals the target never accepts,
/// and which costs more than a decode step, must stop drafting: before the
/// policy ran for Glimmer every round of this burst drafted. The text stays
/// the target's own greedy chain.
#[test]
fn a_low_acceptance_burst_stops_drafting() {
    let _guard = mlx_test_guard();
    let wrapper = MuseGlimmerTextWrapper::new(spec_model(4));
    let prompt = [1, 2, 3, 4, 5, 6];
    let max_tokens = 80;
    let expected = greedy_chain(&wrapper, &prompt, max_tokens);

    let mut caches = wrapper.make_speculative_caches();
    wrapper.enable_speculative_buffers(&mut caches, speculative_buffer_size(16));
    let ids = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
    let prefill = wrapper.prefill_forward_with_capture_layers(&ids, &mut caches, &[0, 1]);
    let bonus = last_argmax(&prefill.logits);
    let hidden = wrapper.concat_hidden_for_drafter(&prefill);

    let drafter = ScriptedDrafter {
        // An id the chain is checked not to use below.
        propose: Box::new(|_, _| UNUSED),
        cost: Duration::from_millis(8),
        window: None,
        seen: Default::default(),
    };
    const UNUSED: i32 = 0;
    assert!(
        !expected.contains(&UNUSED),
        "the script needs a token the chain never emits: {expected:?}"
    );
    let mut generator = DFlashGenerator::new(Box::new(drafter), SamplingConfig::greedy(), 16, 0);
    generator.set_probed_widths(probed_verify_widths(16));
    let out = generator
        .run(
            &wrapper,
            &wrapper,
            &mut caches,
            bonus,
            hidden,
            &[],
            max_tokens,
            &AtomicBool::new(false),
            &Default::default(),
        )
        .expect("burst");

    let mut tokens = vec![bonus];
    tokens.extend(&out.tokens);
    assert_eq!(tokens, expected, "the switch must not change greedy text");
    let drafted = out.diagnostics.rounds - out.diagnostics.classic_steps;
    assert!(
        out.diagnostics.classic_steps > 5 * drafted,
        "a drafter that never pays must give way to classic steps: {drafted} drafted rounds, \
         {} classic steps",
        out.diagnostics.classic_steps
    );
}
