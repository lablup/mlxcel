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

//! The Qwen4-Exp exactness gate on the server's token-only dispatches
//! (#4426): the gate is seeded, so both verdicts run without a probe.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;

use super::*;
use crate::models::qwen4_exp::parity_tests::{fixture, tiny_model};
use crate::models::qwen4_exp_token_only_gate::full_model_drafter_to_load;
use crate::models::speculative_exactness::{ProbeFamily, ProbeKey, seed_decision_for_test};
use crate::server::SpeculativeDispatch;
use crate::server::batch::speculative_burst_tests::text_only_qwen4;
use crate::server::config::{DecodeStorageBackend, PreemptionPolicy};
use crate::server::state::BatchMetrics;
use crate::tokenizer::MlxcelTokenizer;

/// A tiny Qwen4 whose memoized verdict is `narrow` at `max_draft` rows and
/// `widest` at `max_draft + 1`. Each test uses its own widths: the verdict
/// cache is process-wide.
fn seeded_qwen4(max_draft: usize, narrow: bool, widest: bool) -> crate::LoadedModel {
    let model = tiny_model(&fixture("model"));
    for (width, verdict) in [(max_draft, narrow), (max_draft + 1, widest)] {
        let key = ProbeKey {
            family: ProbeFamily::Qwen4Exp,
            block_size: width as u32,
            hidden_size: model.config().raw.hidden_size as u32,
            num_hidden_layers: model.config().raw.num_hidden_layers as u32,
        };
        seed_decision_for_test(key, verdict);
    }
    text_only_qwen4(model)
}

fn full_model_dispatch(block_size: u32) -> SpeculativeDispatch {
    SpeculativeDispatch::FullModel {
        draft_model_path: PathBuf::from("unused-draft-model"),
        block_size,
        block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
        user_requested_explicit_kind: true,
        max_batch: 2,
    }
}

fn scheduler(model: crate::LoadedModel, dispatch: SpeculativeDispatch) -> BatchScheduler {
    let (_tx, rx) = mpsc::channel();
    BatchScheduler::with_config(
        model,
        MlxcelTokenizer::stub(),
        Vec::new(),
        rx,
        4,
        8,
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
        0,
        false,
        PreemptionPolicy::default(),
        1,
        DecodeStorageBackend::Dense,
    )
    .with_speculative_dispatch(dispatch)
}

/// Stands in for the loaded drafter; only its presence is read.
fn any_drafter() -> crate::LoadedModel {
    text_only_qwen4(tiny_model(&fixture("model")))
}

#[test]
fn a_declining_gate_turns_full_model_drafting_off_and_loads_no_drafter() {
    let _runtime = crate::initialize_runtime();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Three proposals verify in a four-row block: only that width declines.
    let target = seeded_qwen4(43, true, false);
    let dispatch = full_model_dispatch(43);
    assert_eq!(full_model_drafter_to_load(&dispatch, &target), None);

    let sched = scheduler(target, dispatch).with_full_model_drafter(Some(any_drafter()));
    assert!(matches!(
        sched.speculative_dispatch,
        SpeculativeDispatch::Disabled
    ));
    assert!(sched.full_model_drafter.is_none());
}

#[test]
fn an_allowing_gate_keeps_full_model_drafting_and_its_drafter() {
    let _runtime = crate::initialize_runtime();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let target = seeded_qwen4(45, false, true);
    let dispatch = full_model_dispatch(45);
    assert_eq!(
        full_model_drafter_to_load(&dispatch, &target),
        Some(Path::new("unused-draft-model"))
    );

    let sched = scheduler(target, dispatch).with_full_model_drafter(Some(any_drafter()));
    assert!(sched.speculative_dispatch.full_model_draft_path().is_some());
    assert!(sched.full_model_drafter.is_some());
}

#[test]
fn prompt_lookup_is_gated_at_the_same_width() {
    let _runtime = crate::initialize_runtime();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dispatch = |max_draft| SpeculativeDispatch::PromptLookup {
        config: mlxcel_core::speculative::prompt_lookup::PromptLookupConfig {
            max_draft,
            ..Default::default()
        },
        max_batch: 2,
    };
    let declined = scheduler(seeded_qwen4(47, true, false), dispatch(47));
    assert!(matches!(
        declined.speculative_dispatch,
        SpeculativeDispatch::Disabled
    ));
    let allowed = scheduler(seeded_qwen4(49, false, true), dispatch(49));
    assert!(
        allowed
            .speculative_dispatch
            .prompt_lookup_config()
            .is_some()
    );
}
