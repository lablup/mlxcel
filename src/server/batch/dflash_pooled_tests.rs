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

//! Which targets run the pooled DFlash burst, and its switches (issue
//! #4421). The burst itself is exercised behind a scheduler in
//! `scheduler_dflash_handback_tests`.

use super::{classic_handoff_enabled_from, pooled_dflash_target, pooled_dflash_target_on};
use crate::models::qwen4_exp::parity_tests::{fixture, tiny_model};
use crate::server::batch::speculative_burst::{
    dflash_adopted_prefix_reusable, dflash_burst_would_engage,
};
use crate::server::batch::speculative_burst_tests::{
    make_test_sequence, missing_drafter_dflash_dispatch, text_only_qwen4,
};

#[test]
fn the_classic_handoff_is_on_unless_switched_off() {
    for on in [
        None,
        Some(""),
        Some("1"),
        Some("true"),
        Some("on"),
        Some("yes"),
        Some("2"),
    ] {
        assert!(classic_handoff_enabled_from(on), "{on:?}");
    }
    for off in ["0", "false", "off", "no", " OFF ", "False"] {
        assert!(!classic_handoff_enabled_from(Some(off)), "{off:?}");
    }
}

/// Only Qwen4-35B-A3B runs over scheduler-owned state, and only off Metal.
#[test]
fn only_qwen4_off_metal_runs_the_pooled_burst() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let qwen4 = text_only_qwen4(tiny_model(&fixture("model")));
    assert!(pooled_dflash_target_on(&qwen4, false).is_some());
    assert!(pooled_dflash_target_on(&qwen4, true).is_none());
    assert_eq!(
        pooled_dflash_target(&qwen4).is_some(),
        !mlxcel_core::metal_is_available()
    );
    let qwen35 = crate::LoadedModel::Qwen35(crate::models::qwen3_5_tests::two_layer_model());
    assert!(pooled_dflash_target_on(&qwen35, false).is_none());
    assert!(pooled_dflash_target_on(&qwen35, true).is_none());
}

/// An adopted prefix is reusable where the burst runs over the state the
/// adoption restored, as long as it leaves a prompt token to forward. A
/// target with caches of its own declines every adopted prefix, as before.
#[test]
fn an_adopted_prefix_is_reusable_only_by_the_pooled_burst() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let qwen4 = text_only_qwen4(tiny_model(&fixture("model")));
    let pooled = !mlxcel_core::metal_is_available();
    assert_eq!(dflash_adopted_prefix_reusable(&qwen4, 4, 9), pooled);
    assert_eq!(dflash_adopted_prefix_reusable(&qwen4, 8, 9), pooled);
    // The whole prompt cached: classic decode owns that edge.
    assert!(!dflash_adopted_prefix_reusable(&qwen4, 9, 9));
    assert!(!dflash_adopted_prefix_reusable(&qwen4, 12, 9));
    let qwen35 = crate::LoadedModel::Qwen35(crate::models::qwen3_5_tests::two_layer_model());
    assert!(!dflash_adopted_prefix_reusable(&qwen35, 4, 9));
}

/// The scheduler's routing predicate agrees with the burst: a queued Qwen4
/// head with an adopted prefix engages off Metal, and one whose prefix
/// covers the whole prompt does not.
#[test]
fn the_routing_predicate_admits_an_adopted_prefix_for_qwen4() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // A width no other test seeds: the verdict cache is process-wide.
    let block_size = 4421u32;
    let text = tiny_model(&fixture("model"));
    crate::models::speculative_exactness::seed_decision_for_test(
        crate::models::speculative_exactness::ProbeKey {
            family: crate::models::speculative_exactness::ProbeFamily::Qwen4Exp,
            block_size,
            hidden_size: text.config().raw.hidden_size as u32,
            num_hidden_layers: text.config().raw.num_hidden_layers as u32,
        },
        true,
    );
    let model = text_only_qwen4(text);
    let dispatch = missing_drafter_dflash_dispatch(block_size);
    let slot = crate::server::batch::speculative_burst::WorkerDrafterSlot::from_dispatch(&dispatch);
    let (mut seq, _rx) = make_test_sequence();
    seq.prompt_tokens = (0..9).collect();
    let pooled = !mlxcel_core::metal_is_available();
    assert!(dflash_burst_would_engage(&model, &slot, block_size, &seq));
    seq.prefill_start_offset = 5;
    assert_eq!(
        dflash_burst_would_engage(&model, &slot, block_size, &seq),
        pooled
    );
    seq.prefill_start_offset = 9;
    assert!(!dflash_burst_would_engage(&model, &slot, block_size, &seq));
}
