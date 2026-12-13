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

//! The MTP target adapters' prefill capture (issue #3922), on each family's
//! tiny model.
//!
//! Two properties per family:
//!
//! - the capture only reads: with and without it, a prefill split at the
//!   boundary samples the same first token, hands the drafter the same hidden
//!   and leaves the same state;
//! - it reads the right state: the copy taken at the boundary equals the
//!   state a separate prefill of the prompt up to the boundary leaves.

use std::cell::RefCell;

use mlxcel_core::cache::{LayerState, SequenceId};
use mlxcel_core::generate::{LanguageModel, ModelStateSnapshot, SamplingConfig};
use mlxcel_core::sampling::LogprobsConfig;
use mlxcel_core::sampling::TokenLogprobData;
use mlxcel_core::speculative::mtp::target::{MtpTarget, MtpVerifyOutput};
use mlxcel_core::{MlxArray, dtype};

use super::PrefillCapture;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::server::prompt_cache::state_snapshot::LayerStateCapture;

fn seq() -> SequenceId {
    SequenceId::from_raw(3922)
}

/// Every tensor of a snapshot as raw bytes, by name.
type SnapshotBytes = Vec<(String, Vec<u8>)>;

fn bytes(array: &MlxArray) -> Vec<u8> {
    mlxcel_core::eval(array);
    mlxcel_core::array_to_raw_bytes(array)
}

fn snapshot_bytes(snapshot: &ModelStateSnapshot) -> SnapshotBytes {
    let mut names: Vec<String> = snapshot.tensor_names().map(str::to_string).collect();
    names.sort();
    names
        .into_iter()
        .map(|name| {
            let array = snapshot.tensor(&name).expect("named tensor");
            (name, bytes(array))
        })
        .collect()
}

/// What one prefill left: the first token, the hidden the drafter receives,
/// the state at the prompt end, and the copy the capture took (if any).
#[derive(Debug, PartialEq)]
struct Prefilled {
    bonus: i32,
    hidden: Vec<u8>,
    state: SnapshotBytes,
    captured: Option<SnapshotBytes>,
}

/// The first-bonus prefill of one adapter.
type Seeded = (i32, MtpVerifyOutput, Option<TokenLogprobData>);

/// `prefill_and_seed` over `adapter`, greedy and without logprobs.
fn seed(adapter: &impl MtpTarget, prompt: &[i32]) -> Seeded {
    adapter.prefill_and_seed(
        prompt,
        &SamplingConfig::greedy(),
        &[],
        &LogprobsConfig::default(),
    )
}

/// Prefill `prompt` through the adapter `run` builds over a fresh state,
/// optionally with a capture at `boundary`.
fn prefill<M: LanguageModel>(
    model: &M,
    prompt: &[i32],
    boundary: Option<usize>,
    capture: bool,
    run: impl for<'a> Fn(
        &'a mut [LayerState],
        Option<usize>,
        Option<PrefillCapture<'a>>,
        &[i32],
    ) -> Seeded,
) -> Prefilled {
    let mut state = model.make_layer_state().expect("scheduler-owned state");
    let policy = LayerStateCapture::new(model, seq()).expect("snapshot encoding");
    // The copy is held unread until the prefill has run its suffix and
    // sampled, as the scheduler holds it until slice 0 returns.
    let taken: RefCell<Option<ModelStateSnapshot>> = RefCell::new(None);
    let sink = |end: usize, layers: &[LayerState]| {
        *taken.borrow_mut() = Some(policy.snapshot(layers, end).expect("a snapshot"));
    };
    let points: Vec<usize> = boundary.into_iter().collect();
    let (bonus, seeded, _) = run(
        &mut state,
        boundary,
        capture.then(|| PrefillCapture::new(&points, &sink)),
        prompt,
    );
    let MtpVerifyOutput {
        verify_hidden_full, ..
    } = seeded;
    let hidden = mlxcel_core::astype(
        &verify_hidden_full.expect("a cold prefill hands over the whole hidden"),
        dtype::FLOAT32,
    );
    let state = policy
        .snapshot(&state, prompt.len())
        .expect("a snapshot of the prompt end");
    Prefilled {
        bonus,
        hidden: bytes(&hidden),
        state: snapshot_bytes(&state),
        captured: taken.borrow_mut().take().as_ref().map(snapshot_bytes),
    }
}

/// Both properties for one family.
fn assert_capture_reads_the_boundary_state<M: LanguageModel>(
    model: &M,
    prompt: &[i32],
    boundary: usize,
    run: impl for<'a> Fn(
        &'a mut [LayerState],
        Option<usize>,
        Option<PrefillCapture<'a>>,
        &[i32],
    ) -> Seeded,
) {
    let without = prefill(model, prompt, Some(boundary), false, &run);
    let with = prefill(model, prompt, Some(boundary), true, &run);
    let captured = with
        .captured
        .clone()
        .expect("the capture fired at the boundary");
    assert_eq!(without.captured, None);
    assert_eq!(
        Prefilled {
            captured: None,
            ..with
        },
        without,
        "the capture changes nothing the prefill produces"
    );

    let reference = prefill(model, &prompt[..boundary], None, false, &run);
    assert_eq!(
        captured, reference.state,
        "the copy is the state after exactly the history segment"
    );
}

#[test]
fn mellum_prefill_capture_reads_the_boundary_state() {
    use crate::models::mellum_mtp_target::MellumMtpTargetAdapter;
    let _guard = mlx_test_guard();
    // The 4-token window wraps inside the 6-token history.
    let model = crate::models::mellum_tests::tiny_random_wrapper();
    assert_capture_reads_the_boundary_state(
        &model,
        &[1, 2, 3, 4, 5, 6, 7, 1, 2],
        6,
        |state, boundary, capture, prompt| {
            let adapter = MellumMtpTargetAdapter::for_sequence(&model, Some(state))
                .with_prefill_boundary(boundary)
                .with_prefill_capture(capture);
            seed(&adapter, prompt)
        },
    );
}

#[test]
fn nemotron_h_prefill_capture_reads_the_boundary_state() {
    use crate::models::nemotron_h_mtp_target::NemotronHMtpTargetAdapter;
    let _guard = mlx_test_guard();
    let model = crate::models::nemotron_h::tests::hybrid_mtp_model();
    assert_capture_reads_the_boundary_state(
        &model,
        &[1, 2, 3, 4, 5, 6, 7, 8, 9],
        5,
        |state, boundary, capture, prompt| {
            let adapter = NemotronHMtpTargetAdapter::for_sequence(&model, seq(), Some(state))
                .with_prefill_boundary(boundary)
                .with_prefill_capture(capture);
            seed(&adapter, prompt)
        },
    );
}

#[test]
fn qwen35_prefill_capture_reads_the_boundary_state() {
    use crate::models::qwen3_5_mtp_target::Qwen35MtpTargetAdapter;
    let _guard = mlx_test_guard();
    let model = crate::models::qwen3_5_tests::two_layer_model();
    assert_capture_reads_the_boundary_state(
        &model,
        &[1, 2, 3, 4, 5, 6, 7, 1],
        5,
        |state, boundary, capture, prompt| {
            let adapter = Qwen35MtpTargetAdapter::for_sequence(&model, seq(), Some(state))
                .with_prefill_boundary(boundary)
                .with_prefill_capture(capture);
            seed(&adapter, prompt)
        },
    );
}
