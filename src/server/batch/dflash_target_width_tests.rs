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

//! The verify widths a target's B = 1 gate measures and hands the round loop
//! (`DFlashTargetModel::b1_probed_widths`), for the families whose list
//! depends on the backend (issue #4419). Checkpoint-free.

use super::*;

/// On CUDA an Inkling 2 burst hands the round loop the requested width and
/// the narrower widths the gate probes below it; elsewhere no list, so
/// Metal's every-width policy and a host without the row kernel are
/// unchanged.
#[test]
fn inkling2_probed_widths_are_listed_on_cuda_only() {
    type Target = crate::vision::Inkling2VlModel;
    let widths = |block| <Target as DFlashTargetModel>::b1_probed_widths(block, false);
    if mlxcel_core::row_invariant::on_cuda() {
        assert_eq!(widths(8), Some(vec![2, 4, 8]));
        assert_eq!(widths(4), Some(vec![2, 4]));
        assert_eq!(widths(2), Some(vec![2]));
    } else {
        assert_eq!(widths(8), None);
    }
}

/// The Glimmer targets list the DFlash2 widths the gate measures, and the
/// assistant's list is unchanged.
#[test]
fn glimmer_probed_widths_follow_the_drafter() {
    type Target = MuseGlimmerTextWrapper;
    let widths = |block, dflash2| <Target as DFlashTargetModel>::b1_probed_widths(block, dflash2);
    assert_eq!(
        widths(8, true),
        Some(crate::models::muse_glimmer::dflash2_verify_widths(8))
    );
    assert_eq!(widths(16, false), Some(vec![4, 16]));
}
