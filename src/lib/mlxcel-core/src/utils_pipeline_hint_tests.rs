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

//! Layer-boundary pipeline hints: which mode the environment selects and
//! where `prefill` mode starts the GPU.

use super::*;

#[test]
fn an_unset_granularity_starts_large_prefills_early_on_cuda_only() {
    assert_eq!(
        parse_pipeline_mode(None, true),
        PipelineMode::PrefillHeadStart
    );
    assert_eq!(parse_pipeline_mode(None, false), PipelineMode::Off);
    assert_eq!(parse_pipeline_mode(Some("off"), true), PipelineMode::Off);
    assert_eq!(
        parse_pipeline_mode(Some("prefill"), false),
        PipelineMode::PrefillHeadStart
    );
    assert_eq!(
        parse_pipeline_mode(Some("layer"), true),
        PipelineMode::PerLayer
    );
    assert_eq!(
        parse_pipeline_mode(Some("block:8"), true),
        PipelineMode::PerBlock(8)
    );
}

#[test]
fn prefill_mode_hints_large_multi_token_passes_at_power_of_two_layers() {
    let cohort = [31, 527, 5376];
    let hinted: Vec<usize> = (0..60)
        .filter(|&i| prefill_head_start_hints(&cohort, i))
        .collect();
    assert_eq!(hinted, vec![0, 1, 3, 7, 15, 31]);
    // Decode rows and small prefills keep one graph.
    assert!(!prefill_head_start_hints(&[64, 1, 5376], 0));
    assert!(!prefill_head_start_hints(&[1, 255, 5376], 0));
    assert!(prefill_head_start_hints(&[1, 256, 5376], 0));
}
