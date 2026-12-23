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

//! Exercise the server runners from prefill through verification (#3469).

use super::*;
use crate::models::dense_speculative::DenseVerifyOutput;
use crate::server::SpeculativeDispatch;
use mlxcel_core::drafter::DrafterError;
use mlxcel_core::layers::KVCache;
use mlxcel_core::prefill_plan::PrefillSplits;

struct ConstantTarget;

impl LanguageModel for ConstantTarget {
    fn forward(
        &self,
        _: &MlxArray,
        _: &mut [KVCache],
        _: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        unreachable!("the burst calls verify_forward")
    }
    fn make_caches(&self) -> Vec<KVCache> {
        vec![]
    }
    fn num_layers(&self) -> usize {
        1
    }
    fn eos_token_ids(&self) -> Vec<i32> {
        vec![]
    }
}

impl SpeculativeTarget for ConstantTarget {
    type Cache = ();
    type VerifyOut = DenseVerifyOutput;

    fn capture_layer_ids(&self) -> &[usize] {
        &[0]
    }
    fn verify_forward(&self, input: &MlxArray, _: &mut [()]) -> DenseVerifyOutput {
        let shape = mlxcel_core::array_shape(input);
        let (b, k) = (shape[0], shape[1]);
        let logits = [1., 0.75, 0.5, 0.25].repeat((b * k) as usize);
        DenseVerifyOutput {
            logits: mlxcel_core::from_slice_f32(&logits, &[b, k, 4]),
            hidden_states: vec![mlxcel_core::zeros(&[b, k, 1], mlxcel_core::dtype::FLOAT32)],
        }
    }
    fn rollback_partial(&self, _: &mut [()], _: &DenseVerifyOutput, _: i32, _: i32) {}
    fn rollback_partial_batched(&self, _: &mut [()], _: &DenseVerifyOutput, _: &[i32], _: i32) {}
    fn concat_hidden_for_drafter(&self, out: &DenseVerifyOutput) -> UniquePtr<MlxArray> {
        mlxcel_core::copy(&out.hidden_states[0])
    }
    fn verify_logits<'a>(&self, out: &'a DenseVerifyOutput) -> &'a MlxArray {
        &out.logits
    }
}

impl DFlashTargetModel for ConstantTarget {
    fn make_dflash_caches(&self) -> Vec<()> {
        vec![]
    }
}

/// Always propose token 2, forcing both accepts and mismatches.
struct ConstantDrafter;

impl Drafter for ConstantDrafter {
    fn bind(&mut self, _: &dyn LanguageModel) -> Result<(), DrafterError> {
        Ok(())
    }
    fn supports_sampled_verify(&self) -> bool {
        true
    }
    fn prefer_requested_block_size(&self) -> bool {
        true
    }
    fn draft_block(
        &mut self,
        _: i32,
        _: Option<&MlxArray>,
        width: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        Ok(vec![2; width - 1])
    }
    fn draft_block_batched(
        &mut self,
        bonuses: &[i32],
        _: Option<&MlxArray>,
        width: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<Vec<i32>>, DrafterError> {
        Ok(vec![vec![2; width - 1]; bonuses.len()])
    }
    fn sanitize(&mut self, _: &mut mlxcel_core::weights::WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }
    fn kind(&self) -> DrafterKind {
        DrafterKind::Dflash
    }
}

fn burst_failure(outcome: BurstOutcome) -> ! {
    match outcome {
        BurstOutcome::DeclineToClassic => panic!("unexpected decline"),
        BurstOutcome::Error(reason) => panic!("burst failed: {reason}"),
    }
}

#[test]
fn batched_presence_penalty_matches_two_single_bursts() {
    let _runtime = crate::initialize_runtime();
    let prompts = vec![vec![0, 2], vec![1, 3]];
    let sampling = SamplingConfig {
        presence_penalty: 1.5,
        ..SamplingConfig::greedy()
    };
    assert!(super::super::speculative_burst::sampling_config_eq(
        &sampling, &sampling
    ));
    let mut slot = WorkerDrafterSlot::from_dispatch(&SpeculativeDispatch::Disabled);
    let (rows, _) = run_dflash_batched_on_target(
        &ConstantTarget,
        &prompts,
        &sampling,
        &[],
        Box::new(ConstantDrafter),
        3,
        5,
        Vec::new(),
        &mut slot,
    )
    .unwrap_or_else(|e| burst_failure(e));

    // With a presence penalty the unvisited tokens win first, in logit order;
    // once all four have appeared the highest raw logit (token 0) wins.
    let expected = [[1, 3, 0, 0, 0], [0, 2, 0, 0, 0]];
    for (r, prompt) in prompts.iter().enumerate() {
        let single = run_dflash_on_target(
            &ConstantTarget,
            prompt,
            &sampling,
            prompt,
            &[],
            Box::new(ConstantDrafter),
            3,
            5,
            &mut slot,
            &AtomicBool::new(false),
            &Default::default(),
            (prompt.len().into(), PrefillSplits::NONE),
            None,
        )
        .unwrap_or_else(|e| burst_failure(e));
        assert_eq!(single.tokens, expected[r]);
        assert_eq!(rows[r], single.tokens, "row {r}");
    }
}
