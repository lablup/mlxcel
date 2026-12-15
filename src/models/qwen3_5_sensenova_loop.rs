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

//! Installs a SenseNova-Loop plan on a loaded [`Qwen35Model`]: the family's mHC
//! routers here, the visit plan through the shared `install_visits`.

use mlxcel_core::weights::WeightMap;

use super::Qwen35Model;
use super::qwen3_5_visits::LoopInstall;
use crate::models::qwen3_5_mhc::MhcPair;
use crate::models::sensenova_loop::{SENSENOVA_SPECULATIVE_REFUSAL, SenseNovaLoopPlan};

impl Qwen35Model {
    /// Install a SenseNova-Loop plan: attach the mHC routers to the routed
    /// layers, then [`Self::install_visits`]. The router tensors must be
    /// float32 with the reference shapes.
    ///
    /// Used by: `loading::vlm_qwen::load_qwen3_5_vlm_with_variant` and the
    /// tiny-model tests.
    pub(crate) fn install_loop(
        &mut self,
        plan: &SenseNovaLoopPlan,
        weights: &WeightMap,
    ) -> Result<(), String> {
        const FAMILY: &str = "SenseNova Loop";
        self.check_visits(FAMILY, &plan.visits)?;
        self.speculative_refusal = Some(SENSENOVA_SPECULATIVE_REFUSAL);
        if let Some(settings) = &plan.mhc {
            let hidden = self.config.hidden_size;
            for layer in settings.start..settings.end {
                match MhcPair::from_weights(weights, layer, settings, hidden) {
                    Ok(pair) => self.layers[layer].mhc = Some(pair),
                    Err(error) => {
                        // Routers attached before the failure still count.
                        self.looped = self.compute_looped();
                        return Err(error);
                    }
                }
            }
        }
        self.install_visits(LoopInstall {
            family: FAMILY,
            visits: &plan.visits,
            boundary: None,
            speculative_refusal: Some(SENSENOVA_SPECULATIVE_REFUSAL),
            preserve_delta_precision: false,
        })
    }
}
