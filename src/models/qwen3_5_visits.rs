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

//! The execution plan of [`Qwen35Model`]: which physical layer each visit
//! runs, and the SenseNova-Loop installer that turns the identity plan into a
//! looped one with mHC routers.
//!
//! Every Qwen 3.5 checkpoint runs the identity plan, one visit per physical
//! layer, so the visit-indexed paths are the physical-layer paths they
//! replaced. SenseNova-Loop-9B runs 56 visits over 32 layers; each visit owns
//! its own cache slot while the weights stay registered once per layer.
//!
//! The visit structure derives from `execution_layers` in mlx-vlm's
//! `mlx_vlm/models/sensenova_loop/language.py` (Blaizzy/mlx-vlm#2752, MIT
//! License) and `SenseNovaLoopTextModel` in `modeling_sensenova_loop.py`
//! (sensenova/SenseNova-Loop-9B, Apache License 2.0). See `NOTICE`.

use mlxcel_core::weights::WeightMap;

use super::{Qwen35DecoderLayer, Qwen35Model};
use crate::models::qwen3_5_mhc::MhcPair;
use crate::models::sensenova_loop::{SENSENOVA_SPECULATIVE_REFUSAL, SenseNovaLoopPlan};

impl Qwen35Model {
    /// The layer every visit runs, in execution order.
    ///
    /// Used by: every visit-indexed forward (prefill, chunked prefill, decode,
    /// batched decode, hidden-state entry points) and the per-visit cache
    /// builders and state checks.
    pub(crate) fn visit_layers(&self) -> impl Iterator<Item = &Qwen35DecoderLayer> + '_ {
        self.execution_plan.iter().map(|&layer| &self.layers[layer])
    }

    /// The layer visit `visit` runs, or `None` past the plan.
    pub(super) fn visit_layer(&self, visit: usize) -> Option<&Qwen35DecoderLayer> {
        self.execution_plan
            .get(visit)
            .map(|&layer| &self.layers[layer])
    }

    /// The KV offset of the first full-attention visit (`fa_idx` upstream),
    /// which sizes the prefill mask; 0 when there is none or the cache vector
    /// is shorter.
    pub(super) fn fa_offset<C>(&self, caches: &[C], offset: impl Fn(&C) -> i32) -> i32 {
        self.fa_visit
            .and_then(|visit| caches.get(visit))
            .map_or(0, offset)
    }

    /// Whether the model runs anything but the identity plan of plain
    /// layers: a loop, or an mHC-routed layer. Cached by
    /// [`Self::install_loop`], the only writer of the plan and the routers,
    /// so the per-call speculative guards cost a field read.
    pub(crate) fn is_looped(&self) -> bool {
        self.looped
    }

    fn compute_looped(&self) -> bool {
        self.execution_plan.iter().copied().ne(0..self.layers.len())
            || self.layers.iter().any(|layer| layer.mhc.is_some())
    }

    /// `Ok` when the speculative paths (MTP, DFlash, the verify and capture
    /// forwards and their rollback) may run on this model; the named refusal
    /// for SenseNova-Loop, whose loop and router those paths do not run.
    ///
    /// Used by: [`Self::refuse_looped_execution`] and the tiny-model tests;
    /// the CLI and server refuse earlier, from the model family.
    pub(crate) fn speculative_support(&self) -> Result<(), &'static str> {
        if self.is_looped() {
            Err(SENSENOVA_SPECULATIVE_REFUSAL)
        } else {
            Ok(())
        }
    }

    /// Stop a physical-layer-only entry point before it runs a looped model.
    ///
    /// The speculative verify, capture and rollback paths return no `Result`,
    /// and the CLI and server refuse SenseNova-Loop before reaching them, so a
    /// call that gets here is a caller bug; running it would silently produce
    /// a decoder without the loop and the router.
    pub(super) fn refuse_looped_execution(&self, entry: &str) {
        if let Err(reason) = self.speculative_support() {
            panic!("{entry}: {reason}");
        }
    }

    /// Install a SenseNova-Loop plan: attach the mHC routers to the routed
    /// layers and switch every cache table to one slot per visit.
    ///
    /// Each visit's layer kind must match the plan's (`layer_types` and the
    /// model's layers come from the same config); the router tensors must be
    /// float32 with the reference shapes.
    ///
    /// Used by: `loading::vlm_sensenova::load_sensenova_loop_vlm` and the
    /// tiny-model tests.
    pub(crate) fn install_loop(
        &mut self,
        plan: &SenseNovaLoopPlan,
        weights: &WeightMap,
    ) -> Result<(), String> {
        if let Some(&layer) = plan.plan.iter().find(|&&layer| layer >= self.layers.len()) {
            return Err(format!(
                "SenseNova Loop: execution plan names layer {layer}, the model has {}",
                self.layers.len()
            ));
        }
        for (visit, (&layer, &linear)) in plan.plan.iter().zip(&plan.visit_is_linear).enumerate() {
            if self.layers[layer].is_linear != linear {
                return Err(format!(
                    "SenseNova Loop: visit {visit} runs layer {layer} as {} attention, the loaded \
                     layer is the other kind",
                    if linear { "linear" } else { "full" }
                ));
            }
        }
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
        self.execution_plan = plan.plan.clone();
        self.looped = self.compute_looped();
        let fa_visit = self.visit_layers().position(|layer| !layer.is_linear);
        self.fa_visit = fa_visit;
        *self.fallback.borrow_mut() = self.make_layer_states();
        Ok(())
    }
}
