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
//! runs, the walker every visit-indexed forward goes through, and the
//! installers that turn the identity plan into a looped one.
//!
//! Every Qwen 3.5 checkpoint runs the identity plan, one visit per physical
//! layer, so the visit-indexed paths are the physical-layer paths they
//! replaced. SenseNova-Loop-9B runs 56 visits over 32 layers, ACE-Music 32
//! over 24; each visit owns its own cache slot while the weights stay
//! registered once per layer.
//!
//! The visit structure derives from `execution_layers` in mlx-vlm's
//! `mlx_vlm/models/sensenova_loop/language.py` (Blaizzy/mlx-vlm#2752, MIT
//! License) and `SenseNovaLoopTextModel` in `modeling_sensenova_loop.py`
//! (sensenova/SenseNova-Loop-9B, Apache License 2.0). See `NOTICE`.

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::{Qwen35DecoderLayer, Qwen35Model};
use crate::models::layer_visits::LayerVisitPlan;
use crate::models::loop_boundary::LoopBoundary;
use crate::models::qwen3_5_mhc::MhcPair;
use crate::models::sensenova_loop::{SENSENOVA_SPECULATIVE_REFUSAL, SenseNovaLoopPlan};

/// A looped execution plan to install on a loaded [`Qwen35Model`].
///
/// Used by: SenseNova-Loop, ACE-Music
pub(crate) struct LoopInstall<'a> {
    /// The family name install errors start with.
    pub family: &'static str,
    /// Which physical layer every visit runs.
    pub visits: &'a LayerVisitPlan,
    /// The state injection in front of the core entries, when there is one.
    pub boundary: Option<LoopBoundary>,
    /// Why the speculative paths do not run on this model.
    pub speculative_refusal: &'static str,
}

impl Qwen35Model {
    /// Run the first `visits` visits over `h`: the installed boundary in
    /// front of each core entry, then `run(visit, layer, hidden)`.
    ///
    /// `starts` returns the absolute position of the first token, one value or
    /// one per row. It is called before the first visit, because an attention
    /// visit in front of the core advances the cache it reads, and only when a
    /// boundary is installed; without one the walk adds no operation.
    ///
    /// Used by: prefill, chunked prefill, decode, batched decode and the
    /// hidden-state entry points.
    pub(super) fn run_visits(
        &self,
        mut h: UniquePtr<MlxArray>,
        visits: usize,
        starts: impl FnOnce() -> Vec<i32>,
        mut run: impl FnMut(usize, &Qwen35DecoderLayer, &MlxArray) -> UniquePtr<MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut boundary = self
            .boundary
            .as_ref()
            .map(|boundary| boundary.begin(starts(), mlxcel_core::array_shape(&h)[1]));
        for (visit, layer) in self.visit_layers().enumerate().take(visits) {
            if let Some(injected) = boundary.as_mut().and_then(|pass| pass.apply(visit, &h)) {
                h = injected;
            }
            h = run(visit, layer, &h);
        }
        h
    }

    /// The hidden state after every visit of one uncached forward, for parity
    /// tests against a reference that records the same.
    #[cfg(test)]
    pub(crate) fn visit_states(&self, input_ids: &MlxArray) -> Vec<UniquePtr<MlxArray>> {
        let mut caches = self.make_internal_caches();
        let mut states = Vec::new();
        // One row and no mask: the attention layers apply MLX's causal mode.
        self.run_visits(
            self.embed_tokens.forward(input_ids),
            caches.len(),
            || vec![0],
            |visit, layer, h| {
                let out = layer.forward(h, None, &mut caches[visit], None);
                states.push(mlxcel_core::copy(&out));
                out
            },
        );
        states
    }

    /// The hard limit on token positions, when the installed loop has one.
    ///
    /// Used by: `LoadedModel::position_limit` and the over-limit refusals.
    pub(crate) fn position_limit(&self) -> Option<usize> {
        self.boundary.as_ref().map(LoopBoundary::positions)
    }

    /// `Err` when `length` tokens from `start` leave the position limit.
    pub(super) fn check_positions(&self, start: i32, length: i32) -> Result<(), String> {
        match &self.boundary {
            Some(boundary) => boundary.check_span(start, length),
            None => Ok(()),
        }
    }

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
    /// [`Self::install_visits`], the only writer of the plan and the boundary,
    /// so the per-call speculative guards cost a field read.
    pub(crate) fn is_looped(&self) -> bool {
        self.looped
    }

    fn compute_looped(&self) -> bool {
        self.execution_plan.iter().copied().ne(0..self.layers.len())
            || self.layers.iter().any(|layer| layer.mhc.is_some())
            || self.boundary.is_some()
    }

    /// `Ok` when the speculative paths (MTP, DFlash, the verify and capture
    /// forwards and their rollback) may run on this model; the named refusal
    /// the installed loop brought, whose plan those paths do not run.
    ///
    /// Used by: [`Self::refuse_looped_execution`] and the tiny-model tests;
    /// the CLI and server refuse earlier, from the model family.
    pub(crate) fn speculative_support(&self) -> Result<(), &'static str> {
        if self.is_looped() {
            Err(self.speculative_refusal)
        } else {
            Ok(())
        }
    }

    /// Stop a physical-layer-only entry point before it runs a looped model.
    ///
    /// The speculative verify, capture and rollback paths return no `Result`,
    /// and the CLI and server refuse a looped family before reaching them, so a
    /// call that gets here is a caller bug; running it would silently produce
    /// a decoder without the loop.
    pub(super) fn refuse_looped_execution(&self, entry: &str) {
        if let Err(reason) = self.speculative_support() {
            panic!("{entry}: {reason}");
        }
    }

    /// Install a looped plan: switch every cache table to one slot per visit
    /// and put the boundary in front of the core entries.
    ///
    /// Each visit's layer kind must match the plan's, which the caller read
    /// from the same config as the model's layers.
    ///
    /// Used by: [`Self::install_loop`] (SenseNova-Loop) and
    /// `ace_music_loop` (ACE-Music)
    pub(crate) fn install_visits(&mut self, install: LoopInstall<'_>) -> Result<(), String> {
        self.check_visits(install.family, install.visits)?;
        self.execution_plan = install.visits.plan.clone();
        self.boundary = install.boundary;
        self.speculative_refusal = install.speculative_refusal;
        self.looped = self.compute_looped();
        let fa_visit = self.visit_layers().position(|layer| !layer.is_linear);
        self.fa_visit = fa_visit;
        *self.fallback.borrow_mut() = self.make_layer_states();
        Ok(())
    }

    fn check_visits(&self, family: &str, visits: &LayerVisitPlan) -> Result<(), String> {
        for (visit, (&layer, &linear)) in
            visits.plan.iter().zip(&visits.visit_is_linear).enumerate()
        {
            let Some(loaded) = self.layers.get(layer) else {
                return Err(format!(
                    "{family}: execution plan names layer {layer}, the model has {}",
                    self.layers.len()
                ));
            };
            if loaded.is_linear != linear {
                return Err(format!(
                    "{family}: visit {visit} runs layer {layer} as {} attention, the loaded \
                     layer is the other kind",
                    if linear { "linear" } else { "full" }
                ));
            }
        }
        Ok(())
    }

    /// Install a SenseNova-Loop plan: attach the mHC routers to the routed
    /// layers, then [`Self::install_visits`]. The router tensors must be
    /// float32 with the reference shapes.
    ///
    /// Used by: `loading::vlm_sensenova::load_sensenova_loop_vlm` and the
    /// tiny-model tests.
    pub(crate) fn install_loop(
        &mut self,
        plan: &SenseNovaLoopPlan,
        weights: &WeightMap,
    ) -> Result<(), String> {
        const FAMILY: &str = "SenseNova Loop";
        self.check_visits(FAMILY, &plan.visits)?;
        self.speculative_refusal = SENSENOVA_SPECULATIVE_REFUSAL;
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
            speculative_refusal: SENSENOVA_SPECULATIVE_REFUSAL,
        })
    }
}
