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

//! Looped layer ranges (issue #4280).
//!
//! A looped decoder runs a range of its layers more than once over the same
//! tokens and positions. [`LayerLoop`] is the range, its pass count and whether
//! the final norm runs between two passes. A [`LayerVisit`] is one execution of
//! one layer.
//!
//! What a layer is (its weights, mixer, mask, RoPE table and shapes) is looked
//! up by [`LayerVisit::layer`], so a looped graph declares each weight once.
//! What a layer remembers (its KV cache slab and its row of the recurrent state
//! tensors) belongs to the visit, so no pass reads or overwrites another's.
//!
//! [`Config::layer_visits`] is the only expansion. The layer loop of every
//! graph kind, the cache and state shapes, the runtime's buffers and the Metal
//! limits all read it. A config without a loop has one visit per layer, in
//! order, and emits the graphs it emitted before loops existed.

use super::config::{Config, MAX_CONFIG_LAYERS};

/// A range of layers that runs more than once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerLoop {
    /// The first layer of the range.
    pub start: usize,
    /// One past its last layer.
    pub end: usize,
    /// How many times the range runs in a row. One pass is the plain stack.
    pub passes: usize,
    /// Whether the final norm also runs on the hidden state between two
    /// passes. It always runs once after the last layer of the stack.
    pub norm_between_passes: bool,
}

/// One execution of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerVisit {
    /// The physical layer, which every weight and per-layer lookup takes.
    pub layer: usize,
    /// The KV cache slab the visit reads, and writes unless the layer shares
    /// another layer's K/V. `None` for a layer without attention.
    pub kv_slab: Option<usize>,
    /// The row of every recurrent state tensor the visit advances. `None` for
    /// a layer without recurrent state.
    pub state_row: Option<usize>,
    /// The final norm runs on the hidden state after this visit, because it
    /// ends a pass and another one follows.
    pub norm_after: bool,
}

impl LayerLoop {
    /// Check the execution count before expanding a range from an untrusted config.
    fn checked_count(self, layers: usize) -> Result<usize, String> {
        let (start, end, passes) = (self.start, self.end, self.passes);
        if start >= end || end > layers {
            return Err(format!(
                "layer loop {start}..{end} is not a non-empty range of the {layers} layers"
            ));
        }
        if passes == 0 {
            return Err(format!(
                "layer loop {start}..{end} runs 0 times; the pass count must be positive"
            ));
        }
        // Untrusted config: the visits size the graphs, the KV cache and the
        // state tensors, so they get the bound of the layer count.
        (end - start)
            .checked_mul(passes - 1)
            .and_then(|repeated| repeated.checked_add(layers))
            .filter(|&visits| visits <= MAX_CONFIG_LAYERS)
            .ok_or_else(|| {
                format!(
                    "layer loop {start}..{end} with {passes} passes over {layers} layers runs more \
                     than the supported {MAX_CONFIG_LAYERS} layers"
                )
            })
    }
}

impl Config {
    /// How many layers one forward runs, counting every pass of the loop.
    #[must_use]
    pub fn visit_count(&self) -> usize {
        self.layer_loop.map_or(self.n_layers, |l| {
            l.checked_count(self.n_layers)
                .expect("validated layer loop")
        })
    }

    /// Every layer execution of one forward, in order: the layers before the
    /// loop, the looped range once per pass, then the layers after it. KV slabs
    /// and state rows are numbered in the same order. Stream the steps so
    /// shape queries do not allocate a schedule for every tensor.
    ///
    /// The loop must have passed [`Config::validate_layer_loop`].
    pub fn layer_visits(&self) -> impl Iterator<Item = LayerVisit> + '_ {
        let (start, end, passes, norm) = self.layer_loop.map_or((0, 0, 0, false), |l| {
            l.checked_count(self.n_layers)
                .expect("validated layer loop");
            (l.start, l.end, l.passes, l.norm_between_passes)
        });
        let core = (0..passes).flat_map(move |pass| {
            let between = norm && pass + 1 < passes;
            (start..end).map(move |layer| (layer, between && layer + 1 == end))
        });
        let (mut slabs, mut rows) = (0.., 0..);
        // Only a stored attention table can name a donor.
        let mut slab_of = self
            .layer_attn_table
            .as_ref()
            .map(|_| vec![None; self.n_layers]);
        (0..start)
            .map(|layer| (layer, false))
            .chain(core)
            .chain((end..self.n_layers).map(|layer| (layer, false)))
            .map(move |(layer, norm_after)| {
                let mixer = self.layer_mixer(layer);
                let kv_slab = match self.kv_source(layer) {
                    _ if !mixer.has_attention() => None,
                    Some(donor) => slab_of
                        .as_ref()
                        .and_then(|table| table.get(donor))
                        .copied()
                        .flatten(),
                    None => slabs.next(),
                };
                if let Some(slab_of) = &mut slab_of {
                    slab_of[layer] = kv_slab;
                }
                LayerVisit {
                    layer,
                    kv_slab,
                    state_row: if mixer.is_recurrent() {
                        rows.next()
                    } else {
                        None
                    },
                    norm_after,
                }
            })
    }

    /// Refuse invalid ranges and cross-layer dependencies whose meaning
    /// across passes has not been defined.
    pub(crate) fn validate_layer_loop(&self) -> Result<(), String> {
        let Some(looped) = self.layer_loop else {
            return Ok(());
        };
        looped.checked_count(self.n_layers)?;
        let (start, end, passes) = (looped.start, looped.end, looped.passes);
        if passes == 1 {
            return Ok(());
        }
        let shares_kv = (0..self.n_layers).any(|layer| self.kv_source(layer).is_some());
        for (present, what) in [
            (shares_kv, "K/V shared between layers"),
            (
                self.per_layer_input.is_some(),
                "per-layer input embeddings (Gemma 4 E2B / E4B)",
            ),
            (self.deepstack.is_some(), "DeepStack visual residuals"),
            // Layer 0 seeds the value residual that every later layer reads.
            (self.rwkv7.is_some(), "the RWKV7 value residual"),
        ] {
            if present {
                return Err(format!(
                    "layer loop {start}..{end} runs {passes} times, and the OpenXLA emitter \
                     does not support a loop together with {what}"
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "layer_loop_tests.rs"]
mod tests;
