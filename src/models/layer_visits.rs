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

//! The visit plan of a looped decoder: which physical layer every visit runs,
//! and the config view that lets sizing code count visits.
//!
//! A looped decoder keeps one set of weights per physical layer and runs a
//! core range more than once. Every visit owns its own cache slot, so anything
//! that sizes or walks per-layer state counts visits, not physical layers.
//!
//! Used by: SenseNova-Loop (`sensenova_loop`), ACE-Music (`ace_music_loop`)

use std::ops::Range;

use serde_json::Value;

/// Which physical layer each visit runs, in execution order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerVisitPlan {
    /// Physical layer index of every visit, in execution order.
    pub plan: Vec<usize>,
    /// `true` for a visit whose physical layer is linear attention.
    pub visit_is_linear: Vec<bool>,
}

impl LayerVisitPlan {
    /// `0..core.start`, then `core` repeated `count` times, then
    /// `core.end..layer_is_linear.len()`.
    ///
    /// The caller validates `core.start <= core.end <= layer_is_linear.len()`
    /// and bounds `count`, with errors in its own config's terms.
    pub fn looped(layer_is_linear: &[bool], core: Range<usize>, count: usize) -> Self {
        let mut plan: Vec<usize> = (0..core.start).collect();
        for _ in 0..count {
            plan.extend(core.clone());
        }
        plan.extend(core.end..layer_is_linear.len());
        let visit_is_linear = plan.iter().map(|&layer| layer_is_linear[layer]).collect();
        Self {
            plan,
            visit_is_linear,
        }
    }

    /// Full-attention visits, which each hold a KV cache.
    pub fn full_attention_visits(&self) -> usize {
        self.visit_is_linear
            .iter()
            .filter(|linear| !**linear)
            .count()
    }

    /// `text_config` as a KV estimate should see it: one layer per visit,
    /// typed by the visited layer. `None` when it is not an object.
    pub fn kv_config_view(&self, text_config: &Value) -> Option<Value> {
        let mut text = text_config.clone();
        let object = text.as_object_mut()?;
        object.insert(
            "num_hidden_layers".to_string(),
            Value::from(self.plan.len()),
        );
        object.remove("layer_types");
        // The hybrid classifier counts `*` as an attention layer, and reads
        // this before `full_attention_interval`.
        let pattern: String = self
            .visit_is_linear
            .iter()
            .map(|linear| if *linear { 'M' } else { '*' })
            .collect();
        object.insert("hybrid_override_pattern".to_string(), Value::from(pattern));
        Some(text)
    }
}

#[cfg(test)]
#[path = "layer_visits_tests.rs"]
mod tests;
