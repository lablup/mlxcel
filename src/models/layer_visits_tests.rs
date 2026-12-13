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

use serde_json::json;

use super::LayerVisitPlan;

/// Every fourth layer is full attention.
fn kinds(layers: usize) -> Vec<bool> {
    (0..layers)
        .map(|layer| !(layer + 1).is_multiple_of(4))
        .collect()
}

#[test]
fn a_loop_repeats_only_its_core() {
    let plan = LayerVisitPlan::looped(&kinds(12), 4..8, 2);
    assert_eq!(
        plan.plan,
        [0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11]
    );
    assert_eq!(plan.full_attention_visits(), 4);
    assert!(!plan.visit_is_linear[11], "second visit to layer 7");
}

#[test]
fn one_pass_is_the_identity_plan() {
    let plan = LayerVisitPlan::looped(&kinds(12), 4..8, 1);
    assert_eq!(plan.plan, (0..12).collect::<Vec<_>>());
    assert_eq!(plan.visit_is_linear, kinds(12));
}

#[test]
fn the_kv_view_declares_visits() {
    let plan = LayerVisitPlan::looped(&kinds(12), 4..8, 3);
    let text = json!({
        "num_hidden_layers": 12,
        "full_attention_interval": 4,
        "layer_types": ["linear_attention"],
        "hidden_size": 8,
    });
    let view = plan.kv_config_view(&text).expect("view");
    assert_eq!(view["num_hidden_layers"], 20);
    assert_eq!(view["hidden_size"], 8);
    assert!(view.get("full_attention_interval").is_none());
    assert!(view.get("layer_types").is_none());
    assert_eq!(view["hybrid_override_pattern"], "MMM*MMM*MMM*MMM*MMM*");
    assert!(plan.kv_config_view(&json!("text")).is_none());
}
