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

//! Ministral 3 checkpoint facts shared by the backends (#4282).
//!
//! The decoder itself is [`crate::dense_family::MINISTRAL3`] with the query
//! scale [`crate::llama4::query_scale`]. The same `ministral3` `model_type`
//! also labels the bidirectional Nemotron checkpoints, which a causal decoder
//! must not load.

use serde_json::Value;

/// The architecture name of the Nemotron 3.5 Decision checkpoints.
pub const NEMOTRON_DECISION_ARCHITECTURE: &str = "NemotronForDecision";

/// Whether `architectures[0]` or an `auto_map` value ends in
/// [`NEMOTRON_DECISION_ARCHITECTURE`]. The BF16 export carries both; the NVFP4
/// export has no `auto_map`, so the architecture alone must suffice.
///
/// Used by: the MLX decision loader (`src/decision/nemotron_decision.rs`) and
/// the OpenXLA Ministral 3 reader, which refuses these checkpoints
#[must_use]
pub fn is_nemotron_decision(config: &Value) -> bool {
    let ends = |value: &Value| {
        value
            .as_str()
            .is_some_and(|name| name.ends_with(NEMOTRON_DECISION_ARCHITECTURE))
    };
    let by_architecture = config
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|list| list.first())
        .is_some_and(ends);
    let by_auto_map = config
        .get("auto_map")
        .and_then(Value::as_object)
        .is_some_and(|map| map.values().any(ends));
    by_architecture || by_auto_map
}
