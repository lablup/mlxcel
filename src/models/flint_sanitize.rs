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

//! Normalize the published mlx-vlm and vendor Flint layouts before loading.

use super::flint_config::ModelArgs;
use super::switch_layers::drain_numbered_expert_planes_tracked;
use mlxcel_core::{array_dtype, array_shape, dtype, view, weights::WeightMap};

#[cfg(test)]
pub(super) fn sanitize(weights: &mut WeightMap, args: &ModelArgs) -> Result<(), String> {
    crate::models::switch_layers::with_stack_cache(weights, |weights, materialized| {
        prepare_checkpoint(weights, args, materialized)
    })
}

pub(super) fn prepare_checkpoint(
    weights: &mut WeightMap,
    args: &ModelArgs,
    materialized: &mut bool,
) -> Result<(), String> {
    // One pass over the directory. Avoid scanning all 36k numbered
    // expert keys once per decoder layer on the BF16 export.
    let keys: Vec<_> = weights.keys().cloned().collect();
    for key in keys {
        if let Some(name) = key.strip_prefix("language_model.") {
            if weights.contains_key(name) {
                return Err(format!("duplicate Flint weight {name}"));
            }
            let value = weights.remove(&key).unwrap();
            weights.insert(name.to_owned(), value);
        }
    }
    let packed: Vec<_> = weights
        .iter()
        .filter_map(|(key, v)| {
            let name = key.strip_suffix(".weight")?;
            (array_dtype(v) == dtype::UINT8 && weights.contains_key(&format!("{name}.scales")))
                .then(|| key.clone())
        })
        .collect();
    for key in packed {
        let w = &weights[&key];
        if !array_shape(w).last().is_some_and(|n| *n > 0 && n % 4 == 0) {
            return Err(format!("invalid uint8 packed width for {key}"));
        }
        weights.insert(key.clone(), view(w, dtype::UINT32));
    }
    for i in 0..args.num_hidden_layers {
        if args.mlp_only_layers.contains(&i) {
            continue;
        }
        let prefix = format!("model.layers.{i}.mlp");
        // mlx-vlm's sanitize maps both `gate.` aliases to `mlp.expert_bias`,
        // the name `flint-oQ4e` ships. Two spellings in one layer are
        // ambiguous, so they are rejected like a doubled prefix.
        let target = format!("{prefix}.expert_bias");
        for alias in ["gate.e_score_correction_bias", "gate.expert_bias"] {
            if let Some(b) = weights.remove(&format!("{prefix}.{alias}")) {
                if weights.contains_key(&target) {
                    return Err(format!(
                        "duplicate Flint weight {target} ({prefix}.{alias})"
                    ));
                }
                weights.insert(target.clone(), b);
            }
        }
        let root = format!("{prefix}.experts");
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let stacked = format!("{prefix}.switch_mlp.{proj}");
            if weights.contains_key(&format!("{stacked}.weight")) {
                continue;
            }
            for expert in 0..args.num_experts {
                let name = format!("{root}.{expert}.{proj}");
                if !weights.contains_key(&format!("{name}.weight")) {
                    return Err(format!("missing {name}.weight"));
                }
                for leaf in ["scales", "biases"] {
                    if weights.contains_key(&format!("{name}.{leaf}"))
                        != weights.contains_key(&format!("{root}.0.{proj}.{leaf}"))
                    {
                        return Err(format!("inconsistent {name}.{leaf}"));
                    }
                }
            }
            drain_numbered_expert_planes_tracked(weights, &root, proj, &stacked, materialized)?;
        }
    }
    if args.tie_word_embeddings {
        for leaf in ["weight", "scales", "biases"] {
            weights.remove(&format!("lm_head.{leaf}"));
        }
    }
    Ok(())
}
