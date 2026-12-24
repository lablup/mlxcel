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

//! Which layer a KV-shared layer reads its keys and values from.
//!
//! Gemma 3n and the Gemma 4 E2B / E4B checkpoints project no K/V in their
//! last `num_kv_shared_layers` layers. Each of those layers reads the cached
//! K/V of the last earlier layer of its own attention kind (sliding or full)
//! that still owns a projection. Port of the `kv_shared_layer_index` rule of
//! `Gemma3nTextModel.__init__` / `Gemma4TextModel.__init__` in
//! <https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/gemma4/language.py>.
//!
//! `num_kv_shared_layers` counts back from `num_hidden_layers`, and
//! `layer_types` names each layer's kind, so the rule needs the two to agree on
//! the layer count ([`check_layer_types_len`]).
//!
//! Used by: [`crate::gemma4_layout`] (the MLX Gemma 4 model and the OpenXLA
//! Gemma 4 table), the MLX Gemma 3n model (`src/models/gemma3n.rs`) and the
//! OpenXLA Gemma 3n cache contract (`mlxcel-xla` `emitter/gemma3n.rs`).

/// Refuse a config whose `layer_types` list does not name every layer. The
/// shared tail would otherwise start at a different layer depending on which of
/// the two counts a reader uses.
pub fn check_layer_types_len(
    family: &str,
    layer_types: usize,
    num_hidden_layers: usize,
) -> Result<(), String> {
    if layer_types == num_hidden_layers {
        return Ok(());
    }
    Err(format!(
        "{family} `layer_types` has {layer_types} entries for `num_hidden_layers = \
         {num_hidden_layers}`"
    ))
}

/// The first layer that reads shared K/V; `n_layers` when none does.
#[must_use]
pub fn first_kv_shared_layer(n_layers: usize, num_kv_shared_layers: usize) -> usize {
    n_layers.saturating_sub(num_kv_shared_layers)
}

/// The donor of a KV-shared layer: the last layer below `first_shared` for
/// which `same_kind` holds, where `same_kind(i)` says layer `i` has the
/// shared layer's attention kind. `None` when the unshared prefix has no
/// layer of that kind.
#[must_use]
pub fn kv_donor(first_shared: usize, same_kind: impl Fn(usize) -> bool) -> Option<usize> {
    (0..first_shared).rev().find(|&layer| same_kind(layer))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_donor_is_the_last_unshared_layer_of_the_same_kind() {
        // s f s f | s f: layers 4 and 5 share.
        let sliding = [true, false, true, false, true, false];
        let first = first_kv_shared_layer(sliding.len(), 2);
        assert_eq!(first, 4);
        assert_eq!(kv_donor(first, |i| sliding[i] == sliding[4]), Some(2));
        assert_eq!(kv_donor(first, |i| sliding[i] == sliding[5]), Some(3));
    }

    #[test]
    fn layer_types_must_name_every_layer() {
        assert_eq!(check_layer_types_len("Gemma 4", 4, 4), Ok(()));
        for (listed, layers) in [(3, 4), (5, 4), (0, 1)] {
            let err = check_layer_types_len("Gemma 4", listed, layers).unwrap_err();
            assert_eq!(
                err,
                format!(
                    "Gemma 4 `layer_types` has {listed} entries for `num_hidden_layers = {layers}`"
                )
            );
        }
    }

    #[test]
    fn a_kind_absent_from_the_unshared_prefix_has_no_donor() {
        let sliding = [true, true, false];
        let first = first_kv_shared_layer(sliding.len(), 1);
        assert_eq!(kv_donor(first, |i| sliding[i] == sliding[2]), None);
        // More shared layers than layers: an empty prefix.
        assert_eq!(first_kv_shared_layer(3, 5), 0);
        assert_eq!(kv_donor(0, |_| true), None);
    }
}
