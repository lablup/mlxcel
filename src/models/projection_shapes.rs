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

//! Checks of a gated MLP's three projections against `config.json`
//! (issue #4451), shared by the families that lay the MLP out as
//! `gate_proj` / `up_proj` / `down_proj`.

use std::collections::HashSet;
use std::sync::{LazyLock, Mutex, PoisonError};

use mlxcel_core::layers::UnifiedLinear;

/// The width between the projections, as the checkpoint is served.
///
/// `intermediate_size` is only a declaration: nothing in the forward reads it.
/// A checkpoint whose three projections agree on another width computes
/// correctly, so it keeps loading, with one warning per pair of widths rather
/// than one per layer. When they disagree with each
/// other, one of them is broken, and the declared width tells which.
///
/// `widths` is the output width of the gate and up projections and the input
/// width of the down projection.
///
/// Used by: [`check_swiglu_shapes`], the stacked experts of Mixtral and
///          GraniteMoe
pub(crate) fn served_intermediate_size(prefix: &str, widths: [i32; 3], declared: usize) -> usize {
    static REPORTED: LazyLock<Mutex<HashSet<(usize, usize)>>> = LazyLock::new(Mutex::default);

    let [gate, up, down] = widths;
    match usize::try_from(gate) {
        Ok(width) if width > 0 && gate == up && up == down && width != declared => {
            if REPORTED
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert((declared, width))
            {
                tracing::warn!(
                    "{prefix}: the config gives an MLP width of {declared}, but all three \
                     projections are {width} wide; using the checkpoint's width"
                );
            }
            width
        }
        _ => declared,
    }
}

/// Refuse a SwiGLU MLP with a projection whose shape does not fit the config:
/// `in_features` to `intermediate_size` for the gate and up projections, and
/// `intermediate_size` to `out_features` for the down one. A decoder MLP has
/// `hidden_size` on both sides; a connector can take another width.
///
/// The error names the tensor, the expected shape and the found one. Without
/// it, a projection of another width aborts the process at the first forward.
///
/// Used by: Llama3 (and Mistral, Qwen2, Mllama and the Idefics2 connector,
///          which share its MLP), Qwen3, Gemma3, IQuestLoopCoder, Granite
pub(crate) fn check_swiglu_shapes(
    prefix: &str,
    gate_proj: &UnifiedLinear,
    up_proj: &UnifiedLinear,
    down_proj: &UnifiedLinear,
    in_features: usize,
    intermediate_size: usize,
    out_features: usize,
) -> Result<(), String> {
    let widths = [
        gate_proj.logical_widths().1,
        up_proj.logical_widths().1,
        down_proj.logical_widths().0,
    ];
    let inner = served_intermediate_size(prefix, widths, intermediate_size);
    gate_proj.check_shape(&format!("{prefix}.gate_proj"), in_features, inner)?;
    up_proj.check_shape(&format!("{prefix}.up_proj"), in_features, inner)?;
    down_proj.check_shape(&format!("{prefix}.down_proj"), inner, out_features)
}

#[cfg(test)]
#[path = "projection_shapes_tests.rs"]
mod tests;
