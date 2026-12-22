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

//! The fused gate/up expert bank of GraniteMoE (issue #4196).
//!
//! A Hugging Face GraniteMoE checkpoint stores each layer's routed experts as
//! two stacked tensors under `block_sparse_moe`:
//!
//! - `input_linear.weight` `[experts, 2 * intermediate, hidden]`: the gate
//!   projection in the first `intermediate` rows of every expert, the up
//!   projection in the second;
//! - `output_linear.weight` `[experts, hidden, intermediate]`: the down
//!   projection.
//!
//! The MLX loader splits `input_linear` into `switch_mlp.gate_proj` /
//! `switch_mlp.up_proj` and renames `output_linear` to `switch_mlp.down_proj`;
//! the OpenXLA loader slices the same rows at upload. Both read the split rule
//! here, so the gate half cannot be taken from one end on one backend and the
//! other end on the other.

//!
//! An `mlx_lm.convert` export stores the split bank instead, as the stacked
//! `switch_mlp.{gate,up,down}_proj` tensors ([`granitemoe_bank`], issue #4252).

use std::ops::Range;

/// The fused gate/up bank's stem under the layer's MoE prefix.
pub const GRANITEMOE_GATE_UP: &str = "input_linear";

/// The down-projection bank's stem under the layer's MoE prefix.
pub const GRANITEMOE_DOWN: &str = "output_linear";

/// The stacked bank's stem under the layer's MoE prefix in an
/// `mlx_lm.convert` export.
pub const GRANITEMOE_SWITCH_MLP: &str = "switch_mlp";

/// How a GraniteMoE checkpoint stores one layer's routed experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraniteMoeBank {
    /// The original release's [`GRANITEMOE_GATE_UP`] / [`GRANITEMOE_DOWN`] pair.
    FusedGateUp,
    /// The stacked [`GRANITEMOE_SWITCH_MLP`] `gate_proj` / `up_proj` /
    /// `down_proj` tensors, quantized or not.
    SwitchMlp,
}

/// The bank layout of the layer whose MoE prefix is `moe_prefix`
/// (`model.layers.0.block_sparse_moe`), from the checkpoint's tensor names:
/// the stacked layout when all three `switch_mlp` projections are present,
/// else the fused one when its gate/up bank is. `None` when neither is.
#[must_use]
pub fn granitemoe_bank(
    moe_prefix: &str,
    has_tensor: impl Fn(&str) -> bool,
) -> Option<GraniteMoeBank> {
    let stacked = ["gate_proj", "up_proj", "down_proj"].iter().all(|proj| {
        has_tensor(&format!(
            "{moe_prefix}.{GRANITEMOE_SWITCH_MLP}.{proj}.weight"
        ))
    });
    if stacked {
        Some(GraniteMoeBank::SwitchMlp)
    } else if has_tensor(&format!("{moe_prefix}.{GRANITEMOE_GATE_UP}.weight")) {
        Some(GraniteMoeBank::FusedGateUp)
    } else {
        None
    }
}

/// The rows of each expert's fused `[2 * intermediate, hidden]` slab that hold
/// the gate and the up projection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedGateUpSplit {
    /// The gate projection's rows (`0..intermediate`).
    pub gate: Range<usize>,
    /// The up projection's rows (`intermediate..2 * intermediate`).
    pub up: Range<usize>,
}

/// The split for an expert intermediate width: gate first, then up.
#[must_use]
pub fn fused_gate_up_rows(intermediate: usize) -> FusedGateUpSplit {
    FusedGateUpSplit {
        gate: 0..intermediate,
        up: intermediate..2 * intermediate,
    }
}

/// The split of a fused bank with checkpoint shape `shape`, which must be
/// `[experts, 2 * intermediate, hidden]` with a positive, even middle axis.
///
/// # Errors
/// Names the tensor shape when it is not a rank-3 bank with an even,
/// non-zero fused axis.
pub fn split_fused_gate_up(shape: &[usize]) -> Result<FusedGateUpSplit, String> {
    match shape {
        [experts, fused, hidden]
            if *experts > 0 && *hidden > 0 && *fused > 0 && fused.is_multiple_of(2) =>
        {
            Ok(fused_gate_up_rows(fused / 2))
        }
        _ => Err(format!(
            "fused gate/up expert bank has shape {shape:?}; expected \
             [experts, 2 * intermediate, hidden]"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_takes_the_first_half_and_up_the_second() {
        let split = split_fused_gate_up(&[32, 1024, 1024]).expect("valid bank");
        assert_eq!(split.gate, 0..512);
        assert_eq!(split.up, 512..1024);
        assert_eq!(split, fused_gate_up_rows(512));
    }

    #[test]
    fn the_bank_layout_follows_the_tensor_names() {
        let prefix = "model.layers.0.block_sparse_moe";
        let layout = |stems: &[&str]| {
            let names: Vec<String> = stems
                .iter()
                .map(|stem| format!("{prefix}.{stem}.weight"))
                .collect();
            granitemoe_bank(prefix, |n| names.iter().any(|name| name == n))
        };
        let switch = [
            "switch_mlp.gate_proj",
            "switch_mlp.up_proj",
            "switch_mlp.down_proj",
        ];
        assert_eq!(layout(&switch), Some(GraniteMoeBank::SwitchMlp));
        assert_eq!(
            layout(&["input_linear", "output_linear"]),
            Some(GraniteMoeBank::FusedGateUp)
        );
        assert_eq!(layout(&switch[..2]), None, "an incomplete stacked bank");
        assert_eq!(layout(&["router.layer"]), None);
    }

    #[test]
    fn malformed_banks_are_refused_by_shape() {
        for shape in [
            vec![32, 1023, 1024],
            vec![1024, 1024],
            vec![0, 4, 8],
            vec![4, 0, 8],
            vec![4, 4, 0],
            vec![2, 4, 8, 1],
        ] {
            let error = split_fused_gate_up(&shape).expect_err("refused");
            assert!(error.contains(&format!("{shape:?}")), "{error}");
        }
    }
}
