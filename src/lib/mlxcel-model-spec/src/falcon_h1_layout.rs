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

//! Falcon-H1 checkpoint layout: which muP contract a checkpoint's weights
//! follow, told apart by the orientation of its depthwise `conv1d.weight`.
//!
//! - **Raw Hugging Face** (PyTorch `[conv_dim, 1, d_conv]`, e.g.
//!   `tiiuae/Falcon-H1-0.5B-Instruct`): no muP multiplier is folded into the
//!   weights.
//! - **MLX** (`[conv_dim, d_conv, 1]`, every mlx-lm conversion such as
//!   `mlx-community/Falcon-H1-0.5B-Instruct-bf16`): mlx-lm's `sanitize()`
//!   folded every multiplier except `key_multiplier` (ml-explore/mlx-lm#2144).
//!
//! This is the test the mlx-lm reference `sanitize()` makes on layer 0,
//! applied to every layer. It works on shapes only, so the MLX loader (on
//! tensors) and the OpenXLA emitter (on safetensors headers) classify a
//! checkpoint the same way (#3806).

/// The muP contract of a Falcon-H1 checkpoint (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FalconH1Layout {
    /// PyTorch `[conv_dim, 1, d_conv]` conv: no multiplier is folded.
    RawHf,
    /// MLX `[conv_dim, d_conv, 1]` conv: every multiplier except
    /// `key_multiplier` is folded into the weights.
    Mlx,
}

/// The config dimensions that fix the `conv1d.weight` shape:
/// `conv_dim = mamba_d_ssm + 2 * mamba_n_groups * mamba_d_state`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FalconH1ConvDims {
    pub d_ssm: usize,
    pub n_groups: usize,
    pub d_state: usize,
    pub d_conv: usize,
}

/// Classify a Falcon-H1 checkpoint from the shapes of its
/// `*.mamba.conv1d.weight` tensors. `fold_is_identity` says whether every
/// multiplier the raw layout leaves unfolded (all but `key_multiplier`) is
/// 1.0, in which case both contracts give the same weights.
///
/// Refused, naming the tensor:
/// - a `conv1d.weight` that is neither layout for the config's `conv_dim`
///   and `mamba_d_conv`;
/// - a checkpoint mixing both layouts across layers, since one half would be
///   read as folded and the other not;
/// - `mamba_d_conv == 1` when the contract matters (`fold_is_identity` is
///   false): `[conv_dim, 1, 1]` is both layouts, so whether the multipliers
///   are already folded cannot be told (mlx-lm treats it as MLX). With every
///   folded multiplier at 1.0 the answer does not matter and the checkpoint
///   is classified as MLX. Every released Falcon-H1 config sets
///   `mamba_d_conv = 4`.
///
/// A checkpoint with no `conv1d.weight` at all is classified as MLX, which
/// folds nothing; the callers' own presence checks refuse it.
///
/// Used by: Falcon-H1 (`src/models/falcon_h1.rs` `checkpoint_is_raw_hf`, and
/// `mlxcel-xla` `Config::validate_recurrent_checkpoint`).
pub fn falcon_h1_layout<'a>(
    convs: impl IntoIterator<Item = (&'a str, &'a [usize])>,
    dims: FalconH1ConvDims,
    fold_is_identity: bool,
) -> Result<FalconH1Layout, String> {
    let FalconH1ConvDims {
        d_ssm,
        n_groups,
        d_state,
        d_conv,
    } = dims;
    let conv_dim = n_groups
        .checked_mul(d_state)
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_add(d_ssm))
        .ok_or_else(|| {
            format!(
                "Falcon-H1 conv_dim = mamba_d_ssm {d_ssm} + 2 x mamba_n_groups {n_groups} x \
                 mamba_d_state {d_state} overflows"
            )
        })?;
    let raw_shape = [conv_dim, 1, d_conv];
    let mlx_shape = [conv_dim, d_conv, 1];
    let mut raw: Option<&str> = None;
    let mut mlx: Option<&str> = None;
    for (name, shape) in convs {
        if shape == raw_shape && d_conv != 1 {
            raw = raw.or(Some(name));
        } else if shape == mlx_shape {
            mlx = mlx.or(Some(name));
        } else {
            return Err(format!(
                "Falcon-H1 {name} has shape {shape:?}, but the config gives {raw_shape:?} \
                 (raw Hugging Face) or {mlx_shape:?} (MLX); conv_dim = mamba_d_ssm {d_ssm} + \
                 2 x mamba_n_groups {n_groups} x mamba_d_state {d_state}, mamba_d_conv {d_conv}"
            ));
        }
    }
    if let (Some(r), Some(m)) = (raw, mlx) {
        return Err(format!(
            "Falcon-H1 checkpoint mixes conv1d layouts: {r} is PyTorch [C, 1, K] (raw Hugging Face) \
             but {m} is MLX [C, K, 1]; the muP multipliers cannot be folded consistently"
        ));
    }
    if d_conv == 1
        && !fold_is_identity
        && let Some(name) = mlx
    {
        return Err(format!(
            "Falcon-H1 config sets mamba_d_conv = 1, so {name} {mlx_shape:?} has the same shape \
             in the raw Hugging Face and the MLX layout, and whether the muP multipliers are \
             already folded cannot be told; refusing rather than guessing"
        ));
    }
    Ok(if raw.is_some() {
        FalconH1Layout::RawHf
    } else {
        FalconH1Layout::Mlx
    })
}

/// The logit factor `lm_head_multiplier / embedding_multiplier` of a tied
/// head whose `embed_tokens` already carries `embedding_multiplier` (the
/// reference's `E h * lm_head_multiplier`), or `None` when that quotient
/// cannot stand in for the two factors in f32:
///
/// - not finite: a zero `embedding_multiplier`, `0 / 0`, or two finite
///   factors whose quotient overflows (`1e20 / 1e-20`);
/// - zero while `lm_head` is non-zero: the quotient underflows to zero
///   (`2^-60 / 2^100`), which would erase every logit the reference
///   represents.
///
/// A subnormal quotient is kept: it is exact whenever both factors are powers
/// of two (`2^-126 / 2 = 2^-127`), and the logits it scales can be normal
/// (`2 * 2^-127 = 2^-126`). A zero `lm_head` gives a zero factor, as in the
/// reference.
///
/// Used by: Falcon-H1 (`src/models/falcon_h1.rs`
/// `ModelArgs::validate_multipliers`, and `mlxcel-xla`
/// `falcon_h1_config::adopt_checkpoint_layout`).
pub fn tied_head_logit_ratio(lm_head: f32, embedding: f32) -> Option<f32> {
    let ratio = lm_head / embedding;
    (ratio.is_finite() && (ratio != 0.0 || lm_head == 0.0)).then_some(ratio)
}

#[cfg(test)]
mod tests {
    use super::*;

    // conv_dim = 8 + 2 * 2 * 3 = 20.
    const DIMS: FalconH1ConvDims = FalconH1ConvDims {
        d_ssm: 8,
        n_groups: 2,
        d_state: 3,
        d_conv: 4,
    };

    fn classify(
        shapes: &[(&str, Vec<usize>)],
        dims: FalconH1ConvDims,
        identity: bool,
    ) -> Result<FalconH1Layout, String> {
        falcon_h1_layout(
            shapes.iter().map(|(n, s)| (*n, s.as_slice())),
            dims,
            identity,
        )
    }

    #[test]
    fn both_layouts_are_told_apart_on_every_layer() {
        let raw = [("l0", vec![20, 1, 4]), ("l1", vec![20, 1, 4])];
        let mlx = [("l0", vec![20, 4, 1]), ("l1", vec![20, 4, 1])];
        for identity in [false, true] {
            assert_eq!(classify(&raw, DIMS, identity), Ok(FalconH1Layout::RawHf));
            assert_eq!(classify(&mlx, DIMS, identity), Ok(FalconH1Layout::Mlx));
        }
        assert_eq!(classify(&[], DIMS, false), Ok(FalconH1Layout::Mlx));
    }

    #[test]
    fn mixed_layouts_are_refused_naming_both_tensors() {
        let mixed = [("l0", vec![20, 1, 4]), ("l1", vec![20, 4, 1])];
        let err = classify(&mixed, DIMS, true).unwrap_err();
        assert!(err.contains("mixes conv1d layouts"), "{err}");
        assert!(err.contains("l0") && err.contains("l1"), "{err}");
    }

    #[test]
    fn a_shape_outside_both_layouts_is_refused_naming_it() {
        // The `n_groups` term matters: sized by `d_state` alone, 14 would pass.
        for bad in [
            vec![14, 4, 1],
            vec![20, 4],
            vec![20, 4, 1, 1],
            vec![20, 3, 1],
        ] {
            let err =
                classify(&[("l0", vec![20, 4, 1]), ("l1", bad.clone())], DIMS, true).unwrap_err();
            assert!(
                err.contains("l1") && err.contains("[20, 1, 4]") && err.contains("[20, 4, 1]"),
                "{bad:?}: {err}"
            );
        }
        let huge = FalconH1ConvDims {
            d_state: usize::MAX,
            ..DIMS
        };
        let err = classify(&[("l0", vec![20, 4, 1])], huge, true).unwrap_err();
        assert!(err.contains("overflows"), "{err}");
    }

    #[test]
    fn d_conv_one_is_refused_only_when_the_contract_matters() {
        let one = FalconH1ConvDims { d_conv: 1, ..DIMS };
        let shapes = [("l0", vec![20, 1, 1])];
        let err = classify(&shapes, one, false).unwrap_err();
        assert!(
            err.contains("mamba_d_conv = 1") && err.contains("l0"),
            "{err}"
        );
        assert_eq!(classify(&shapes, one, true), Ok(FalconH1Layout::Mlx));
    }

    #[test]
    fn tied_head_logit_ratio_refuses_quotients_f32_cannot_hold() {
        let p = |e: i32| 2f32.powi(e);
        for (lm_head, embedding, want) in [
            (0.625, 0.75, Some(0.625f32 / 0.75)),
            (f32::MAX, 1.0, Some(f32::MAX)),
            (f32::MAX, -1.0, Some(-f32::MAX)),
            // The smallest normal quotient, subnormal ones down to the
            // smallest (all exact), and a zero head (zero logits).
            (f32::MIN_POSITIVE, 1.0, Some(f32::MIN_POSITIVE)),
            (f32::MIN_POSITIVE, 2.0, Some(f32::from_bits(0x0040_0000))),
            (p(-126), p(20), Some(f32::from_bits(1 << 3))),
            (p(-100), p(49), Some(f32::from_bits(1))),
            (0.0, 3.0, Some(0.0)),
            (0.0, f32::MAX, Some(0.0)),
            // Not finite.
            (0.625, 0.0, None),
            (0.0, 0.0, None),
            (1e20, 1e-20, None),
            (f32::MAX, 0.5, None),
            // Underflow to zero (both factors exact in f32), including half
            // the smallest subnormal, which rounds to even (zero).
            (p(-60), p(100), None),
            (f32::MIN_POSITIVE, f32::MAX, None),
            (p(-100), p(50), None),
        ] {
            let got = tied_head_logit_ratio(lm_head, embedding);
            assert_eq!(
                got.map(f32::to_bits),
                want.map(f32::to_bits),
                "{lm_head} / {embedding}"
            );
        }
    }
}
