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

//! Tensor orientation rules read from shapes alone (issue #4191).
//!
//! PyTorch stores a depthwise `conv1d.weight` as `[channels, 1, kernel]`;
//! mlx-lm conversions transpose it to `[channels, kernel, 1]`. The MLX
//! sanitize moves a PyTorch weight to the MLX orientation, and the OpenXLA
//! loader accepts either one and uploads the orientation its graph declares.
//! Both decide with [`depthwise_conv_orientation`], in the style of
//! [`falcon_h1_layout`](crate::falcon_h1_layout).

/// The orientation of a depthwise convolution weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvOrientation {
    /// PyTorch `[channels, 1, kernel]` (raw Hugging Face exports).
    Torch,
    /// MLX `[channels, kernel, 1]` (mlx-lm conversions).
    Mlx,
}

/// Classify a depthwise conv weight shape: `[C, K, 1]` is [`ConvOrientation::Mlx`]
/// (also for `K == 1`, where both read the same), `[C, 1, K]` with `K > 1` is
/// [`ConvOrientation::Torch`], and anything else (another rank, or neither
/// trailing axis is 1) is `None`.
///
/// Used by: PLaMo 2 (`src/models/plamo2.rs` `sanitize_weights`), and the
/// `mlxcel-xla` PLaMo 2 / gated-delta checkpoint checks and weight upload.
#[must_use]
pub fn depthwise_conv_orientation(shape: &[usize]) -> Option<ConvOrientation> {
    match shape {
        [_, _, 1] => Some(ConvOrientation::Mlx),
        [_, 1, _] => Some(ConvOrientation::Torch),
        _ => None,
    }
}

/// Whether `shape` is the depthwise conv `[channels, 1, kernel]` (PyTorch) or
/// `[channels, kernel, 1]` (MLX) for the given dimensions.
#[must_use]
pub fn is_depthwise_conv_shape(shape: &[usize], channels: usize, kernel: usize) -> bool {
    shape == [channels, 1, kernel] || shape == [channels, kernel, 1]
}

/// Whether a conv1d weight is still in a raw (PyTorch) layout: rank 3 or
/// more with a last axis other than 1. Qwen3-Next / Qwen3.5 conversions
/// transpose the conv and shift every RMSNorm weight by `+1` in the same
/// pass, so a raw conv also means the norm weights are offsets from one.
///
/// Used by: Qwen3.5 (`src/models/qwen3_5.rs` `sanitize_weights`, which
/// transposes the conv and shifts the norms), and the `mlxcel-xla` gated-delta
/// config, which reads the norms as `(1 + w)` only for a raw checkpoint.
#[must_use]
pub fn is_raw_conv1d_layout(shape: &[usize]) -> bool {
    shape.len() >= 3 && shape[shape.len() - 1] != 1
}

/// Axes that move a PyTorch depthwise conv1d `[C, 1, K]` to MLX `[C, K, 1]`.
pub const TORCH_TO_MLX_CONV1D_AXES: [usize; 3] = [0, 2, 1];

/// Axes that move a PyTorch conv2d `[O, I, H, W]` to MLX `[O, H, W, I]`.
///
/// Used by: Gemma 3n (`src/loading/vlm_gemma.rs` `sanitize_gemma3n_weights`,
/// and the `mlxcel-xla` Gemma 3n audio checkpoint check and weight load).
pub const TORCH_TO_MLX_CONV2D_AXES: [usize; 4] = [0, 2, 3, 1];

/// The PyTorch shape of a conv weight given in its MLX shape: `[C, K, 1]` is
/// `[C, 1, K]` and `[O, H, W, I]` is `[O, I, H, W]`; `None` for another rank.
#[must_use]
pub fn torch_conv_shape(mlx_shape: &[usize]) -> Option<Vec<usize>> {
    match *mlx_shape {
        [c, k, 1] => Some(vec![c, 1, k]),
        [o, h, w, i] => Some(vec![o, i, h, w]),
        _ => None,
    }
}

/// The axes that move a PyTorch conv weight of `rank` to its MLX layout.
#[must_use]
pub fn torch_to_mlx_conv_axes(rank: usize) -> Option<&'static [usize]> {
    match rank {
        3 => Some(&TORCH_TO_MLX_CONV1D_AXES),
        4 => Some(&TORCH_TO_MLX_CONV2D_AXES),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_orientations_are_told_apart() {
        assert_eq!(
            depthwise_conv_orientation(&[4096, 1, 4]),
            Some(ConvOrientation::Torch)
        );
        assert_eq!(
            depthwise_conv_orientation(&[4096, 4, 1]),
            Some(ConvOrientation::Mlx)
        );
    }

    #[test]
    fn kernel_one_reads_as_mlx_and_other_shapes_are_none() {
        assert_eq!(
            depthwise_conv_orientation(&[8, 1, 1]),
            Some(ConvOrientation::Mlx)
        );
        assert_eq!(depthwise_conv_orientation(&[8, 3, 4]), None);
        assert_eq!(depthwise_conv_orientation(&[8, 4]), None);
        assert_eq!(depthwise_conv_orientation(&[8, 1, 4, 1]), None);
    }

    #[test]
    fn shape_check_accepts_either_orientation_only() {
        assert!(is_depthwise_conv_shape(&[6144, 4, 1], 6144, 4));
        assert!(is_depthwise_conv_shape(&[6144, 1, 4], 6144, 4));
        assert!(!is_depthwise_conv_shape(&[6144, 4, 2], 6144, 4));
        assert!(!is_depthwise_conv_shape(&[6144, 1, 3], 6144, 4));
    }

    /// qwen3.5-0.8b-4bit (mlx-vlm) stores `[6144, 4, 1]`; the raw Hugging Face
    /// export stores `[6144, 1, 4]`.
    #[test]
    fn raw_conv1d_layout_is_the_pytorch_one() {
        assert!(is_raw_conv1d_layout(&[6144, 1, 4]));
        assert!(!is_raw_conv1d_layout(&[6144, 4, 1]));
        assert!(!is_raw_conv1d_layout(&[6144, 4]));
    }

    /// The Gemma 3n audio convs of the raw Hugging Face export.
    #[test]
    fn torch_conv_shapes_and_axes_invert_the_mlx_layout() {
        assert_eq!(torch_conv_shape(&[1536, 5, 1]), Some(vec![1536, 1, 5]));
        assert_eq!(
            torch_conv_shape(&[32, 3, 3, 128]),
            Some(vec![32, 128, 3, 3])
        );
        assert_eq!(torch_conv_shape(&[128, 3, 3, 1]), Some(vec![128, 1, 3, 3]));
        assert_eq!(torch_conv_shape(&[4, 4]), None);
        for mlx in [vec![1536usize, 5, 1], vec![32, 3, 3, 128]] {
            let torch = torch_conv_shape(&mlx).unwrap();
            let axes = torch_to_mlx_conv_axes(torch.len()).unwrap();
            let moved: Vec<usize> = axes.iter().map(|&a| torch[a]).collect();
            assert_eq!(moved, mlx);
        }
    }
}
