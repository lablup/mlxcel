//! Qualified flattened-patch capacities of the Qwen-VL IREE vision graphs.
//!
//! Always compiled, without the IREE runtime, so the host preprocessors and
//! the context-floor guard in the main crate can read the capacity a vision
//! graph admits (issue #4192). The emitters re-export these arrays.

/// Qualified flattened-patch capacities for the pinned Qwen2-VL image path.
///
/// Every capacity is divisible by `spatial_merge_size²` for the checkpoint's
/// 2x2 merger. Larger grids fail explicitly instead of triggering an unbounded
/// compile or falling back to the MLX vision encoder.
pub(crate) const QWEN2_VL_PATCH_BUCKETS: [usize; 3] = [16, 64, 256];

/// Qualified flattened-patch capacities for the pinned Qwen3-VL image path,
/// under the same divisibility and fail-closed rules.
pub(crate) const QWEN3_VL_PATCH_BUCKETS: [usize; 4] = [16, 64, 256, 512];

/// Largest packed patch count the Qwen2-VL / Qwen2.5-VL vision graphs admit.
///
/// The host preprocessor caps its resize area at this many patches so an
/// ordinary large image is downscaled to fit instead of being refused.
pub const QWEN2_VL_MAX_IMAGE_PATCHES: usize =
    QWEN2_VL_PATCH_BUCKETS[QWEN2_VL_PATCH_BUCKETS.len() - 1];

/// Largest packed patch count the Qwen3-VL vision graph admits; the host
/// preprocessor caps its resize area at this many patches.
pub const QWEN3_VL_MAX_IMAGE_PATCHES: usize =
    QWEN3_VL_PATCH_BUCKETS[QWEN3_VL_PATCH_BUCKETS.len() - 1];
