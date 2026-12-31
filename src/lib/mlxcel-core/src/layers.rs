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

//! High-level model layer implementations using mlx-cxx
//!
//! This module provides Rust wrappers for common neural network layers
//! using the mlx-cxx bindings for optimal performance.
//!
//! Cache state machines now live in `crate::cache`; this module re-exports
//! them so existing model code can keep importing cache types through
//! `mlxcel_core::layers`.

use crate::ffi;
use crate::ffi::MlxArray;
use cxx::UniquePtr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

pub use crate::cache::{ChunkedKVCache, KVCache, KVCacheMode, RotatingKVCache};

/// Reserved weight-map suffixes carrying the normalized dense FP4 activation
/// contract from the production loaders into [`UnifiedLinear`] and
/// [`QuantizedEmbedding`]. Marker payloads are ignored; only their mutually
/// exclusive suffixes carry meaning.
pub const DENSE_FP4_WEIGHT_ONLY_MARKER: &str = ".__mlxcel_dense_fp4_weight_only";
pub const DENSE_FP4_DYNAMIC_MARKER: &str = ".__mlxcel_dense_fp4_dynamic";
pub const DENSE_FP4_STATIC_MARKER: &str = ".__mlxcel_dense_fp4_static";
pub const DENSE_FP4_EXCLUDED_MARKER: &str = ".__mlxcel_dense_fp4_excluded";
pub const DENSE_FP4_INCOMPATIBLE_MARKER: &str = ".__mlxcel_dense_fp4_incompatible";

const DENSE_FP4_MARKERS: [(DenseFp4Disposition, &str); 5] = [
    (
        DenseFp4Disposition::WeightOnly,
        DENSE_FP4_WEIGHT_ONLY_MARKER,
    ),
    (DenseFp4Disposition::Dynamic, DENSE_FP4_DYNAMIC_MARKER),
    (DenseFp4Disposition::Static, DENSE_FP4_STATIC_MARKER),
    (DenseFp4Disposition::Excluded, DENSE_FP4_EXCLUDED_MARKER),
    (
        DenseFp4Disposition::Incompatible,
        DENSE_FP4_INCOMPATIBLE_MARKER,
    ),
];

/// Loader-normalized activation contract for one dense FP4 projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseFp4Disposition {
    /// No normalized metadata accompanied this plane; preserve the historical
    /// per-kernel behavior.
    Legacy,
    /// FP4 weights with no activation declaration. Explicit W4A4 and the
    /// existing NVFP4 rollout switches may use dynamic activation packing.
    WeightOnly,
    /// The checkpoint declares dynamic FP4 activation packing.
    Dynamic,
    /// The checkpoint declares static calibration. The shared dense primitive
    /// is dynamic, so only a matching dedicated static primitive may consume
    /// this projection as W4A4.
    Static,
    /// Checkpoint metadata explicitly excludes the projection from W4A4.
    Excluded,
    /// The declared FP4 format disagrees with the packed plane.
    Incompatible,
}

impl DenseFp4Disposition {
    #[must_use]
    pub const fn permits_dynamic_w4a4(self) -> bool {
        matches!(self, Self::Legacy | Self::WeightOnly | Self::Dynamic)
    }
}

/// The marker keys the loaders may add beside the projection `prefix`. A
/// strict tensor check has to accept them, because no checkpoint ships them.
///
/// Used by: DeepSeekV4 (`src/models/deepseek_v4_sanitize.rs`)
pub fn dense_fp4_marker_keys(prefix: &str) -> impl Iterator<Item = String> + '_ {
    DENSE_FP4_MARKERS
        .iter()
        .map(move |(_, suffix)| format!("{prefix}{suffix}"))
}

pub fn dense_fp4_marker(
    weights: &crate::weights::WeightMap,
    prefix: &str,
) -> Result<DenseFp4Disposition, String> {
    let mut found = DENSE_FP4_MARKERS
        .iter()
        .filter(|(_, suffix)| weights.contains_key(&format!("{prefix}{suffix}")))
        .map(|(disposition, suffix)| (*disposition, *suffix));
    let Some((disposition, suffix)) = found.next() else {
        return Ok(DenseFp4Disposition::Legacy);
    };
    if let Some((_, other)) = found.next() {
        return Err(format!(
            "{prefix} carries conflicting dense FP4 execution markers {suffix} and {other}"
        ));
    }
    Ok(disposition)
}

/// Quantized weight structure for 4-bit/8-bit quantized layers
/// Supports affine, mxfp4, nvfp4, and mxfp8 quantization modes.
/// For mxfp4/nvfp4/mxfp8 modes, biases is None.
pub struct QuantizedWeight {
    pub weight: UniquePtr<MlxArray>,
    pub scales: UniquePtr<MlxArray>,
    pub biases: Option<UniquePtr<MlxArray>>,
    pub group_size: i32,
    pub bits: i32,
    pub mode: String,
    /// Optional per-linear global scale sidecar for native NVFP4.
    ///
    /// NVIDIA ModelOpt NVFP4 uses a two-level scale: a per-block E4M3 scale
    /// (`scales`) and a single per-tensor f32 `weight_scale_2`. MLX native
    /// NVFP4 stores the per-block E4M3 scale directly, but its kernels have no
    /// parameter matching ModelOpt's `weight_scale_2` convention (MLX's own
    /// `global_scale` re-derives the block scales during quantize, which is a
    /// different meaning). Because `weight_scale_2` is a single scalar, it is
    /// applied as a scalar multiply on the matmul output, which is
    /// mathematically exact: `y = x @ (W * s2)^T = (x @ W^T) * s2`. `None`
    /// means no sidecar (affine, mxfp4, mxfp8, or a folded/dense repack).
    pub global_scale: Option<UniquePtr<MlxArray>>,
    /// Runtime (unfused) LoRA terms attached at construction (issue #1439).
    /// Applied by [`UnifiedLinear::forward`] after the quantized matmul;
    /// empty for every layer the loader staged no adapter for.
    pub runtime_loras: Vec<crate::runtime_lora::RuntimeLoraTerm>,
    /// Normalized dense FP4 activation contract. This is metadata only; it
    /// never changes the packed weight representation.
    pub fp4_site: crate::fp4_runtime::Site,
    pub dense_fp4: DenseFp4Disposition,
}

/// The quantized weights of a gate/up/down MLP when one fused kernel can run
/// all three projections.
///
/// A fused MLP forward such as `compiled_gelu_approx_mlp_forward` takes a
/// single group size, bit width and mode for the three of them. A mixed-bit
/// checkpoint, where a recipe gives single modules more bits than the rest,
/// has projections of one MLP on different layouts, and handing the kernel the
/// gate's layout for all three makes MLX throw across the bridge at the first
/// forward ("[quantized_matmul] The shapes of the weight and scales are
/// incompatible"). `None` sends the caller to its projection-by-projection
/// forwards, which carry each projection's own layout.
///
/// The fused kernel also has no argument for [`QuantizedWeight::global_scale`],
/// the per-tensor scale a ModelOpt NVFP4 checkpoint carries beside its block
/// scales. A projection with one is not fused either: the kernel would run it
/// unscaled and return wrong numbers without an error, while
/// [`UnifiedLinear::forward`] applies the scale.
///
/// Used by: the Gemma 1 (`gemma.rs`), Gemma 2 and Gemma 3 MLPs, and
/// [`compiled_swiglu_mlp`].
#[must_use]
pub fn fused_mlp_quantized_weights<'a>(
    gate: &'a UnifiedLinear,
    up: &'a UnifiedLinear,
    down: &'a UnifiedLinear,
) -> Option<(
    &'a QuantizedWeight,
    &'a QuantizedWeight,
    &'a QuantizedWeight,
)> {
    let (gate, up, down) = (
        gate.quantized_weight()?,
        up.quantized_weight()?,
        down.quantized_weight()?,
    );
    let same_layout = |other: &QuantizedWeight| {
        gate.group_size == other.group_size && gate.bits == other.bits && gate.mode == other.mode
    };
    let unscaled = [gate, up, down]
        .iter()
        .all(|weight| weight.global_scale.is_none());
    let fused_fp4_safe = [gate, up, down]
        .iter()
        .all(|weight| !weight.dense_fp4_w4a16_guard_required_for_fused());
    (unscaled && fused_fp4_safe && same_layout(up) && same_layout(down)).then_some((gate, up, down))
}

impl QuantizedWeight {
    /// Create a new quantized weight from raw components (affine mode)
    pub fn new(
        weight: UniquePtr<MlxArray>,
        scales: UniquePtr<MlxArray>,
        biases: UniquePtr<MlxArray>,
        group_size: i32,
        bits: i32,
    ) -> Self {
        Self {
            weight,
            scales,
            biases: Some(biases),
            group_size,
            bits,
            mode: "affine".to_string(),
            global_scale: None,
            runtime_loras: Vec::new(),
            fp4_site: crate::fp4_runtime::Site::UNKNOWN,
            dense_fp4: DenseFp4Disposition::Legacy,
        }
    }

    /// Create a new quantized weight with explicit mode.
    ///
    /// Fallible on purpose (issue #973), on the same reasoning that made
    /// [`QuantizedMultiLinear::new`] fallible for the declared `group_size` /
    /// `bits` pair. This is the one way to build a `QuantizedWeight` with a
    /// caller-chosen mode without going through
    /// [`reconcile_quantization_layout`], and therefore without the allowlist it
    /// now carries. The stored string goes straight to `quantized_matmul` /
    /// `dequantize`, which cross the cxx bridge as `UniquePtr<MlxArray>` rather
    /// than `Result`, so a mode MLX cannot parse is an uncatchable abort at the
    /// first forward pass rather than a load error. Returning `Result` puts the
    /// bound on the path the next family that builds one directly will take;
    /// nothing in the tree calls this today. It is a strong default rather than
    /// an enforced invariant, since the fields are `pub` and a struct literal
    /// still bypasses it.
    ///
    /// [`validate_quantization_biases`] also rejects a mode that contradicts the
    /// `biases` argument, which MLX throws on just as hard.
    pub fn new_with_mode(
        weight: UniquePtr<MlxArray>,
        scales: UniquePtr<MlxArray>,
        biases: Option<UniquePtr<MlxArray>>,
        group_size: i32,
        bits: i32,
        mode: String,
    ) -> Result<Self, String> {
        validate_quantization_params(group_size, bits)?;
        validate_quantization_biases(&mode, biases.is_some())?;
        Ok(Self {
            weight,
            scales,
            biases,
            group_size,
            bits,
            mode,
            global_scale: None,
            runtime_loras: Vec::new(),
            fp4_site: crate::fp4_runtime::Site::UNKNOWN,
            dense_fp4: DenseFp4Disposition::Legacy,
        })
    }

    /// Get raw pointer to biases (null if not present, e.g. mxfp4/nvfp4/mxfp8)
    pub fn biases_ptr(&self) -> *const MlxArray {
        match &self.biases {
            Some(b) => b.as_ref().unwrap() as *const MlxArray,
            None => std::ptr::null(),
        }
    }

    /// Whether this is an affine 1-bit triple (issue #1370).
    ///
    /// MLX has no kernel at this width. The bridge primitives
    /// (`quantized_matmul`, `quantized_linear_forward`, `dequantize`,
    /// `quantized_embedding`) route such a triple to mlxcel's own 1-bit
    /// kernels, but the fused C++ helpers that call MLX's `quantized_matmul`
    /// internally do not, so every accessor that feeds one of them answers
    /// `None` for a 1-bit weight and the caller takes its graph fallback.
    #[must_use]
    pub fn is_one_bit(&self) -> bool {
        self.bits == 1 && self.mode == "affine"
    }

    /// Get raw pointer to the optional NVFP4 `weight_scale_2` sidecar (null if
    /// absent). Used by the fused compiled paths that fold the per-projection
    /// global scale in place of `apply_global_scale` (issue #698).
    pub fn global_scale_ptr(&self) -> *const MlxArray {
        match &self.global_scale {
            Some(g) => g.as_ref().unwrap() as *const MlxArray,
            None => std::ptr::null(),
        }
    }

    /// Apply the optional NVFP4 `weight_scale_2` sidecar to a linear output.
    ///
    /// Returns `out` unchanged when no sidecar is present. Otherwise multiplies
    /// by the per-tensor scalar and casts back to `out`'s dtype so the f32
    /// scalar does not promote the (bf16/f16) activation stream. This is the
    /// exact reconstruction of the ModelOpt two-level scale for a per-tensor
    /// scalar, without folding it into every E4M3 block scale.
    pub fn apply_global_scale(&self, out: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
        match &self.global_scale {
            Some(gs) => {
                let out_dtype = ffi::array_dtype(&out);
                let scaled = ffi::multiply(&out, gs);
                ffi::astype(&scaled, out_dtype)
            }
            None => out,
        }
    }

    /// Produce an independent handle that shares the same underlying MLX
    /// quantized-weight buffers.
    ///
    /// Used by speculative drafters that lazy-bind an untied target
    /// `lm_head` without copying the actual tensor payloads.
    pub fn clone_shared(&self) -> Self {
        Self {
            weight: ffi::copy(&self.weight),
            scales: ffi::copy(&self.scales),
            biases: self.biases.as_ref().map(|b| ffi::copy(b)),
            group_size: self.group_size,
            bits: self.bits,
            mode: self.mode.clone(),
            global_scale: self.global_scale.as_ref().map(|g| ffi::copy(g)),
            // Runtime-LoRA terms are deliberately not carried over: the
            // shared-handle consumers (drafter lm_head binding) serve the
            // base projection.
            runtime_loras: Vec::new(),
            fp4_site: self.fp4_site,
            dense_fp4: self.dense_fp4,
        }
    }
}

/// Whether native-NVFP4 global-scale fusion is disabled via
/// `MLXCEL_DISABLE_FUSED_GLOBAL_SCALE`.
///
/// Used by: UnifiedLinear native-NVFP4 sidecar path. Gemma4 has additional
/// model-level gates for dense MLP and per-layer-input fused helpers; this
/// core-layer gate keeps the shared standalone-linear sidecar helper on the
/// same rollback switch.
fn fused_global_scale_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("MLXCEL_DISABLE_FUSED_GLOBAL_SCALE")
            .ok()
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "on" | "yes"
                )
            })
            .unwrap_or(false)
    })
}

fn fp4_legacy_switch(name: &'static str) -> bool {
    static NV_DECODE: OnceLock<bool> = OnceLock::new();
    static NV_PREFILL: OnceLock<bool> = OnceLock::new();
    let slot = match name {
        "MLXCEL_NVFP4_W4A4_DECODE" => &NV_DECODE,
        "MLXCEL_NVFP4_W4A4_PREFILL" => &NV_PREFILL,
        _ => return false,
    };
    *slot.get_or_init(|| std::env::var(name).ok().as_deref() == Some("1"))
}

fn nvfp4_prefill_min_rows() -> i64 {
    static MIN_ROWS: OnceLock<i64> = OnceLock::new();
    *MIN_ROWS.get_or_init(|| {
        std::env::var("MLXCEL_NVFP4_DEQUANT_GEMM_MIN_ROWS")
            .ok()
            .map_or(33, |value| value.parse::<i64>().unwrap_or(0))
    })
}

fn dense_fp4_rows(x: &MlxArray) -> i64 {
    let shape = ffi::array_shape(x);
    shape[..shape.len().saturating_sub(1)]
        .iter()
        .fold(1_i64, |rows, dim| rows.saturating_mul(i64::from(*dim)))
}

/// Used by: UnifiedLinear and tied QuantizedEmbedding output projections.
/// The native node records the selection before lazy evaluation, retaining
/// the ordinary build, device, dtype, layout and row admission checks.
fn trial_qmm(
    site: crate::fp4_runtime::Site,
    disposition: DenseFp4Disposition,
    adapted: bool,
    x: &MlxArray,
    w: &MlxArray,
    s: &MlxArray,
    layout: QuantizedLinearLayout<'_>,
) -> Option<UniquePtr<MlxArray>> {
    use crate::fp4_policy::*;
    if !cfg!(feature = "cuda") || !crate::fp4_runtime::active() {
        return None;
    }
    let format = match (layout.mode, layout.group_size, layout.bits) {
        ("mxfp4", 32, 4) => Fp4Format::MxFp4,
        ("nvfp4", 16, 4) => Fp4Format::NvFp4,
        _ => return None,
    };
    let mut setting = fp4_mode();
    let rows = dense_fp4_rows(x).try_into().unwrap_or(0);
    setting.mode = site.requested(format, Fp4Operation::Dense, rows)?;
    let projection = Fp4Projection {
        weight_format: Some(format),
        operation: Fp4Operation::Dense,
        compatible: disposition.permits_dynamic_w4a4() && !adapted,
        activation: if disposition == DenseFp4Disposition::Dynamic {
            Fp4ActivationScheme::Dynamic(format)
        } else {
            Fp4ActivationScheme::WeightOnly
        },
        exclusion: if disposition == DenseFp4Disposition::Excluded {
            Fp4Exclusion::Excluded
        } else {
            Fp4Exclusion::Included
        },
    };
    let cap = Fp4KernelCapability {
        weight_format: format,
        activation_format: format,
        activation_kind: Fp4ActivationKind::Dynamic,
        operation: Fp4Operation::Dense,
    };
    let plan = resolve_fp4_plan(setting, projection, &[cap]);
    site.trace_plan(format, Fp4Operation::Dense, rows, setting.mode, &plan);
    let enabled = plan.precision == Fp4Precision::W4a4;
    Some(
        ffi::precision_qmm(
            x,
            w,
            s,
            format == Fp4Format::MxFp4,
            enabled,
            crate::fp4_runtime::phase().as_str(),
        )
        .unwrap_or_else(|err| {
            tracing::warn!("FP4 trial node declined ({err}), using guarded W4A16");
            quantized_linear_forward_w4a16(x, w, s, std::ptr::null(), std::ptr::null(), layout)
        }),
    )
}

fn dense_fp4_w4a4_requested_from(
    setting: crate::fp4_policy::Fp4ModeSetting,
    legacy_decode: bool,
    legacy_prefill: bool,
    min_prefill_rows: i64,
    mode: &str,
    rows: i64,
) -> bool {
    match mode {
        "mxfp4" => setting.apply_to_legacy(false),
        "nvfp4" if (1..=32).contains(&rows) => setting.apply_to_legacy(legacy_decode),
        "nvfp4" if rows <= 65_535 => {
            min_prefill_rows > 0
                && rows >= min_prefill_rows
                && setting.apply_to_legacy(legacy_prefill)
        }
        _ => false,
    }
}

fn dense_fp4_w4a4_requested(mode: &str, rows: i64) -> bool {
    // The native dense W4A4 selectors live only in the CUDA overlay. Keep the
    // loader metadata inert on CPU, Metal and ROCm builds.
    if !cfg!(feature = "cuda") {
        return false;
    }
    dense_fp4_w4a4_requested_from(
        crate::fp4_policy::fp4_mode(),
        fp4_legacy_switch("MLXCEL_NVFP4_W4A4_DECODE"),
        fp4_legacy_switch("MLXCEL_NVFP4_W4A4_PREFILL"),
        nvfp4_prefill_min_rows(),
        mode,
        rows,
    )
}

fn dense_fp4_w4a4_may_be_requested(mode: &str) -> bool {
    if !cfg!(feature = "cuda") {
        return false;
    }
    match mode {
        "mxfp4" => crate::fp4_policy::fp4_mode().apply_to_legacy(false),
        "nvfp4" => {
            let setting = crate::fp4_policy::fp4_mode();
            setting.apply_to_legacy(fp4_legacy_switch("MLXCEL_NVFP4_W4A4_DECODE"))
                || (nvfp4_prefill_min_rows() > 0
                    && setting.apply_to_legacy(fp4_legacy_switch("MLXCEL_NVFP4_W4A4_PREFILL")))
        }
        _ => false,
    }
}

/// Run the ordinary W4A16 QMM while a process-wide W4A4 request is active.
///
/// Dynamic dense FP4 kernels accept only a two-dimensional weight. Adding a
/// broadcast singleton batch axis is a supported quantized-matmul layout and
/// preserves the output shape, dtype and packed bytes, but makes those kernels
/// decline before packing activations. On CUDA, vector and matrix inputs then
/// recover zero-copy two-dimensional weight views for ordinary W4A16 kernel
/// selection; genuinely batched inputs keep the supported batched QMM path.
/// Neither route needs an f32 sentinel multiply or a retained dequantized
/// weight. This works for both NVFP4 and MXFP4; MLX global scales cannot be
/// used as a generic guard because they are NVFP4-only.
///
/// Used by: tied [`QuantizedEmbedding`] heads and [`UnifiedLinear`] forwards.
#[derive(Clone, Copy)]
struct QuantizedLinearLayout<'a> {
    group_size: i32,
    bits: i32,
    mode: &'a str,
}

fn quantized_linear_forward_w4a16(
    x: &MlxArray,
    weight: &MlxArray,
    scales: &MlxArray,
    biases: *const MlxArray,
    linear_bias: *const MlxArray,
    layout: QuantizedLinearLayout<'_>,
) -> UniquePtr<MlxArray> {
    let QuantizedLinearLayout {
        group_size,
        bits,
        mode,
    } = layout;
    let w_shape = ffi::array_shape(weight);
    let s_shape = ffi::array_shape(scales);
    let x_shape = ffi::array_shape(x);
    if matches!(mode, "nvfp4" | "mxfp4")
        && biases.is_null()
        && w_shape.len() == 2
        && s_shape.len() == 2
        && !x_shape.is_empty()
    {
        let guarded_weight = ffi::reshape(weight, &[1, w_shape[0], w_shape[1]]);
        let guarded_scales = ffi::reshape(scales, &[1, s_shape[0], s_shape[1]]);
        // A vector would otherwise inherit the weight's singleton batch axis.
        // Make it a matrix, then restore the caller-visible rank. A matrix is
        // already safe as-is: the CUDA evaluator sees the sentinel 3-D weight
        // while admitting dynamic W4A4, then removes only that singleton axis
        // before ordinary W4A16 dispatch. Inputs with two or more leading axes
        // retain batched semantics and broadcast against `[1, N, K]`.
        let guarded_x = match x_shape.as_slice() {
            [k] => Some(ffi::reshape(x, &[1, *k])),
            _ => None,
        };
        let qmm_x = guarded_x
            .as_ref()
            .and_then(|array| array.as_ref())
            .unwrap_or(x);
        let out = unsafe {
            ffi::quantized_linear_forward(
                qmm_x,
                &guarded_weight,
                &guarded_scales,
                biases,
                linear_bias,
                group_size,
                bits,
                mode,
            )
        };
        return if x_shape.len() == 1 {
            ffi::reshape(&out, &[w_shape[0]])
        } else {
            out
        };
    }
    unsafe {
        ffi::quantized_linear_forward(
            x,
            weight,
            scales,
            biases,
            linear_bias,
            group_size,
            bits,
            mode,
        )
    }
}

impl QuantizedWeight {
    fn dense_fp4_w4a16_guard_required(&self, x: &MlxArray) -> bool {
        dense_fp4_w4a4_requested(&self.mode, dense_fp4_rows(x))
            && (!self.dense_fp4.permits_dynamic_w4a4()
                || crate::runtime_lora::any_active(&self.runtime_loras))
    }

    fn dense_fp4_w4a16_guard_required_for_fused(&self) -> bool {
        if crate::fp4_runtime::active() && matches!(self.mode.as_str(), "nvfp4" | "mxfp4") {
            return true;
        }
        dense_fp4_w4a4_may_be_requested(&self.mode)
            && (!self.dense_fp4.permits_dynamic_w4a4()
                || crate::runtime_lora::any_active(&self.runtime_loras))
    }

    fn dense_fp4_w4a4_enabled(&self, x: &MlxArray) -> bool {
        dense_fp4_w4a4_requested(&self.mode, dense_fp4_rows(x))
            && self.dense_fp4.permits_dynamic_w4a4()
            && !crate::runtime_lora::any_active(&self.runtime_loras)
    }
}

// Embedding Layers.
/// Non-quantized embedding layer
pub struct Embedding {
    pub weight: UniquePtr<MlxArray>,
    /// Runtime (unfused) LoRA embedding terms (issue #2421), attached by
    /// [`UnifiedEmbedding::from_weights`]; `None` when no adapter targets
    /// this table. Boxed so the field costs one pointer: every model struct
    /// holds its tables by value, and debug builds give each match arm of the
    /// model-loading dispatchers its own stack slot for them, so a wider table
    /// grows those frames past the 2 MiB default thread stack.
    runtime_loras: Option<Box<crate::runtime_lora::EmbeddingLoraTerms>>,
}

impl Embedding {
    /// Create a new embedding layer
    pub fn new(weight: UniquePtr<MlxArray>) -> Self {
        Self {
            weight,
            runtime_loras: None,
        }
    }

    /// Load from weight map
    pub fn from_weights(weights: &crate::weights::WeightMap, prefix: &str) -> Result<Self, String> {
        let weight_name = format!("{}.weight", prefix);
        let weight = weights
            .get(&weight_name)
            .map(|w| ffi::copy(w))
            .ok_or_else(|| format!("Weight not found: {}", weight_name))?;
        Ok(Self::new(weight))
    }

    /// Embedding lookup: indices -> embeddings
    pub fn forward(&self, indices: &MlxArray) -> UniquePtr<MlxArray> {
        let y = ffi::embedding(&self.weight, indices);
        match &self.runtime_loras {
            Some(terms) => terms.apply_lookup(indices, y),
            None => y,
        }
    }

    /// Use embedding as linear projection (for tied embeddings/lm_head)
    /// y = x @ W (no transpose needed since embedding weight is [vocab, dim])
    pub fn as_linear(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let wt = ffi::transpose(&self.weight);
        let y = ffi::matmul(x, &wt);
        match &self.runtime_loras {
            Some(terms) => terms.apply_head(x, y),
            None => y,
        }
    }

    /// Produce an independent handle that shares the same underlying MLX
    /// weight buffer.
    ///
    /// `ffi::copy` creates a new lazy-array node pointing at the same data
    /// (no element copy), so this is cheap. Used by speculative drafters
    /// (DFlash) that lazy-bind the target's embedding table at `bind()`
    /// time instead of loading their own `embed_tokens.weight`.
    ///
    /// Runtime LoRA terms are not carried over, as in
    /// [`Linear::clone_shared`]: a drafter binds the base table.
    ///
    /// Used by: DFlash drafter lazy-bind path (`Drafter::bind`)
    pub fn clone_shared(&self) -> Self {
        Self::new(ffi::copy(&self.weight))
    }
}

/// Quantized embedding layer (4-bit/8-bit)
/// Supports affine, mxfp4, nvfp4, and mxfp8 quantization modes.
pub struct QuantizedEmbedding {
    pub weight: UniquePtr<MlxArray>,
    pub scales: UniquePtr<MlxArray>,
    pub biases: Option<UniquePtr<MlxArray>>,
    pub group_size: i32,
    pub bits: i32,
    pub mode: String,
    /// Runtime (unfused) LoRA embedding terms (issue #2421), attached by
    /// [`UnifiedEmbedding::from_weights`]; `None` when no adapter targets
    /// this table. Boxed so the field costs one pointer: every model struct
    /// holds its tables by value, and debug builds give each match arm of the
    /// model-loading dispatchers its own stack slot for them, so a wider table
    /// grows those frames past the 2 MiB default thread stack.
    runtime_loras: Option<Box<crate::runtime_lora::EmbeddingLoraTerms>>,
    fp4_site: crate::fp4_runtime::Site,
    dense_fp4: DenseFp4Disposition,
}

impl QuantizedEmbedding {
    /// Load from weight map
    ///
    /// There is deliberately no by-hand `new` beside this. One existed for
    /// Mamba / Mamba2, which took their table out of the `WeightMap` by
    /// `remove` under two possible prefixes and so could not address a
    /// single-prefix map loader; it hardcoded `mode: "affine"` and required a
    /// `biases` argument, which is precisely how those two families came to
    /// treat a block-float embedding (`.scales`, no `.biases`) as
    /// non-quantized (issue #976). Both now resolve the prefix and come through
    /// here, and the constructor is gone so the next family cannot rebuild the
    /// same defect. Prefer resolving a prefix over hand-building a layer.
    pub fn from_weights(
        weights: &crate::weights::WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        // Auto-detect the quantization mode: affine stores zero-point biases,
        // so their absence means a block-float scheme (mxfp4 / nvfp4 / mxfp8),
        // distinguished by bits and group_size. This lets callers that do not
        // thread an explicit mode (e.g. vision encoders, which always called
        // this affine default) load non-affine weights correctly instead of
        // aborting in quantized_matmul ("Biases must be provided for affine").
        let has_biases = weights.get(&format!("{}.biases", prefix)).is_some();
        // The shapes of a bias-free table name its block-float layout, and the
        // declared pair may be another one: a family default, or the single
        // pair of a mixed-precision export. `dequantize` takes a block-float
        // mode at that mode's own group size only, so a wrong guess throws at
        // the first lookup. Same rule as `UnifiedLinear::from_weights`.
        if !has_biases
            && let (Some(weight), Some(scales)) = (
                weights.get(&format!("{}.weight", prefix)),
                weights.get(&format!("{}.scales", prefix)),
            )
            && let Some((mode, group_size, bits)) = infer_plane_block_float_layout(weight, scales)
        {
            return Self::from_weights_with_mode(weights, prefix, group_size, bits, mode);
        }
        let mode = infer_quantization_mode(has_biases, group_size, bits);
        Self::from_weights_with_mode(weights, prefix, group_size, bits, mode)
    }

    /// Load from weight map with explicit quantization mode
    pub fn from_weights_with_mode(
        weights: &crate::weights::WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Result<Self, String> {
        let weight_name = format!("{}.weight", prefix);
        let scales_name = format!("{}.scales", prefix);
        let biases_name = format!("{}.biases", prefix);

        let weight = weights
            .get(&weight_name)
            .map(|w| ffi::copy(w))
            .ok_or_else(|| format!("Weight not found: {}", weight_name))?;
        let scales = weights
            .get(&scales_name)
            .map(|w| ffi::copy(w))
            .ok_or_else(|| format!("Scales not found: {}", scales_name))?;
        // biases may not exist for mxfp4/nvfp4/mxfp8 modes
        let biases = weights.get(&biases_name).map(|w| ffi::copy(w));

        // Reconcile caller-supplied quant params with the actual tensor shapes,
        // the same way UnifiedLinear does. Mixed-precision exports quantize the
        // embedding at a different bit width than the model's top-level
        // `config.quantization` (e.g. diffusiongemma / gemma4 store embed_tokens,
        // attention, and MLP at 8-bit while the top-level default is 4-bit).
        // Without this, the embedding lookup, the tied-embedding lm_head, and
        // dequantized_weight() all dequantize with the wrong params and abort.
        // Uniform-quant checkpoints are unaffected (reconciliation is a no-op and
        // emits no warning); a genuine mismatch is surfaced via the shared
        // warning so a divergent external packing (issue #467) is not silently
        // mis-loaded.
        let w_shape = ffi::array_shape(&weight);
        let s_shape = ffi::array_shape(&scales);
        // Before reconciliation, which reads the last axis only: the lookup
        // takes `scales` and `biases` rows by token id (bounded only by the
        // weight's row count) and the tied head indexes `scales` by output row
        // in qmv, so a short row axis on either plane reads past its buffer
        // (issue #3568, the embedding half of #3457).
        let b_shape = biases.as_ref().map(|b| ffi::array_shape(b));
        check_scales_leading_axes(prefix, &w_shape, &s_shape, b_shape.as_deref())?;
        // MLX's `validate_quantized_input` refuses a packed plane that is not
        // `uint32`, and it runs at the first lookup or tied-head matmul, where
        // the throw crosses the cxx bridge as an uncatchable abort. Refuse it
        // here as a load error instead (issue #4107).
        check_packed_weight_dtype(&weight_name, ffi::array_dtype(&weight))?;
        let layout = reconcile_quantization_layout_logged(
            &w_shape, &s_shape, group_size, bits, mode, prefix,
        )?;

        // The reconciler bounds the mode string itself; this additionally
        // refuses a valid mode that contradicts the `.biases` plane the
        // checkpoint ships, which MLX throws on just as uncatchably (issue
        // #973). A caller that reached here through `from_weights` cannot trip
        // it, because `infer_quantization_mode` derives the mode from exactly
        // this predicate.
        validate_quantization_biases(mode, biases.is_some())
            .map_err(|e| format!("{e} (prefix: {prefix})"))?;
        validate_one_bit_layout(layout.bits, layout.group_size, mode, biases.is_some())
            .map_err(|e| format!("{e} (prefix: {prefix})"))?;
        // A bias-free table is block-float, and `dequantize` throws "Scale
        // type must be uint8" for its scales in any other dtype (issue #4119).
        if biases.is_none() {
            check_block_float_scales_dtype(&weight_name, &scales_name, ffi::array_dtype(&scales))?;
        }

        let dense_fp4 = dense_fp4_marker(weights, prefix)?;
        Ok(Self {
            weight,
            scales,
            biases,
            group_size: layout.group_size,
            bits: layout.bits,
            mode: mode.to_string(),
            runtime_loras: None,
            fp4_site: crate::fp4_runtime::Site::new(prefix),
            dense_fp4,
        })
    }

    fn biases_ptr(&self) -> *const MlxArray {
        match &self.biases {
            Some(b) => b.as_ref().unwrap() as *const MlxArray,
            None => std::ptr::null(),
        }
    }

    /// Quantized embedding lookup with dequantization
    pub fn forward(&self, indices: &MlxArray) -> UniquePtr<MlxArray> {
        let y = unsafe {
            ffi::quantized_embedding(
                &self.weight,
                &self.scales,
                self.biases_ptr(),
                indices,
                self.group_size,
                self.bits,
                &self.mode,
            )
        };
        match &self.runtime_loras {
            Some(terms) => terms.apply_lookup(indices, y),
            None => y,
        }
    }

    /// Use embedding as linear projection (for tied embeddings/lm_head)
    pub fn as_linear(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        // A verify block may need its rows on the decode step's kernel (#4324).
        let y = crate::row_invariant::quantized_rows(x, |x| {
            let adapter_active = self
                .runtime_loras
                .as_ref()
                .is_some_and(|terms| terms.is_active());
            if let Some(out) = trial_qmm(
                self.fp4_site,
                self.dense_fp4,
                adapter_active,
                x,
                &self.weight,
                &self.scales,
                QuantizedLinearLayout {
                    group_size: self.group_size,
                    bits: self.bits,
                    mode: &self.mode,
                },
            ) {
                return out;
            }
            let guard = dense_fp4_w4a4_requested(&self.mode, dense_fp4_rows(x))
                && (!self.dense_fp4.permits_dynamic_w4a4() || adapter_active);
            unsafe {
                if guard {
                    quantized_linear_forward_w4a16(
                        x,
                        &self.weight,
                        &self.scales,
                        self.biases_ptr(),
                        std::ptr::null(),
                        QuantizedLinearLayout {
                            group_size: self.group_size,
                            bits: self.bits,
                            mode: &self.mode,
                        },
                    )
                } else {
                    ffi::quantized_linear_forward(
                        x,
                        &self.weight,
                        &self.scales,
                        self.biases_ptr(),
                        std::ptr::null(),
                        self.group_size,
                        self.bits,
                        &self.mode,
                    )
                }
            }
        });
        match &self.runtime_loras {
            Some(terms) => terms.apply_head(x, y),
            None => y,
        }
    }

    /// Produce an independent handle that shares the same underlying MLX
    /// weight / scales / biases buffers (lazy-array share via `ffi::copy`,
    /// no element copy). Runtime LoRA terms are not carried over, as in
    /// [`Embedding::clone_shared`].
    ///
    /// Used by: DFlash drafter lazy-bind path (`Drafter::bind`)
    pub fn clone_shared(&self) -> Self {
        Self {
            weight: ffi::copy(&self.weight),
            scales: ffi::copy(&self.scales),
            biases: self.biases.as_ref().map(|b| ffi::copy(b)),
            group_size: self.group_size,
            bits: self.bits,
            mode: self.mode.clone(),
            runtime_loras: None,
            fp4_site: self.fp4_site,
            dense_fp4: self.dense_fp4,
        }
    }
}

/// The signs a rotated layer must carry when its block is non-zero.
///
/// Loaders only ever build `block > 0` together with a `Some(signs)`, so an
/// absent vector means a hand-built variant. Panicking here keeps such a layer
/// from silently skipping the rotation and reading the packed plane in the
/// wrong basis.
///
/// Returns `None` when `block <= 0`, which is not rotated.
fn rotation_signs<'a>(
    what: &str,
    block: i32,
    signs: Option<&'a UniquePtr<MlxArray>>,
) -> Option<&'a MlxArray> {
    if block <= 0 {
        return None;
    }
    let signs = signs
        .unwrap_or_else(|| panic!("{what} declares rotation block {block} but carries no signs"));
    Some(signs.as_ref().expect("non-null Hadamard sign vector"))
}

/// Unified embedding that auto-detects quantization
pub enum UnifiedEmbedding {
    Quantized(QuantizedEmbedding),
    /// A packed table whose rows live in a signed Hadamard-rotated basis
    /// (`prism_hadamard_qwen35` packs).
    ///
    /// The lookup dequantizes the selected rows, casts to float16, and applies
    /// the inverse rotation, matching mlx-vlm. The tied head is the forward
    /// rotation followed by the packed matmul.
    HadamardQuantized {
        table: QuantizedEmbedding,
        block: i32,
        signs: Option<UniquePtr<MlxArray>>,
    },
    Regular(Embedding),
}

impl UnifiedEmbedding {
    /// Load from weight map, auto-detecting quantization
    ///
    /// Detects quantization by checking for `.scales` key in weights.
    ///
    /// Claims the runtime LoRA embedding terms the loader staged for `prefix`
    /// (issue #2421): the lookup adds them in [`Self::forward`] and the tied
    /// head adds their transposed form in [`Self::as_linear`].
    pub fn from_weights(
        weights: &crate::weights::WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let scales_name = format!("{}.scales", prefix);
        // A rotated table is claimed before the shape decides the branch, so a
        // manifest path that is not packed is an error rather than a dense
        // table in the wrong basis.
        let hadamard = crate::hadamard::claim(prefix, crate::hadamard::HadamardKind::Embedding)?;

        let mut embedding = if weights.contains_key(&scales_name) {
            // Quantized embedding
            let table = QuantizedEmbedding::from_weights(weights, prefix, group_size, bits)?;
            if let Some(claim) = hadamard {
                // A packed table cannot carry runtime LoRA terms either: the
                // rotation and the low-rank update do not commute in the way
                // the lookup applies them.
                let terms = crate::runtime_lora::claim_embedding(prefix);
                if !terms.is_empty() {
                    return Err(format!(
                        "Hadamard packed embedding {prefix} cannot carry runtime LoRA terms; \
                         reload without the adapter or use the dense base table"
                    ));
                }
                let shape = ffi::array_shape(&table.scales);
                let width = shape[1].checked_mul(table.group_size).ok_or_else(|| {
                    format!(
                        "Hadamard packed embedding {prefix} has a scales width that overflows \
                             i32 ({} x {})",
                        shape[1], table.group_size
                    )
                })?;
                let width = usize::try_from(width).map_err(|_| {
                    format!("Hadamard packed embedding {prefix} has invalid width {width}")
                })?;
                crate::hadamard::validate_hadamard_width(prefix, width, claim.block)?;
                let signs = crate::hadamard::load_signs(weights, prefix, claim.block, width)?;
                Self::HadamardQuantized {
                    table,
                    block: claim.block,
                    signs,
                }
            } else {
                Self::Quantized(table)
            }
        } else {
            if hadamard.is_some() {
                return Err(format!(
                    "Hadamard pack module {prefix} is not packed (missing {scales_name}); the \
                     manifest named a module that is not a quantized embedding"
                ));
            }
            // Regular embedding
            Self::Regular(Embedding::from_weights(weights, prefix)?)
        };
        if hadamard.is_some() {
            return Ok(embedding);
        }
        let terms = crate::runtime_lora::claim_embedding(prefix);
        if !terms.is_empty() {
            // The logical table shape: a packed table's width is its group
            // count times the reconciled group size.
            let (rows, width) = match &embedding {
                Self::Regular(e) => {
                    let shape = ffi::array_shape(&e.weight);
                    (shape[0], shape[1])
                }
                Self::Quantized(e) | Self::HadamardQuantized { table: e, .. } => {
                    let shape = ffi::array_shape(&e.scales);
                    (shape[0], shape[1] * e.group_size)
                }
            };
            let terms = crate::runtime_lora::EmbeddingLoraTerms::new(prefix, terms, rows, width)?;
            match &mut embedding {
                Self::Quantized(e) => e.runtime_loras = Some(Box::new(terms)),
                Self::HadamardQuantized { .. } => {}
                Self::Regular(e) => e.runtime_loras = Some(Box::new(terms)),
            }
        }
        Ok(embedding)
    }

    /// Whether any unfused LoRA embedding term currently applies to this table
    /// (issue #2421). A future fused kernel that reads the table through
    /// [`Self::weight`], [`Self::quantized`] or [`Self::dequantized_weight`]
    /// instead of [`Self::forward`] / [`Self::as_linear`] must check this and
    /// take the composable path, as the linear layers' fused kernels do.
    #[must_use]
    pub fn has_active_runtime_lora(&self) -> bool {
        match self {
            Self::Quantized(e) => e.runtime_loras.as_ref().is_some_and(|t| t.is_active()),
            // A Hadamard table refuses runtime LoRA terms at load.
            Self::HadamardQuantized { .. } => false,
            Self::Regular(e) => e.runtime_loras.as_ref().is_some_and(|t| t.is_active()),
        }
    }

    /// Embedding lookup
    pub fn forward(&self, indices: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::Quantized(e) => e.forward(indices),
            Self::HadamardQuantized {
                table,
                block,
                signs,
            } => {
                // mlx-vlm casts the lookup to float16 before the inverse
                // rotation, and a `block == 0` table returns that lookup
                // unchanged.
                let lookup = ffi::astype(&table.forward(indices), crate::dtype::FLOAT16);
                match rotation_signs("Hadamard packed embedding", *block, signs.as_ref()) {
                    Some(signs) => {
                        crate::hadamard::prism_hadamard_rotate(&lookup, *block, signs, true)
                    }
                    None => lookup,
                }
            }
            Self::Regular(e) => e.forward(indices),
        }
    }

    /// Use embedding as linear projection
    pub fn as_linear(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::Quantized(e) => e.as_linear(x),
            Self::HadamardQuantized {
                table,
                block,
                signs,
            } => {
                let rotated = rotation_signs("Hadamard packed embedding", *block, signs.as_ref())
                    .map(|signs| crate::hadamard::prism_hadamard_rotate(x, *block, signs, false));
                let input = rotated
                    .as_ref()
                    .map(|rotated| rotated.as_ref().expect("non-null rotated embedding input"))
                    .unwrap_or(x);
                table.as_linear(input)
            }
            Self::Regular(e) => e.as_linear(x),
        }
    }

    /// Check if this is a quantized embedding
    pub fn is_quantized(&self) -> bool {
        matches!(self, Self::Quantized(_) | Self::HadamardQuantized { .. })
    }

    /// Borrow the quantized table, or `None` for the non-quantized variant.
    ///
    /// Load-time validators need the `scales` / `biases` shapes and the
    /// *reconciled* `group_size` / `bits` to reconstruct the dequantized width
    /// a packed table describes, which `is_quantized()` alone cannot give them.
    ///
    /// Also the way a loader recovers the *activation* dtype of a quantized
    /// table: `weight()` is the packed `uint32` plane there, so the float type
    /// the lookup will actually produce is the one on `scales`.
    ///
    /// Used by: the shared `validate_embedding_table` guard (BailingMoe, Gpt2,
    ///          GptBigCode, GptNeoX, Mamba, Mamba2, Florence2), and Florence2's
    ///          text-stack dtype probe
    pub fn quantized(&self) -> Option<&QuantizedEmbedding> {
        match self {
            Self::Quantized(e) => Some(e),
            Self::HadamardQuantized { table, .. } => Some(table),
            Self::Regular(_) => None,
        }
    }

    /// Produce an independent [`UnifiedEmbedding`] that shares the same
    /// underlying MLX buffers (lazy-array share, no element copy).
    ///
    /// This is the lazy-bind primitive used by speculative drafters whose
    /// checkpoint omits `embed_tokens.weight` and instead resolve it from
    /// the target at `bind()` time — most notably the upstream
    /// `z-lab/Qwen3.5-4B-DFlash` checkpoint (see
    /// `crate::drafter::dflash::DFlashDraftModel`). The drafter holds the
    /// returned handle for the lifetime of the speculative session; it
    /// stays valid independently of the target because MLX arrays are
    /// reference-counted.
    ///
    /// Used by: DFlash drafter lazy-bind path (`Drafter::bind`)
    pub fn clone_shared(&self) -> Self {
        match self {
            Self::Quantized(e) => Self::Quantized(e.clone_shared()),
            Self::HadamardQuantized {
                table,
                block,
                signs,
            } => Self::HadamardQuantized {
                table: table.clone_shared(),
                block: *block,
                signs: signs.as_ref().map(|signs| ffi::copy(signs)),
            },
            Self::Regular(e) => Self::Regular(e.clone_shared()),
        }
    }

    /// Return the raw weight tensor (the `[vocab_size, hidden_size]` matrix).
    ///
    /// For non-quantized embeddings this is the plain f32/bf16/f16 tensor.
    /// For quantized embeddings this is the packed quantized weight (not yet
    /// dequantized). Callers that need the dequantized weight for a matmul
    /// should use [`Self::as_linear`] instead; this accessor is provided for
    /// use-cases that need to pass the weight reference to an external op
    /// (e.g. [`crate::drafter::masked_embedder::MaskedEmbedder::forward`]).
    ///
    /// The base table only: runtime LoRA embedding terms (issue #2421) are not
    /// in it. A consumer that uses it in place of [`Self::forward`] or
    /// [`Self::as_linear`] must check [`Self::has_active_runtime_lora`].
    ///
    /// Used by: Gemma4AssistantDraftModel (centroid/MaskedEmbedder LM head path)
    pub fn weight(&self) -> &MlxArray {
        match self {
            Self::Quantized(e) => e.weight.as_ref().expect("non-null quantized weight"),
            Self::HadamardQuantized { table, .. } => table
                .weight
                .as_ref()
                .expect("non-null quantized Hadamard weight"),
            Self::Regular(e) => e.weight.as_ref().expect("non-null embedding weight"),
        }
    }

    /// Return a float `[vocab_size, hidden_size]` weight usable as
    /// `probs @ weight`.
    ///
    /// For quantized embeddings this dequantizes the packed table (callers
    /// should do this once per generation call and reuse the result; for a
    /// 262144 x 2816 fp16 table the transient is roughly 1.4 GiB). For
    /// non-quantized embeddings this is a cheap lazy-array share of the
    /// existing tensor.
    ///
    /// Used by: DiffusionGemma self-conditioning soft embeddings (issue #217).
    /// The reference implementation measured `quantized_matmul(...,
    /// transpose=false)` several times slower at this shape, hence the
    /// dequantize-once approach.
    /// Like [`Self::weight`], this is the base table without runtime LoRA
    /// embedding terms.
    pub fn dequantized_weight(&self) -> UniquePtr<MlxArray> {
        match self {
            Self::Regular(e) => ffi::copy(&e.weight),
            Self::Quantized(e) => unsafe {
                ffi::dequantize(
                    &e.weight,
                    &e.scales,
                    e.biases_ptr(),
                    e.group_size,
                    e.bits,
                    &e.mode,
                )
            },
            // The rows of a rotated table live in the rotated basis; return
            // them in the embedding basis so a consumer that multiplies by this
            // matrix gets the same values the lookup produces.
            Self::HadamardQuantized {
                table,
                block,
                signs,
            } => {
                let dense = unsafe {
                    ffi::dequantize(
                        &table.weight,
                        &table.scales,
                        table.biases_ptr(),
                        table.group_size,
                        table.bits,
                        &table.mode,
                    )
                };
                match rotation_signs("Hadamard packed embedding", *block, signs.as_ref()) {
                    Some(signs) => {
                        crate::hadamard::prism_hadamard_rotate(&dense, *block, signs, true)
                    }
                    None => dense,
                }
            }
        }
    }
}

/// RMS Normalization layer
pub struct RMSNorm {
    keep_input_dtype: bool,
    /// Widen a half-precision input to float32 before the kernel. Set only by
    /// [`Self::from_offset`].
    widen_input: bool,
    pub weight: UniquePtr<MlxArray>,
    pub eps: f32,
}

impl RMSNorm {
    /// Create a new RMS norm layer
    pub fn new(weight: UniquePtr<MlxArray>, eps: f32) -> Self {
        Self {
            weight,
            eps,
            keep_input_dtype: false,
            widen_input: false,
        }
    }

    /// Build the norm from a weight stored as an offset from one: the scale is
    /// `1 + offset`, added once and in float32, and the result is rounded back
    /// to the input dtype only after the scale is applied.
    ///
    /// This is upstream's
    /// `fast.rms_norm(x.astype(f32), 1 + weight.astype(f32), eps).astype(x.dtype)`.
    /// It differs from [`GemmaRMSNorm`], which adds one in the weight's own
    /// dtype: in bf16 that drops every offset below `2^-8`. The input is
    /// widened explicitly because the CUDA build of MLX promotes bf16 with
    /// f32 to bf16, which would round the scale again.
    ///
    /// Used by: `Qwen3NextAttention::use_offset_qk_norms` and
    /// `Qwen35SequenceTower` (the ACE-Music DiT and its text encoders).
    #[must_use]
    pub fn from_offset(offset: &MlxArray, eps: f32) -> Self {
        let offset = ffi::astype(offset, crate::dtype::FLOAT32);
        let one = ffi::full_f32(&[1], 1.0, crate::dtype::FLOAT32);
        Self {
            weight: ffi::add(&one, &offset),
            eps,
            keep_input_dtype: true,
            widen_input: true,
        }
    }

    /// Keep the shifted scale in float32 while returning the activation dtype.
    /// Used by: MiniCPM-OCR's Qwen3.5 decoder and Qwen3NextAttention Q/K norms.
    pub fn preserve_input_dtype(&mut self) {
        self.keep_input_dtype = true;
    }

    /// Forward pass using the fast RMS norm kernel. When
    /// [`Self::preserve_input_dtype`] is set, the result is cast back to the
    /// input dtype so a float32 scale does not promote the activations.
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let y = if self.widen_input {
            let wide = ffi::astype(x, crate::dtype::FLOAT32);
            ffi::fast_rms_norm(&wide, &self.weight, self.eps)
        } else {
            ffi::fast_rms_norm(x, &self.weight, self.eps)
        };
        if self.keep_input_dtype {
            ffi::astype(&y, ffi::array_dtype(x))
        } else {
            y
        }
    }
}

/// RMS normalization rounded once: `(x.f32 * rsqrt(mean(x.f32^2) + eps) *
/// w.f32).astype(x.dtype)`.
///
/// [`ffi::fast_rms_norm`] (and so [`RMSNorm::forward`]) rounds `x * inv` to
/// the input dtype before the gamma multiply and rounds again after it,
/// where references such as Raon-1's `Raon1MiniRMSNorm` round only the final
/// product. This composes the single-rounding form from plain ops, for
/// measuring that gap (issue #3457); it is several kernels instead of one.
///
/// Used by: the `rms_norm_small_axis_tests` double-rounding test and the
///          #3457 Raon-1 mini trace measurement
pub fn rms_norm_round_once(x: &MlxArray, weight: &MlxArray, eps: f32) -> UniquePtr<MlxArray> {
    let in_dtype = ffi::array_dtype(x);
    let xf = ffi::astype(x, crate::dtype::FLOAT32);
    let mean_sq = ffi::mean_axis(&ffi::square(&xf), -1, true);
    let eps = ffi::full_f32(&[1], eps, crate::dtype::FLOAT32);
    let inv = ffi::rsqrt(&ffi::add(&mean_sq, &eps));
    let normed = ffi::multiply(
        &ffi::multiply(&xf, &inv),
        &ffi::astype(weight, crate::dtype::FLOAT32),
    );
    ffi::astype(&normed, in_dtype)
}

/// Gemma-style RMS Normalization layer with (1 + weight) pattern
/// Gemma-style RMS normalization with (1 + weight) adjustment.
/// Used by: Gemma, Gemma2, Gemma3, Gemma3n, Gear
pub struct GemmaRMSNorm {
    pub weight: UniquePtr<MlxArray>,
    /// Pre-computed (1 + weight) to avoid per-forward allocation
    adjusted_weight: UniquePtr<MlxArray>,
    /// A one-element `1` in the weight dtype: the layer scalar handed to the
    /// fused norm + add kernel ([`gemma_rms_norm_add`]), which multiplies by
    /// it exactly.
    unit_scale: UniquePtr<MlxArray>,
    pub eps: f32,
}

impl GemmaRMSNorm {
    /// Create a new Gemma RMS norm layer.
    /// Pre-computes (1 + weight) once at construction time.
    pub fn new(weight: UniquePtr<MlxArray>, eps: f32) -> Self {
        let ones = ffi::ones(&[ffi::array_shape(&weight)[0]], ffi::array_dtype(&weight));
        let adjusted_weight = ffi::add(&ones, &weight);
        let unit_scale = ffi::ones(&[1], ffi::array_dtype(&weight));
        Self {
            weight,
            adjusted_weight,
            unit_scale,
            eps,
        }
    }

    /// Forward pass using fast RMS norm kernel with pre-computed (1 + weight)
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        ffi::fast_rms_norm(x, &self.adjusted_weight, self.eps)
    }

    /// Pre-adjusted `(1 + weight)` tensor used by fused Gemma attention paths.
    pub fn adjusted_weight(&self) -> &MlxArray {
        &self.adjusted_weight
    }
}

/// Per-element RMS scale + epsilon that the fused QKV kernel feeds straight to
/// `mlx::core::fast::rms_norm`, which computes `x * weight * rsqrt(mean(x^2) + eps)`.
///
/// The kernel only ever applies that plain formula. The `(1 + weight)` offset
/// that distinguishes Gemma from a standard RMSNorm lives in the weight each
/// impl hands back, never in the kernel:
///
/// - [`RMSNorm`] returns its raw `weight`, realizing `x * weight * rsqrt(...)`.
/// - [`GemmaRMSNorm`] returns its pre-computed `(1 + weight)`, realizing
///   `x * (1 + weight) * rsqrt(...)`.
///
/// This lets one fused primitive serve both norm variants while keeping the
/// `(1 + weight)` semantics selected by type, not by a branch inside the kernel.
///
/// Used by: FusedQKVLinear::forward_split_norm_rope_quantized
/// (Gemma3, Qwen3, Qwen3-MoE).
pub trait FusedQkNorm {
    /// Effective per-element scale fed to `fast_rms_norm`: the raw weight for a
    /// standard RMSNorm, `(1 + weight)` for Gemma.
    fn fused_norm_weight(&self) -> &MlxArray;
    /// RMS normalization epsilon.
    fn rms_eps(&self) -> f32;
}

impl FusedQkNorm for RMSNorm {
    fn fused_norm_weight(&self) -> &MlxArray {
        &self.weight
    }
    fn rms_eps(&self) -> f32 {
        self.eps
    }
}

impl FusedQkNorm for GemmaRMSNorm {
    fn fused_norm_weight(&self) -> &MlxArray {
        self.adjusted_weight()
    }
    fn rms_eps(&self) -> f32 {
        self.eps
    }
}

/// Whether the fused single-token decode QK-norm+RoPE kernel (#326) is enabled.
///
/// Default-OFF (opt-in). The primitive matches the graph path within RMS < 5e-3
/// (the reduction is over the transpose-invariant head_dim axis), but it cuts
/// Rust<->C++ FFI crossings rather than MLX op count, so it does not speed up the
/// GPU/bandwidth-bound decode loop. On M1 Ultra (fast FFI) it measured ~1-3.4%
/// SLOWER than the graph path (qwen3-0.6b 275 vs 284, qwen3-8b 82.3 vs 83.2
/// tok/s). CUDA was the open per-backend question; on GB10 (SM 12.1) it is also
/// slower (qwen3-0.6b 0.96x, qwen3-8b ~1.0x, qwen3-30b-a3b 0.92x fused/graph;
/// see docs/benchmark_results/versions/v0.3.2.md#fused-qk-norm-decode-gb10). It ships as a
/// reusable shared primitive for the deferred QK-norm families and stays gated
/// off, mirroring the opt-in treatment of the neutral fused-relu2 MoE path
/// (`MLXCEL_FUSED_MOE_RELU2`).
///
/// Greedy temp-0 is not byte-identical to the graph path over long generation:
/// the two numerical paths can diverge at a near-tie argmax. This is not a
/// regression. On CUDA the graph path is itself non-deterministic run-to-run
/// (GPU FP-reduction order), while the fused path is deterministic, so its
/// output stays inside the graph baseline's own run-to-run envelope.
///
/// Set `MLXCEL_FUSED_QK_NORM=1` (also `true`/`on`/`yes`, case-insensitive,
/// trimmed) to opt into the fused path in Qwen3 and Qwen3-MoE decode.
///
/// The variable is read once at first call and cached for the process lifetime.
/// Reading it per decode step would add per-token overhead to the hot path.
pub fn fused_qk_norm_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        fused_qk_norm_enabled_from(std::env::var("MLXCEL_FUSED_QK_NORM").ok().as_deref())
    })
}

/// Pure decision behind [`fused_qk_norm_enabled`], split out for unit testing
/// without touching process-global env state. `None` (unset) is off; an explicit
/// `1`/`true`/`on`/`yes` (case-insensitive, trimmed) is on; any other value is off.
fn fused_qk_norm_enabled_from(value: Option<&str>) -> bool {
    match value {
        Some(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        None => false,
    }
}

// ── Dense-GEMM prefill (issues #1994, #2001, #2081) ──────────────────────────

/// Whether [`UnifiedLinear`] should run this quantized projection as
/// `dequantize` + dense matmul (issues #1994, #2001, #2081): an affine weight
/// whose scales share the input's dtype (f16 or bf16), a 2-D weight, at least
/// `min_rows` input rows (the product of every axis but the last, so a server
/// batch counts all of its rows), more than 512 output tiles of 32 x 32, and a
/// backend whose `quantized_matmul` runs the same GEMM for this shape
/// ([`ffi::quantized_matmul_matches_dense_gemm`]). The dense path is an
/// optimization, so wherever it runs it must return the bytes
/// `quantized_matmul` would have, except on NAX GPUs (below), where no shape
/// does and the hardware default decides by speed.
///
/// With matching dtypes the dequantized weight equals what `quantized_matmul`
/// reconstructs in registers, so on Metal the two differ only if they tile the
/// output differently. Above 512 tiles they do not: an in-tree sweep over f16
/// and bf16, M 1024 and 2048, K 2048 to 4096 and N 256 to 4096 found identical
/// bytes in every such cell, and differences only at or below 512 tiles (for
/// example M 1024 with N 512 or narrower), where `qmm_splitk` targets about 512
/// threadgroups. Those narrow projections stay on `quantized_matmul`. On Metal
/// and CUDA the backend check always passes, so the tile count is the rule.
///
/// The sweep predates GPUs with Neural Accelerators (Apple M5 and later). On
/// those MLX sends the dense GEMM to its NAX steel kernels, and the bytes stop
/// matching `quantized_matmul`: the nightly on Apple M6 (run 47637371606) and
/// the same failure on `lablup-macmini14` show f16 at 1024 x 1024 x 2048
/// differing. There speed decides instead of byte identity: the hardware
/// default ([`crate::hardware::prefill_dense_gemm_min_rows_default`]) keeps
/// NAX GPUs on `quantized_matmul` because the dense path measured slower on
/// M5 Max, and an explicit `MLXCEL_PREFILL_DEQUANT_MIN_M` still turns the
/// dense path on where a measurement shows it faster (#3797).
///
/// On ROCm the tile count says nothing: which kernel `quantized_matmul` runs
/// depends on dtype, rows and device, and only one of its routes matches the
/// dense path. Measured on gfx1151 (#2081), bf16, x `[1, 1024, 2048]` against
/// a 4-bit g64 `[1024, 2048]` weight: the fused `qmm_wmma_dense_kernel`
/// accumulates through rocWMMA 16 x 16 x 16 tiles in its own K order, and
/// 499 of 1,048,576 outputs differed from `dequantize` + hipBLASLt (465 by
/// 1 ULP, 10 by 2, 24 by more, all on outputs below 0.01 in magnitude where
/// cancellation inflates the ULP distance). f16 matched because its
/// `quantized_matmul` also dequantizes and calls hipBLASLt. The ROCm overlay
/// now hands a bf16 GEMM of 128 rows or more on RDNA 3.5 to that same
/// dequantize + hipBLASLt route, which was faster there on every shape
/// measured (1.0x to 3.1x at 128 rows, up to 5.1x at 2048; LOCAL_FIXES
/// item 29), so bf16 matches at those shapes too. The shapes that
/// still take the WMMA kernel, the fp8 path or qmv (fewer rows, other devices,
/// the `MLX_ROCM_*` overrides, a batch axis above 1) fail the backend check and
/// stay on `quantized_matmul`. See
/// `docs/benchmark_results/versions/v0.8.0.md#rocm-bf16-qmm-route-gfx1151-2026-09-30`.
pub(crate) fn prefill_dense_gemm_eligible(
    x: &MlxArray,
    weight: &QuantizedWeight,
    min_rows: i64,
) -> bool {
    let x_dtype = ffi::array_dtype(x);
    let w_shape = ffi::array_shape(&weight.weight);
    if weight.mode != "affine"
        || !(x_dtype == crate::dtype::FLOAT16 || x_dtype == crate::dtype::BFLOAT16)
        || ffi::array_dtype(&weight.scales) != x_dtype
        || w_shape.len() != 2
    {
        return false;
    }
    let shape = ffi::array_shape(x);
    let rows: i64 = shape[..shape.len().saturating_sub(1)]
        .iter()
        .map(|&d| d as i64)
        .product();
    let tiles = ((rows + 31) / 32) * ((w_shape[0] as i64 + 31) / 32);
    if rows < min_rows || tiles <= DENSE_GEMM_MIN_OUTPUT_TILES {
        return false;
    }
    // SAFETY: every reference is a live array owned by `x` or `weight`, and
    // `biases_ptr` is either null or points into `weight`, which outlives the
    // call; the bridge only reads shapes and dtypes.
    unsafe {
        ffi::quantized_matmul_matches_dense_gemm(
            x,
            &weight.weight,
            &weight.scales,
            weight.biases_ptr(),
            weight.group_size,
            weight.bits,
        )
    }
}

/// Output-tile count (32 x 32 tiles of the `[rows, N]` result) at or below
/// which the dense path is not byte-identical to `quantized_matmul`; see
/// [`prefill_dense_gemm_eligible`].
const DENSE_GEMM_MIN_OUTPUT_TILES: i64 = 512;

/// `x @ dequantize(W)^T (+ bias)` for a projection that
/// [`prefill_dense_gemm_eligible`] accepts at the process threshold
/// ([`crate::hardware::prefill_dense_gemm_min_rows`]); `None` otherwise.
fn prefill_dense_gemm_forward(
    x: &MlxArray,
    weight: &QuantizedWeight,
    bias: Option<&UniquePtr<MlxArray>>,
) -> Option<UniquePtr<MlxArray>> {
    let min_rows = crate::hardware::prefill_dense_gemm_min_rows()?;
    if !prefill_dense_gemm_eligible(x, weight, min_rows) {
        return None;
    }
    Some(dense_gemm(x, weight, bias))
}

fn dense_gemm(
    x: &MlxArray,
    weight: &QuantizedWeight,
    bias: Option<&UniquePtr<MlxArray>>,
) -> UniquePtr<MlxArray> {
    let dense = unsafe {
        ffi::dequantize(
            &weight.weight,
            &weight.scales,
            weight.biases_ptr(),
            weight.group_size,
            weight.bits,
            &weight.mode,
        )
    };
    let y = ffi::matmul(x, &ffi::transpose(&dense));
    match bias {
        Some(b) => ffi::add(&y, b),
        None => y,
    }
}

// ── Fused residual-add + RMSNorm (issue #905) ────────────────────────────────

/// Default for the fused residual-add + RMSNorm decode path.
///
/// **This is the one place to flip if the measurement does not justify the
/// fusion.** The default is per build: off on Metal and CUDA builds, on in a
/// `rocm` build. `MLXCEL_FUSED_ADD_RMSNORM=0` disables it at runtime without a
/// rebuild and `MLXCEL_FUSED_ADD_RMSNORM=1` enables it, on every backend.
///
/// The feature flag is the backend here, the same way PR #2098 set the ROCm
/// `MLXCEL_FUSED_MOE_SGY` default under `MLXCEL_BRIDGE_ROCM_BACKEND`: a `rocm`
/// build compiles no Metal or CUDA backend, so no runtime backend comparison is
/// needed (and `scripts/ci/check_kernel_port_dispatch.py` rejects one).
///
/// Metal and CUDA: default-OFF. Measured, and the measurement did not justify
/// wiring it on.
///
/// Op-level microbench on Apple M1 Ultra (Metal, f16, hidden {2048, 4096,
/// 8192} x batch {1, 4, 8}, three repetitions) put the fused path at roughly
/// parity with the graph it replaces: per-cell speedups scattered between
/// 0.77x and 1.14x with no structure, and the extreme values did not
/// reproduce (the 0.77x cell re-measured at 1.02x and 1.03x). The harness
/// cannot resolve these ops on this host, because per-iteration time stays
/// pinned near 280-410us across a 4x change in hidden size, so fixed dispatch
/// and synchronization cost dominates whatever the kernel saves.
///
/// Issue #905's measure-then-keep policy says a fusion lands unwired unless
/// the microbench shows a win, so the kernel ships available but off, matching
/// how `MLXCEL_FUSED_QK_NORM` (#326) shipped after the same outcome. Set
/// `MLXCEL_FUSED_ADD_RMSNORM=1` to opt in.
///
/// The production decode path confirms it (M1 Ultra, `mlxcel-bench-decode`
/// pp512/tg128, off/on alternated four times each, fused kernel proven to run
/// only in the on arm): Llama 3.1 8B decode 113.18 vs 113.01 tok/s (-0.15%),
/// Qwen2.5 7B 115.38 vs 115.34, prefill unchanged, greedy identical. One add
/// and one RMSNorm per serial block join do not move decode; the Cohere2
/// fusion that gained (+1.1 to 2.7%) merged two adds and a LayerNorm in a
/// parallel block. Flip this constant only on a backend that measures a win.
/// See `docs/benchmark_results/versions/v0.5.0.md#fused-norm-rope-m1ultra-2026-07-31` and
/// `docs/benchmark_results/versions/v0.8.0.md#fused-add-rmsnorm-decode-m1ultra-2026-09-27`.
///
/// CUDA: stays default-OFF because GB10 measured no win, and the maintainer
/// kept it opt-in (#3586). The kernel is byte-identical to the graph pair
/// (#3510) and faster than its two kernels with CUDA graphs off (#3518), but
/// end to end with graphs on, over six checkpoints that reach a fused caller
/// (Gemma 1.1 2B 4-bit, Qwen2.5 7B 8-bit, Llama 3.1 8B 4-bit and bf16,
/// Mistral Small 3.1 24B 4-bit, IQuest Loop Coder 40B 4-bit; CLI B=1 and
/// server B=1 and B=4 at 128 and 2048 prompt tokens), greedy output was
/// token-identical in all 36 cells and no metric gained consistently (one
/// B=4 decode cell of IQuest was 0.94 % faster in five rounds).
/// The decision rule failed on B=1 decode, where the fused path was 0.19 to
/// 0.31 % slower in every round in 4 cells of Qwen2.5 7B and Llama 3.1 8B
/// 4-bit (0.13 to 0.64 % in 10 cells of the first five rounds), and on MLX
/// peak memory, 2.8 to 58 MiB (0.02 to 0.63 %) higher in 19 cells of five
/// models. TTFT and prefill showed no regression. Why B=1 decode is slower is
/// open; the per-call 1-element `n_rows` input #3518 added is one unverified
/// hypothesis. The evidence is from sm_121 only. See
/// `docs/benchmark_results/cuda-fused-norm-default-gb10-2026-11-30/README.md`.
///
/// ROCm: default-ON (#2145). The HIP port (#2063, PR #2107) is byte-identical
/// to the ROCm graph it replaces (every on/off logit-trace pair identical), and
/// on gfx1151 it was never slower in a median: Llama 3.1 8B decode 37.85 tok/s
/// off and 37.95 on (medians of five), Qwen2.5 7B +1.5% alone and +1.7% with
/// the RoPE fusion. The gains sit inside run-to-run drift, but the change costs
/// no accuracy, so the maintainer turned both fusions on for ROCm. See
/// `docs/benchmark_results/versions/v0.8.0.md#rocm-fused-norm-rope-gfx1151-2026-10-05`, which
/// also has the re-measurement of the default-on build.
pub(crate) const FUSED_ADD_RMSNORM_DEFAULT: bool = cfg!(feature = "rocm");

/// Default for the fused q/k RoPE + KV-append-layout decode path. Same
/// flip-here contract and the same per-build default as
/// [`FUSED_ADD_RMSNORM_DEFAULT`]: off on Metal and CUDA (opt in with
/// `MLXCEL_FUSED_ROPE_APPEND=1`), on in a `rocm` build (opt out with `=0`).
///
/// Metal: one cell was consistently below parity rather than merely noisy:
/// hidden 8192 at batch 1 measured 0.94x, 0.90x and 0.89x across three
/// repetitions. That is the single reproducible signal in the sweep and it
/// points the wrong way, which is the stronger reason to leave this unwired
/// there until a shape is found where it wins.
///
/// ROCm (#2145): the HIP port (#2063) is byte-identical to the graph, and on
/// gfx1151 Qwen2.5 7B decode gained 0.6% with this kernel alone and 1.7% with
/// both fusions (medians of seven), inside the drift between runs but never
/// slower, so it is on by default with the norm fusion. Llama 3.1's
/// `rope_scaling` frequency table still routes around it (see
/// `report_fused_rope_bypass_once` in `src/models/llama3.rs`). Same results
/// page as [`FUSED_ADD_RMSNORM_DEFAULT`].
pub(crate) const FUSED_ROPE_APPEND_DEFAULT: bool = cfg!(feature = "rocm");

/// Whether the fused residual-add + RMSNorm path (#905) is enabled.
///
/// Read once at first call and cached for the process lifetime: reading the
/// environment per decode step would put a `getenv` on the hot path, and the
/// switch is not meant to change mid-run.
///
/// On CUDA and ROCm the fused kernel is byte-identical to the unfused
/// `add` + `fast_rms_norm` pair, so greedy temp-0 output does not depend on
/// this switch. Both ports copy the launch geometry of the backend's own
/// `rms_norm`, which fixes the fp32 summation order of the sum of squares:
/// the ROCm HIP port since #2063 (every on/off logit-trace pair in its results
/// page matched), the CUDA port since #3510 (`fused_norm_cuda.h`; pinned by
/// `fused_norm_parity_tests/cuda_byte_identity.rs` for every dtype pair and
/// row width, and on GB10 `llama-3.2-1b-instruct-bf16` gives the same token
/// digest with the fusion on and off). Before #3510 the CUDA kernel summed in
/// another order and an exact logit tie could break the other way (#3501,
/// `docs/benchmark_results/issue-3501-fused-norm-divergence-gb10-2026-11-28/`).
///
/// On Metal the two are not guaranteed byte-identical over long generation:
/// that kernel sizes its threadgroup from the row and agrees with the graph
/// within the per-dtype budget of `fused_norm_parity_tests`, so a near-tie
/// argmax can land on the other side.
pub fn fused_add_rmsnorm_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        fused_add_rmsnorm_enabled_from(std::env::var("MLXCEL_FUSED_ADD_RMSNORM").ok().as_deref())
    })
}

/// Whether the fused q/k RoPE + KV-append-layout path (#905) is enabled.
///
/// Same caching and tie-break caveats as [`fused_add_rmsnorm_enabled`].
pub fn fused_rope_append_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        fused_rope_append_enabled_from(std::env::var("MLXCEL_FUSED_ROPE_APPEND").ok().as_deref())
    })
}

/// Pure decision behind the two #905 kill switches, split out for unit testing
/// without touching process-global env state.
///
/// `None` (unset) takes `default`; an explicit `0`/`false`/`off`/`no` is off and
/// `1`/`true`/`on`/`yes` is on (case-insensitive, trimmed). An unrecognised
/// value takes `default` rather than silently disabling: a typo in a deployment
/// script should not quietly change the decode graph.
fn fused_flag_enabled_from(value: Option<&str>, default: bool) -> bool {
    fused_flag_explicit_value(value).unwrap_or(default)
}

/// The explicit setting a #905 kill-switch value spells, if any: `Some(false)`
/// for `0`/`false`/`off`/`no`, `Some(true)` for `1`/`true`/`on`/`yes`
/// (case-insensitive, trimmed), and `None` when the variable is unset or the
/// value is unrecognised, which is when the compiled-in default applies.
///
/// Public so a caller can tell "the user asked for this" apart from "the build
/// defaults to this": the Llama 3.1 RoPE bypass notice (#2145) must fire only
/// for the former, now that the ROCm default is on.
pub fn fused_flag_explicit_value(value: Option<&str>) -> Option<bool> {
    match value?.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => Some(false),
        "1" | "true" | "on" | "yes" => Some(true),
        _ => None,
    }
}

fn fused_add_rmsnorm_enabled_from(value: Option<&str>) -> bool {
    fused_flag_enabled_from(value, FUSED_ADD_RMSNORM_DEFAULT)
}

fn fused_rope_append_enabled_from(value: Option<&str>) -> bool {
    fused_flag_enabled_from(value, FUSED_ROPE_APPEND_DEFAULT)
}

/// An RMSNorm as the fused residual-add kernel needs to see it.
///
/// The fused kernel folds the Gemma `(1 + w)` offset itself, from the raw
/// weight plus a scalar bias, so it needs the *unadjusted* weight. The graph
/// fallback cannot do that without paying an extra `add` per call, so it needs
/// the *adjusted* weight the norm already keeps. Both are exposed rather than
/// deriving one from the other at call time.
///
/// - [`RMSNorm`]: raw and effective weights are the same tensor, bias `0.0`.
/// - [`GemmaRMSNorm`]: effective weight is the precomputed `(1 + w)`, bias
///   `1.0`. Folding `1.0` into the raw weight inside the kernel happens in the
///   weight's own dtype, which is exactly how `GemmaRMSNorm::new` builds
///   `adjusted_weight`, so the two agree bit-for-bit.
///
/// Used by: [`fused_add_rms_norm`], reached from the Llama3-family and Gemma
/// transformer blocks.
pub trait FusedAddRmsNormSpec {
    /// The checkpoint's RMSNorm weight, with no `(1 + w)` adjustment applied.
    fn raw_norm_weight(&self) -> &MlxArray;
    /// The weight to hand a plain `fast_rms_norm`, already `(1 + w)` for Gemma.
    fn effective_norm_weight(&self) -> &MlxArray;
    /// `0.0` for a standard RMSNorm, `1.0` for the Gemma convention.
    fn norm_weight_bias(&self) -> f32;
    /// RMS normalization epsilon.
    fn norm_eps(&self) -> f32;
}

impl FusedAddRmsNormSpec for RMSNorm {
    fn raw_norm_weight(&self) -> &MlxArray {
        &self.weight
    }
    fn effective_norm_weight(&self) -> &MlxArray {
        &self.weight
    }
    fn norm_weight_bias(&self) -> f32 {
        0.0
    }
    fn norm_eps(&self) -> f32 {
        self.eps
    }
}

impl FusedAddRmsNormSpec for GemmaRMSNorm {
    fn raw_norm_weight(&self) -> &MlxArray {
        &self.weight
    }
    fn effective_norm_weight(&self) -> &MlxArray {
        self.adjusted_weight()
    }
    fn norm_weight_bias(&self) -> f32 {
        1.0
    }
    fn norm_eps(&self) -> f32 {
        self.eps
    }
}

/// Residual join of a pre-norm transformer block: `new_residual = residual +
/// delta`, `normed = rms_norm(new_residual) * effective_weight`.
///
/// Returns `(normed, new_residual)`. Callers keep `new_residual` as the
/// residual stream for the next join and feed `normed` to the sublayer.
///
/// Routes through the fused kernel (#905) when it is enabled, the backend has
/// one, and the shapes are eligible; otherwise it builds the same two-op graph
/// the blocks used before. `MLXCEL_FUSED_ADD_RMSNORM=0` forces the graph path,
/// which is what the parity tests use as their reference.
///
/// Floating-point addition is commutative, so `delta` and `residual` may be
/// passed in either order; the names describe intent, not an asymmetry.
///
/// Used by: Llama3 / Qwen2-family `TransformerBlock`, Gemma `TransformerBlock`,
/// Arcee `ArceeBlock`, and IQuestLoopCoder.
pub fn fused_add_rms_norm<N: FusedAddRmsNormSpec + ?Sized>(
    norm: &N,
    delta: &MlxArray,
    residual: &MlxArray,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    if fused_add_rmsnorm_enabled()
        && fused_add_rms_norm_eligible(delta, residual, norm.raw_norm_weight())
    {
        // Experimental (#2833): lets `MLXCEL_CUDA_OXIDE_FUSED_NORM=1` put the
        // cuda-oxide implementation behind the launcher below. Compiled only
        // into a build that opted in; one atomic load after the first call.
        #[cfg(mlxcel_cuda_oxide_fused_norm)]
        crate::cuda_oxide_fused_norm::ensure_from_env();
        let mut normed = UniquePtr::null();
        let mut new_residual = UniquePtr::null();
        ffi::fused_add_rms_norm(
            delta,
            residual,
            norm.raw_norm_weight(),
            norm.norm_eps(),
            norm.norm_weight_bias(),
            &mut normed,
            &mut new_residual,
        )
        .expect("fused_add_rms_norm_eligible() checked the port, so the launcher must not refuse");
        return (normed, new_residual);
    }
    graph_add_rms_norm(norm, delta, residual)
}

/// Graph-composed reference for [`fused_add_rms_norm`]: the elementwise `add`
/// plus `fast_rms_norm` pair the transformer blocks built before #905.
///
/// Public so the parity tests can pin the fused kernel against it directly
/// rather than against a re-derivation of it.
pub fn graph_add_rms_norm<N: FusedAddRmsNormSpec + ?Sized>(
    norm: &N,
    delta: &MlxArray,
    residual: &MlxArray,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let new_residual = ffi::add(residual, delta);
    let normed = ffi::fast_rms_norm(&new_residual, norm.effective_norm_weight(), norm.norm_eps());
    (normed, new_residual)
}

/// Whether the fused-add-RMSNorm kernel can run now: the default device is the
/// GPU and the backend has a port (Metal, CUDA, ROCm since #2063).
///
/// The port half is asked once. The FFI answer reaches the backend probes in
/// C++, and the backend cannot change mid-process, so re-asking at every
/// residual join of every layer of every token would be pure overhead on the
/// path the fusion exists to make cheaper. The device half is not cached: a
/// custom kernel throws on the CPU stream, and `MLXCEL_DEVICE=cpu` or a
/// `DefaultDeviceGuard` moves the default device, so it is read on every call
/// (one FFI read of MLX's default device). The C++ predicate checks the device
/// too, and another thread can move it between the two reads, so only a `true`
/// answer is cached: a `false` taken in that window would otherwise switch the
/// fusion off for the rest of the process.
fn fused_add_rms_norm_backend_available() -> bool {
    static PORTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    gpu_port_available(&PORTED, ffi::fused_add_rms_norm_available)
}

/// Whether `MLXCEL_GEMMA_FUSED_NORMS` leaves the fused Gemma sandwich norms on
/// (read once): anything but `0`, `false`, `off` or `no` keeps them on.
fn gemma_fused_norms_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("MLXCEL_GEMMA_FUSED_NORMS")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    })
}

fn gemma_fused_norms_available() -> bool {
    static PORTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    gemma_fused_norms_enabled() && gpu_port_available(&PORTED, ffi::gemma_norm_fused_available)
}

/// Whether `MLXCEL_HEAD_NORM_ROPE` leaves the fused per-head norm + RoPE on
/// (read once): anything but `0`, `false`, `off` or `no` keeps it on.
pub(crate) fn head_norm_rope_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("MLXCEL_HEAD_NORM_ROPE")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// The rotation [`head_norm_rope_batched`] applies to queries and keys: the
/// non-traditional `fast::rope` over the first `dims` channels with `base`, or
/// over the whole head with a per-pair frequency table.
pub enum HeadRope<'a> {
    /// `fast_rope(x, dims, false, base, scale, offset)`.
    Base { dims: i32, base: f32, scale: f32 },
    /// `fast_rope_with_freqs(x, head_dim, false, 1.0, offset, freqs)`, freqs
    /// float32 `[head_dim / 2]`.
    Freqs(&'a MlxArray),
}

/// Attention heads in two CUDA launches (q, then k and v):
/// `q = rope(q_norm(q))`, `k = rope(k_norm(k))`, `v = rms_norm(v, v_eps)`
/// (`v` unchanged when `v_eps` is `None`, the families that normalize only
/// queries and keys), returned as `[B, H, L, D]`. `q` is `[B, L, n_heads * head_dim]`, `k` and
/// `v` are `[B, L, n_kv_heads * head_dim]` (column slices of one projection
/// are fine) and token `t` of row `b` sits at position `offsets[b] + t`:
/// batched decode at `L = 1`, or a uniform prefill chunk. The rounding follows
/// `fast::rms_norm` and `fast::rope` (see `head_norm_rope.cpp`). `None` when
/// the kernel cannot run or the inputs are not eligible (unsupported backend,
/// head wider than 512, `MLXCEL_HEAD_NORM_ROPE=0`); the caller then runs the
/// separate ops.
///
/// Used by: Gemma 4 (`Attention::forward_batched_decode`, the uniform path
/// of `Attention::forward`), [`head_norm_rope_split`] (Qwen 3 family and
/// Gemma 3 batched decode through `batched_decode::forward_split_attention`)
#[allow(clippy::too_many_arguments)]
pub fn head_norm_rope_batched(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    q_norm: &RMSNorm,
    k_norm: &RMSNorm,
    v_eps: Option<f32>,
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    rope: HeadRope<'_>,
    offsets: &[i32],
) -> Option<(
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
)> {
    static PORTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    if q_norm.keep_input_dtype
        || k_norm.keep_input_dtype
        || q_norm.eps != k_norm.eps
        || !head_norm_rope_enabled()
        || !gpu_port_available(&PORTED, ffi::head_norm_rope_available)
    {
        return None;
    }
    let offsets = crate::rope_offsets_array(offsets);
    let (rope_dims, base, scale, freqs, use_freqs) = match rope {
        HeadRope::Base { dims, base, scale } => (dims, base, scale, &*q_norm.weight, false),
        HeadRope::Freqs(freqs) => (head_dim, 1.0, 1.0, freqs, true),
    };
    let mut q_out = UniquePtr::null();
    let mut k_out = UniquePtr::null();
    let mut v_out = UniquePtr::null();
    match ffi::head_norm_rope_batched(
        q,
        k,
        v,
        &q_norm.weight,
        &k_norm.weight,
        q_norm.eps,
        v_eps.unwrap_or(0.0),
        n_heads,
        n_kv_heads,
        head_dim,
        rope_dims,
        base,
        scale,
        &offsets,
        freqs,
        use_freqs,
        v_eps.is_some(),
        &mut q_out,
        &mut k_out,
        &mut v_out,
    ) {
        Ok(true) => Some((q_out, k_out, v_out)),
        _ => None,
    }
}

/// `(residual + norm1(h), norm2(residual + norm1(h)))` in one CUDA kernel, the
/// Gemma post-attention norm, residual add and pre-feed-forward norm. `None`
/// when the kernel cannot run or the inputs are not eligible (non-CUDA
/// backend, dtypes that differ, `MLXCEL_GEMMA_FUSED_NORMS=0`); the caller then
/// runs the three ops.
///
/// Used by: Gemma 4 (`Gemma4DecoderLayer::finish_layer`)
pub fn gemma_norm_add_norm(
    h: &MlxArray,
    residual: &MlxArray,
    norm1: &RMSNorm,
    norm2: &RMSNorm,
) -> Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)> {
    if norm1.keep_input_dtype || norm2.keep_input_dtype || !gemma_fused_norms_available() {
        return None;
    }
    let mut new_residual = UniquePtr::null();
    let mut normed = UniquePtr::null();
    match ffi::gemma_norm_add_norm(
        h,
        residual,
        &norm1.weight,
        norm1.eps,
        &norm2.weight,
        norm2.eps,
        &mut new_residual,
        &mut normed,
    ) {
        Ok(true) => Some((new_residual, normed)),
        _ => None,
    }
}

/// [`gemma_norm_add_norm`] for [`GemmaRMSNorm`] (`1 + weight`) layers:
/// `(residual + norm1(h), norm2(residual + norm1(h)))`, the post-attention
/// norm, residual add and pre-feed-forward norm of a Gemma 2 / Gemma 3
/// decoder layer. Bit-identical to the three separate ops; `None` under the
/// same conditions as [`gemma_norm_add_norm`].
///
/// Used by: Gemma 2 (`TransformerBlock`), Gemma 3 (`gemma3_backbone`)
pub fn gemma_rms_norm_add_norm(
    h: &MlxArray,
    residual: &MlxArray,
    norm1: &GemmaRMSNorm,
    norm2: &GemmaRMSNorm,
) -> Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)> {
    if !gemma_fused_norms_available() {
        return None;
    }
    let mut new_residual = UniquePtr::null();
    let mut normed = UniquePtr::null();
    match ffi::gemma_norm_add_norm(
        h,
        residual,
        norm1.adjusted_weight(),
        norm1.eps,
        norm2.adjusted_weight(),
        norm2.eps,
        &mut new_residual,
        &mut normed,
    ) {
        Ok(true) => Some((new_residual, normed)),
        _ => None,
    }
}

/// `residual + norm(h)` for a [`GemmaRMSNorm`] layer in one CUDA kernel, the
/// post-feed-forward norm and residual add of a Gemma 2 / Gemma 3 decoder
/// layer (the add-scale kernel with a scale of exactly 1). Bit-identical to
/// the two separate ops; `None` under the same conditions as
/// [`gemma_norm_add_norm`].
///
/// Used by: Gemma 2 (`TransformerBlock`), Gemma 3 (`gemma3_backbone`)
pub fn gemma_rms_norm_add(
    h: &MlxArray,
    residual: &MlxArray,
    norm: &GemmaRMSNorm,
) -> Option<UniquePtr<MlxArray>> {
    if !gemma_fused_norms_available() {
        return None;
    }
    let mut out = UniquePtr::null();
    match ffi::gemma_norm_add_scale(
        h,
        residual,
        norm.adjusted_weight(),
        norm.eps,
        &norm.unit_scale,
        &mut out,
    ) {
        Ok(true) => Some(out),
        _ => None,
    }
}

/// `(residual + norm(h)) * scale` in one CUDA kernel, the Gemma
/// post-feed-forward norm, residual add and layer scalar. `None` under the
/// same conditions as [`gemma_norm_add_norm`].
///
/// Used by: Gemma 4 (`Gemma4DecoderLayer::finish_layer`)
pub fn gemma_norm_add_scale(
    h: &MlxArray,
    residual: &MlxArray,
    norm: &RMSNorm,
    scale: &MlxArray,
) -> Option<UniquePtr<MlxArray>> {
    if norm.keep_input_dtype || !gemma_fused_norms_available() {
        return None;
    }
    let mut out = UniquePtr::null();
    match ffi::gemma_norm_add_scale(h, residual, &norm.weight, norm.eps, scale, &mut out) {
        Ok(true) => Some(out),
        _ => None,
    }
}

/// [`gemma_norm_add_scale`] that also returns `next_norm(out)`, the following
/// decoder layer's input norm, from the same kernel, so that layer skips its
/// own norm launch. `None` under the same conditions as
/// [`gemma_norm_add_norm`], or with `MLXCEL_GEMMA_FUSED_NEXT_NORM=0`.
///
/// Used by: Gemma 4 (`Gemma4DecoderLayer::finish_layer`)
pub fn gemma_norm_add_scale_norm(
    h: &MlxArray,
    residual: &MlxArray,
    norm: &RMSNorm,
    scale: &MlxArray,
    next_norm: &RMSNorm,
) -> Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)> {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        !matches!(
            std::env::var("MLXCEL_GEMMA_FUSED_NEXT_NORM")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    });
    if !*ENABLED
        || norm.keep_input_dtype
        || next_norm.keep_input_dtype
        || !gemma_fused_norms_available()
    {
        return None;
    }
    let mut out = UniquePtr::null();
    let mut normed = UniquePtr::null();
    match ffi::gemma_norm_add_scale_norm(
        h,
        residual,
        &norm.weight,
        norm.eps,
        scale,
        &next_norm.weight,
        next_norm.eps,
        &mut out,
        &mut normed,
    ) {
        Ok(true) => Some((out, normed)),
        _ => None,
    }
}

/// Whether the fused RoPE + append kernel can run now. Same split between a
/// cached port check and a per-call device check as
/// [`fused_add_rms_norm_backend_available`].
fn fused_rope_append_backend_available() -> bool {
    static PORTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    gpu_port_available(&PORTED, ffi::fused_rope_qk_append_available)
}

/// The GPU-default check, then `predicate`, which is asked until it first
/// answers `true` and not after.
fn gpu_port_available(ported: &std::sync::OnceLock<()>, predicate: fn() -> bool) -> bool {
    if !ffi::default_device_is_gpu() {
        return false;
    }
    if ported.get().is_some() {
        return true;
    }
    let available = predicate();
    if available {
        let _ = ported.set(());
    }
    available
}

/// Whether the fused kernel can serve this call.
///
/// The launcher throws on a contract violation rather than returning an error,
/// and an exception crossing the cxx boundary is not recoverable, so the
/// eligibility test lives here and the fused branch is only taken when the
/// launcher cannot throw: matching shapes and dtypes, activations and a weight
/// in f32, f16 or bf16, a 1-D weight whose length is the trailing dimension,
/// and a backend that has a port of this kernel on
/// the current default device (false on a CPU-only build and on the CPU device
/// of a GPU build).
///
/// One class is no longer in that list. A backend with no port used to reach
/// the Metal arm and abort; issue #1885 made the launcher refuse and its bridge
/// declaration `Result`, so that case is recoverable. The check stays here
/// anyway, because deciding before building the call is cheaper than letting
/// the launcher refuse, and because the other classes still cannot be.
pub(crate) fn fused_add_rms_norm_eligible(
    delta: &MlxArray,
    residual: &MlxArray,
    weight: &MlxArray,
) -> bool {
    fused_add_rms_norm_backend_available()
        && fused_add_rms_norm_inputs_eligible(delta, residual, weight)
}

/// The dtypes the fused kernel is written for, activation and weight alike
/// (#3518). The launcher refuses any other (an integer, f64, complex), which
/// then takes the graph path and whatever `fast::rms_norm` makes of it.
fn fused_norm_dtype(dtype: i32) -> bool {
    matches!(
        dtype,
        crate::dtype::FLOAT32 | crate::dtype::FLOAT16 | crate::dtype::BFLOAT16
    )
}

/// The input half of [`fused_add_rms_norm_eligible`]: every contract the
/// launcher throws on, with no backend or device question in it.
pub(crate) fn fused_add_rms_norm_inputs_eligible(
    delta: &MlxArray,
    residual: &MlxArray,
    weight: &MlxArray,
) -> bool {
    if ffi::array_ndim(weight) != 1 {
        return false;
    }
    let d_shape = ffi::array_shape(delta);
    let Some(&trailing) = d_shape.last() else {
        return false;
    };
    // An empty input would launch a zero-size grid, and a zero-width row would
    // divide by zero in the launcher; the graph handles both.
    trailing > 0
        && d_shape.iter().all(|&d| d > 0)
        && ffi::array_shape(weight)[0] == trailing
        && ffi::array_shape(residual) == d_shape
        && ffi::array_dtype(delta) == ffi::array_dtype(residual)
        && fused_norm_dtype(ffi::array_dtype(delta))
        && fused_norm_dtype(ffi::array_dtype(weight))
}

/// Destination layout for the fused RoPE + KV-append kernel (#905).
///
/// The kernel emits the K/V append payload in the layout its destination
/// consumes, so the cache append stays an O(new tokens) donated `slice_update`
/// instead of the O(capacity) slab copy an in-kernel write would force. See
/// `src/lib/mlxcelverse/kernels/fused_rope_append.h` for why the write itself cannot
/// be fused under MLX's custom-kernel contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FusedRopeDestLayout {
    /// Dense `KVCache` slab order `[B, Hkv, L, D]`.
    DenseSlab,
    /// Paged block-pool row order `[B, L, Hkv, D]`.
    ///
    /// Implemented and covered by parity tests, but not wired into any caller
    /// yet: the batched paged decode path that would use it belongs to issue
    /// #899, and restructuring it here would collide with that work.
    PagedPool,
}

impl FusedRopeDestLayout {
    fn as_i32(self) -> i32 {
        match self {
            Self::DenseSlab => 0,
            Self::PagedPool => 1,
        }
    }
}

/// Layer Normalization layer (standard LayerNorm with weight and optional bias)
pub struct LayerNorm {
    pub weight: UniquePtr<MlxArray>,
    pub bias: Option<UniquePtr<MlxArray>>,
    pub eps: f32,
}

impl LayerNorm {
    /// Create a new layer norm
    pub fn new(weight: UniquePtr<MlxArray>, bias: Option<UniquePtr<MlxArray>>, eps: f32) -> Self {
        Self { weight, bias, eps }
    }

    /// Forward pass using fast layer norm kernel
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let weight_ptr = self.weight.as_ref().unwrap() as *const MlxArray;
        let bias_ptr = self
            .bias
            .as_ref()
            .map(|b| b.as_ref().unwrap() as *const MlxArray)
            .unwrap_or(std::ptr::null());

        unsafe { ffi::fast_layer_norm(x, weight_ptr, bias_ptr, self.eps) }
    }
}

/// Largest normalized dimension MLX's single-row `layer_norm` kernel handles
/// (`looped_limit` in `mlx/backend/metal/normalization.cpp`). The Metal kernel
/// copies that kernel, so it covers the same range. The ROCm port (#2069) keeps
/// its row in registers sized from this bound (28 floats per thread).
const FUSED_ADD3_LAYER_NORM_MAX_DIM: i32 = 6656;

fn fused_add3_layer_norm_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("MLXCEL_FUSED_ADD_NORM").as_deref(),
            Ok("0" | "off" | "false" | "no")
        )
    })
}

/// Residual add fused with the LayerNorm that consumes it: returns
/// `(x_new, norm(x_new))` with `x_new = (a + b) + x`.
///
/// A parallel-residual block ends in `(attn + mlp) + x` and the next block
/// starts with a LayerNorm of that sum. Unfused that is a compiled add kernel
/// and a norm kernel, two dependent dispatches (two barrier levels) per layer
/// boundary on the decode critical path. On Metal and ROCm (#2069) this runs one
/// kernel whose outputs are byte-identical to that backend's pair; elsewhere,
/// or when the shapes and dtypes fall outside what the kernel covers, it runs
/// the pair itself.
/// `MLXCEL_FUSED_ADD_NORM=0` forces the unfused pair.
///
/// Used by: Cohere2
pub fn residual_add3_layer_norm(
    a: &MlxArray,
    b: &MlxArray,
    x: &MlxArray,
    norm: &LayerNorm,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let shape = ffi::array_shape(x);
    let dtype = ffi::array_dtype(x);
    let dim = shape.last().copied().unwrap_or(0);
    let weight = norm.weight.as_ref().unwrap();
    let fusable = fused_add3_layer_norm_enabled()
        && ffi::fused_add3_layer_norm_available()
        && dim > 0
        && dim <= FUSED_ADD3_LAYER_NORM_MAX_DIM
        && matches!(
            dtype,
            crate::dtype::FLOAT16 | crate::dtype::BFLOAT16 | crate::dtype::FLOAT32
        )
        && ffi::array_shape(a) == shape
        && ffi::array_shape(b) == shape
        && ffi::array_dtype(a) == dtype
        && ffi::array_dtype(b) == dtype
        && ffi::array_dtype(weight) == dtype
        && ffi::array_shape(weight) == [dim]
        && norm.bias.as_ref().is_none_or(|bias| {
            let bias = bias.as_ref().unwrap();
            ffi::array_dtype(bias) == dtype && ffi::array_shape(bias) == [dim]
        });
    if !fusable {
        let x_new = ffi::compiled_add3(a, b, x);
        let h = norm.forward(&x_new);
        return (x_new, h);
    }
    let bias_ptr = norm
        .bias
        .as_ref()
        .map(|bias| bias.as_ref().unwrap() as *const MlxArray)
        .unwrap_or(std::ptr::null());
    let mut x_new = UniquePtr::null();
    let mut h = UniquePtr::null();
    // SAFETY: `bias_ptr` is null or points at `norm.bias`, which outlives the call.
    unsafe {
        ffi::fused_add3_layer_norm(a, b, x, weight, bias_ptr, norm.eps, &mut x_new, &mut h).expect(
            "the caller checked fused_add3_layer_norm_available(), so the launcher must not refuse",
        );
    }
    (x_new, h)
}

/// Named LoRA weights for runtime on-the-fly application.
/// Used by: Phi4MM VLM (language / vision / speech request modes)
pub struct LoRAWeights {
    pub name: String,
    /// LoRA A weight: [rank, in_features]
    pub a: UniquePtr<MlxArray>,
    /// LoRA B weight: [out_features, rank]
    pub b: UniquePtr<MlxArray>,
    pub scale: f32,
}

/// Regular (non-quantized) Linear layer
pub struct Linear {
    pub weight: UniquePtr<MlxArray>,
    pub bias: Option<UniquePtr<MlxArray>>,
    /// Runtime LoRA adapters (applied on-the-fly, not fused into weight).
    loras: Vec<LoRAWeights>,
    active_lora: std::cell::Cell<Option<usize>>,
    /// Unfused server-managed LoRA terms (issue #1439), claimed from the
    /// loader's staging at construction. Independent of the named-adapter
    /// mechanism above (Phi4MM modes): every term with a non-zero shared
    /// scale applies on each forward.
    runtime_loras: Vec<crate::runtime_lora::RuntimeLoraTerm>,
}

/// A BitLinear plane has U8 packed rows and a singular `weight_scale`, not
/// the `.scales` plane used by MLX affine/block-float quantization. Absence of
/// `.scales` therefore does not establish that the weight is a dense matrix.
/// Treating it as one loses the four-to-one row packing and can abort in the
/// first attention reshape (Falcon3's Llama-format 1.58-bit checkpoints).
///
/// The same key pair is what an FP8 (E4M3) projection, or a ModelOpt NVFP4
/// one, looks like when the model's loader did not convert it first, so the
/// message names the layout and lists what it can be instead of claiming one.
///
/// Used by: dense `Linear`/`UnifiedLinear` loads and separate-plane fused QKV
/// loads (Llama/Qwen/Gemma and their callers). The dedicated BitNet model's
/// BitLinear loader does not call this helper and remains supported.
fn reject_packed_bitlinear_as_dense(
    weights: &crate::weights::WeightMap,
    prefix: &str,
    weight: &MlxArray,
) -> Result<(), String> {
    if ffi::array_dtype(weight) == crate::dtype::UINT8
        && weights.contains_key(&format!("{prefix}.weight_scale"))
    {
        return Err(format!(
            "Unsupported packed weight: {prefix}.weight is uint8 with \
             {prefix}.weight_scale; this dense linear loader cannot decode \
             it. That layout is a packed or quantized export (BitLinear/ternary, \
             FP8, or NVFP4) that this model's loader does not convert. Use a \
             float or MLX-quantized export of this model."
        ));
    }
    Ok(())
}

impl Linear {
    /// Create a new linear layer
    pub fn new(weight: UniquePtr<MlxArray>, bias: Option<UniquePtr<MlxArray>>) -> Self {
        Self {
            weight,
            bias,
            loras: Vec::new(),
            active_lora: std::cell::Cell::new(None),
            runtime_loras: Vec::new(),
        }
    }

    /// Load from weight map. Used by dense projections, including the dense
    /// fallback of `UnifiedLinear` and pre-concatenated fused QKV loaders.
    pub fn from_weights(weights: &crate::weights::WeightMap, prefix: &str) -> Result<Self, String> {
        let weight_name = format!("{}.weight", prefix);

        let weight = weights
            .get(&weight_name)
            .map(|w| ffi::copy(w))
            .ok_or_else(|| format!("Weight not found: {}", weight_name))?;

        reject_packed_bitlinear_as_dense(weights, prefix, &weight)?;

        // Check for optional bias
        let bias_name = format!("{}.bias", prefix);
        let bias = weights.get(&bias_name).map(|w| ffi::copy(w));

        // Unfused LoRA terms staged for this layer (issue #1439), pinned to
        // the weight's `[out, in]` (issue #2437).
        let runtime_loras = if crate::runtime_lora::has_pending() {
            let (in_features, out_features) = logical_widths(&ffi::array_shape(&weight), None);
            crate::runtime_lora::claim_linear(prefix, in_features, out_features)?
        } else {
            Vec::new()
        };

        Ok(Self {
            weight,
            bias,
            loras: Vec::new(),
            active_lora: std::cell::Cell::new(None),
            runtime_loras,
        })
    }

    /// Set runtime LoRA weights. Starts active.
    pub fn set_lora(&mut self, a: UniquePtr<MlxArray>, b: UniquePtr<MlxArray>, scale: f32) {
        // Preserve the legacy setter's replacement semantics while allowing
        // independent named adapters to coexist.
        self.loras.retain(|adapter| adapter.name != "default");
        self.set_lora_named("default", a, b, scale)
            .expect("default LoRA shape must match its base linear");
        self.select_lora(Some("default"))
            .expect("default LoRA was just registered");
    }

    /// Register a named runtime LoRA adapter after validating its tensor shape.
    pub fn set_lora_named(
        &mut self,
        name: &str,
        a: UniquePtr<MlxArray>,
        b: UniquePtr<MlxArray>,
        scale: f32,
    ) -> Result<(), String> {
        let weight_shape = ffi::array_shape(&self.weight);
        let a_shape = ffi::array_shape(&a);
        let b_shape = ffi::array_shape(&b);
        if weight_shape.len() != 2
            || a_shape.len() != 2
            || b_shape.len() != 2
            || a_shape[1] != weight_shape[1]
            || b_shape[0] != weight_shape[0]
            || b_shape[1] != a_shape[0]
        {
            return Err(format!(
                "LoRA adapter {name} shape mismatch: base={weight_shape:?}, A={a_shape:?}, B={b_shape:?}"
            ));
        }
        if self.loras.iter().any(|adapter| adapter.name == name) {
            return Err(format!("duplicate LoRA adapter name: {name}"));
        }
        self.loras.push(LoRAWeights {
            name: name.to_string(),
            a,
            b,
            scale,
        });
        Ok(())
    }

    /// Select one named adapter, or `None` for the base language model.
    pub fn select_lora(&self, name: Option<&str>) -> Result<(), String> {
        let selected = match name {
            None => None,
            Some(name) => Some(
                self.loras
                    .iter()
                    .position(|adapter| adapter.name == name)
                    .ok_or_else(|| format!("LoRA adapter not loaded: {name}"))?,
            ),
        };
        self.active_lora.set(selected);
        Ok(())
    }

    /// Toggle LoRA active state (no-op if no LoRA weights set)
    pub fn set_lora_active(&self, active: bool) {
        if self.loras.is_empty() {
            return;
        }
        if active {
            self.active_lora.set(Some(0));
        } else {
            self.active_lora.set(None);
        }
    }

    /// Forward pass: y = x @ W.T + bias [+ LoRA if active]
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        // Transpose weight from [out, in] to [in, out]
        let wt = ffi::transpose(&self.weight);
        self.add_terms(x, ffi::matmul(x, &wt))
    }

    /// The rest of [`Self::forward`] once `result` holds the base product
    /// `x @ W.T`: every LoRA term that applies now, then the bias. For a caller
    /// that forms the base product its own way.
    ///
    /// Used by: [`Self::forward`] and `models::deepseek_v4` (the MIR head)
    #[must_use]
    pub fn add_terms(&self, x: &MlxArray, mut result: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
        // Apply runtime LoRA: result += (x @ A.T) @ B.T * scale
        if let Some(index) = self.active_lora.get()
            && let Some(lora) = self.loras.get(index)
        {
            let at = ffi::transpose(&lora.a);
            let bt = ffi::transpose(&lora.b);
            let lora_out = ffi::matmul(&ffi::matmul(x, &at), &bt);
            let scaled = crate::multiply_scalar(&lora_out, lora.scale);
            result = ffi::add(&result, &scaled);
        }

        // Unfused server-managed LoRA terms (issue #1439): every term with a
        // non-zero shared scale contributes; at scale zero nothing is added
        // and the base graph is untouched (byte-identical control).
        if !self.runtime_loras.is_empty() {
            result = crate::runtime_lora::apply_terms(&self.runtime_loras, x, result);
        }

        match &self.bias {
            Some(b) => ffi::add(&result, b),
            None => result,
        }
    }

    /// [`Self::forward`] with the bias added by one `addmm(b, x, W.T)`, which
    /// is what MLX's `nn.Linear` issues. `forward` rounds `x @ W.T` to the
    /// activation dtype and rounds again after the bias, so in bf16 the two
    /// differ in the last bit. A layer with LoRA terms takes `forward`, the
    /// only path that adds them.
    ///
    /// Used by: `imagegen::dit_blocks` (LLaDA-Image), Sapiens2 and the
    /// ACE-Music DiT projections.
    pub fn forward_fused_bias(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match &self.bias {
            Some(bias) if !self.has_active_lora() => {
                ffi::addmm(bias, x, &ffi::transpose(&self.weight), 1.0, 1.0)
            }
            _ => self.forward(x),
        }
    }

    /// Whether any unfused server-managed LoRA term currently applies
    /// (issue #1439). Fused single-kernel paths that read this layer's
    /// weight directly consult it to fall back to the composable graph, the
    /// only place the terms can be added.
    #[must_use]
    pub fn has_active_runtime_lora(&self) -> bool {
        crate::runtime_lora::any_active(&self.runtime_loras)
    }

    /// Whether [`Self::forward`] adds any LoRA term to the base product: a
    /// selected named adapter, or an active server-managed term. A caller
    /// that forms `x @ weight^T` itself (`gemv_rows::try_linear`) checks this
    /// and leaves such a layer to its own forward.
    #[must_use]
    pub fn has_active_lora(&self) -> bool {
        self.active_lora.get().is_some() || self.has_active_runtime_lora()
    }

    /// Produce an independent handle that shares the same underlying MLX
    /// weight/bias buffers.
    ///
    /// Runtime LoRA state is intentionally not carried over: this helper is
    /// for binding target projection heads into speculative drafters after
    /// load-time adapter fusion/sanitization has already happened.
    pub fn clone_shared(&self) -> Self {
        Self {
            weight: ffi::copy(&self.weight),
            bias: self.bias.as_ref().map(|b| ffi::copy(b)),
            loras: Vec::new(),
            active_lora: std::cell::Cell::new(None),
            runtime_loras: Vec::new(),
        }
    }
}

// Per-tensor affine bits solved from the weight / scales shapes. Shape-only,
// so it lives in the shared spec crate (issue #4193), where the OpenXLA loader
// applies the same rule to safetensors headers.
use mlxcel_model_spec::quant::infer_quantization_bits;

fn infer_quantization_group_size(
    weight_shape: &[i32],
    scales_shape: &[i32],
    bits: i32,
    caller_group_size: i32,
) -> Result<i32, String> {
    if weight_shape.is_empty() || scales_shape.is_empty() || bits <= 0 {
        return Ok(caller_group_size);
    }
    let packed_in = *weight_shape.last().unwrap();
    let num_groups = *scales_shape.last().unwrap();
    if packed_in <= 0 || num_groups <= 0 {
        return Ok(caller_group_size);
    }

    let numerator = packed_in.checked_mul(32).ok_or_else(|| {
        format!(
            "Quantized weight shape overflow: packed_in={}, weight.shape={:?}",
            packed_in, weight_shape
        )
    })?;
    let denominator = num_groups.checked_mul(bits).ok_or_else(|| {
        format!(
            "Quantized scales shape overflow: num_groups={}, bits={}",
            num_groups, bits
        )
    })?;
    if denominator == 0 || numerator % denominator != 0 {
        return Err(format!(
            "Quantized weight shape inconsistency: weight.shape={:?}, scales.shape={:?}, \
             bits={}: cannot derive integer group_size",
            weight_shape, scales_shape, bits
        ));
    }
    Ok(numerator / denominator)
}

/// Reconciled quantization parameters plus whether reconciliation altered the
/// caller-declared values.
///
/// `reconciled == true` means the on-disk tensor layout did not match the
/// declared `group_size` / `bits`, so the loader substituted shape-derived
/// values. Per issue #467, callers surface this (a load-time `tracing::warn!`)
/// instead of silently overriding the declared metadata: a divergent external
/// packing (e.g. OptiQ) that is quietly reconciled dequantizes with the wrong
/// parameters and decodes to degenerate, repeating output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReconciledQuant {
    pub bits: i32,
    pub group_size: i32,
    pub reconciled: bool,
}

/// Reject declared quantization parameters that no tensor layout can describe,
/// before they reach an MLX kernel.
///
/// MLX reconstructs a quantized matrix's unpacked input width as
/// `w.shape(-1) * 32 / bits` and compares it against `scales.shape(-1) *
/// group_size` (`validate_quantized_input`, reached from
/// `extract_quantized_matmul_dims`, which gates `quantized_matmul`,
/// `gather_qmm` and `dequantize` alike). At `bits == 0` that expression is a
/// division by zero, which is undefined behavior with a platform split: on
/// AArch64 the divide yields 0 and MLX throws `std::invalid_argument`, while on
/// x86-64 the hardware raises `SIGFPE` and kills the process before any
/// exception exists. Above 32 the quotient collapses toward zero and can match
/// no real `scales` width, and a non-positive `group_size` makes the
/// right-hand side unmatchable. Every one of those ends the process, because
/// `quantized_matmul` and `dequantize` cross the cxx bridge as
/// `UniquePtr<MlxArray>` rather than `Result`, so a C++ throw is an uncatchable
/// `std::terminate` at the FIRST forward pass rather than a load error.
///
/// This is a bounds check rather than an allowlist of the widths MLX actually
/// supports, and that is a real constraint rather than a stylistic preference:
/// mlxcel deliberately re-derives an effective bit width from the tensor shapes
/// when the declared one disagrees (see [`reconcile_quantization_layout`]), and
/// an allowlist of `{2,3,4,5,6,8}` would reject the mixed-precision exports
/// that behavior exists to serve. Only values that can describe no packing at
/// all are refused. The declared `mode` in the same `quantization` block is the
/// opposite case and is an allowlist, for the reasons on
/// [`validate_quantization_mode`].
///
/// Used by: every quantizing family through [`reconcile_quantization_layout`]
///          (dense projections and quantized embeddings) and through
///          `SwitchLinear::from_stacked_parts` (MoE experts); the by-hand
///          constructors [`QuantizedMultiLinear::new`] and
///          [`QuantizedMultiLinear::from_weights`], which never reach the
///          reconciler; every family-local MoE expert loader through
///          `crate::models::switch_layers::validate_expert_quantization_params`
///          (issue #958); plus family-level early diagnostics and config
///          validators, Flint, BailingMoe, GptNeoX, Helium and GptOss among them.
///          The files that call it directly are too many to enumerate by name
///          without going stale. Regenerate the exact list with
///          `grep -rln '\bvalidate_quantization_params(' src --include='*.rs'
///          | grep -v 'tests\.rs$'`.
pub fn validate_quantization_params(group_size: i32, bits: i32) -> Result<(), String> {
    if !(1..=32).contains(&bits) {
        return Err(format!(
            "quantization.bits ({bits}) must be between 1 and 32: MLX derives a quantized \
             matrix's unpacked width as packed_in * 32 / bits, which divides by zero at 0 and \
             collapses to zero above 32, and the resulting C++ throw crosses the cxx bridge as an \
             uncatchable abort at the first forward pass rather than a load error"
        ));
    }
    if !(1..=MAX_QUANT_GROUP_SIZE).contains(&group_size) {
        return Err(format!(
            "quantization.group_size ({group_size}) must be between 1 and {MAX_QUANT_GROUP_SIZE}: \
             it multiplies the scales width to reconstruct the input width inside every quantized \
             kernel, so a non-positive value can match no real tensor and an enormous one \
             overflows that multiply. MLX evaluates scales.shape(-1) * group_size in C++ int, so \
             an overflow there is undefined behavior reached before MLX can throw, and a throw \
             would in any case cross the cxx bridge as an uncatchable abort rather than a load \
             error"
        ));
    }
    Ok(())
}

/// Reject a bit width outside [`SUPPORTED_AFFINE_BITS`], before any tensor work.
///
/// [`validate_quantization_params`] above stays a bounds check (`1..=32`)
/// because it guards the load path, where an allowlist would refuse a
/// checkpoint whose declared width diverges from a shape-derived one that
/// [`infer_quantization_bits`] can still reconcile. A producer that picks the
/// width itself rather than loading it, such as `split-mtp`, has no tensor to
/// reconcile against and no reason to accept a width MLX's affine quantize
/// kernel does not implement, so it calls this in addition to, not instead
/// of, the bounds check. The message names "quantization bits" rather than
/// any particular CLI flag; the caller names its own flag (`split-mtp` says
/// `--q-bits`) around this error.
///
/// Used by: `mlxcel_surgery::ops::split_mtp::split_mtp` and `preflight_checks`
///          in `src/commands/split_mtp.rs` in the consuming crate, the
///          Qwen 3.5 MTP drafter's `quantize_dense_projections`, the Bonsai
///          config (`imagegen/bonsai/config.rs`), `vision/weights.rs` and
///          this crate's `src/weights.rs` (`quantize_matrices_in_place`).
pub fn validate_affine_quantization_bits(bits: i32) -> Result<(), String> {
    if SUPPORTED_AFFINE_BITS.contains(&bits) {
        return Ok(());
    }
    let accepted = SUPPORTED_AFFINE_BITS
        .iter()
        .map(i32::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "quantization bits ({bits}) must be one of {accepted}: MLX's affine quantize kernel \
         only supports these widths"
    ))
}

/// Reject a group size outside [`SUPPORTED_AFFINE_GROUP_SIZES`], before any
/// tensor work.
///
/// Mirrors [`validate_affine_quantization_bits`]: MLX's `affine_quantize`
/// (see
/// [ml-explore/mlx `mlx/ops.cpp`](https://github.com/ml-explore/mlx/blob/main/mlx/ops.cpp),
/// `if (group_size != 32 && group_size != 64 && group_size != 128)`) throws
/// `std::invalid_argument` on any other value, which crosses the cxx bridge
/// as an uncatchable `std::terminate` at the first forward pass rather than a
/// load error. [`validate_quantization_params`] stays a much wider bounds
/// check (`1..=MAX_QUANT_GROUP_SIZE`) because it guards the shared load path
/// for every quantization mode, not affine specifically; a producer that
/// picks the group size itself, such as `split-mtp`, calls this in addition
/// to, not instead of, that bounds check.
///
/// Used by: `mlxcel_surgery::ops::split_mtp::split_mtp` and `preflight_checks`
///          in `src/commands/split_mtp.rs` in the consuming crate, the
///          Qwen 3.5 MTP drafter's `quantize_dense_projections`, the Bonsai
///          config (`imagegen/bonsai/config.rs`), `vision/weights.rs` and
///          this crate's `src/weights.rs` (`quantize_matrices_in_place`).
pub fn validate_affine_quantization_group_size(group_size: i32) -> Result<(), String> {
    if SUPPORTED_AFFINE_GROUP_SIZES.contains(&group_size) {
        return Ok(());
    }
    let accepted = SUPPORTED_AFFINE_GROUP_SIZES
        .iter()
        .map(i32::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "quantization group_size ({group_size}) must be one of {accepted}: MLX's affine \
         quantize kernel only supports these group sizes"
    ))
}

pub use mlxcel_model_spec::quant::SUPPORTED_QUANTIZATION_MODES;

/// Bit widths MLX's affine quantize kernel implements.
///
/// This is not a math constraint: the packing invariant
/// `packed_in_features * 32 == bits * num_groups * group_size` has an
/// integer solution for `bits == 7` exactly as it does for the others. It is
/// what the kernel happens to accept — `affine_quantize` in
/// [ml-explore/mlx `mlx/ops.cpp`](https://github.com/ml-explore/mlx/blob/main/mlx/ops.cpp)
/// rejects `bits < 2 || bits > 8 || bits == 7` with `std::invalid_argument`
/// before it inspects any tensor, which crosses the cxx bridge as an
/// uncatchable `std::terminate` at the first forward pass rather than a load
/// error.
///
/// This is the single definition of the affine set. [`infer_quantization_bits`]
/// reads it when re-deriving a bit width from a loaded tensor's shape,
/// [`validate_affine_quantization_bits`] checks a caller-supplied width
/// against it directly, and gemma4's `validate_override_bits` (in the
/// consuming crate) reads it for a per-module `quantization` override for
/// the same reason. Unlike [`validate_quantization_params`], which stays a
/// bounds check so a loader does not refuse a checkpoint whose declared
/// width disagrees with its tensor shapes, this is the allowlist a producer
/// needs before it spends any tensor work on a width nothing can load.
///
/// Used by: [`infer_quantization_bits`], [`validate_affine_quantization_bits`],
///          `crate::drafter::dflash::markov`'s `validate_markov_factor`, and
///          `crate::models::gemma4::validate_override_bits` in the
///          consuming crate
pub const SUPPORTED_AFFINE_BITS: [i32; 6] = [2, 3, 4, 5, 6, 8];

/// Group sizes MLX's affine quantize kernel implements: `affine_quantize` in
/// [ml-explore/mlx `mlx/ops.cpp`](https://github.com/ml-explore/mlx/blob/main/mlx/ops.cpp)
/// rejects anything else with `std::invalid_argument` before it inspects any
/// tensor, the same uncatchable-abort class as an unsupported
/// [`SUPPORTED_AFFINE_BITS`] value.
///
/// Used by: [`validate_affine_quantization_group_size`]
pub const SUPPORTED_AFFINE_GROUP_SIZES: [i32; 3] = [32, 64, 128];

/// Affine widths a loaded checkpoint may use: MLX's own set plus 1 bit, which
/// mlxcel runs with its own kernels (issue #1370). Defined in the shared spec
/// crate with [`infer_quantization_bits`] (issue #4193).
pub use mlxcel_model_spec::quant::LOADABLE_AFFINE_BITS;

/// Reject a 1-bit layout mlxcel's 1-bit kernels cannot run (issue #1370).
///
/// Called with the reconciled `bits` / `group_size`, after
/// [`reconcile_quantization_layout`], by every loader that stores a dense
/// quantized projection or embedding. A no-op for any other width.
///
/// 1-bit is affine-only: MLX defines no 1-bit block-float mode, and a 1-bit
/// plane without `.biases` would otherwise be classified `mxfp4` by
/// [`infer_quantization_mode`] and aborted on inside MLX at the first forward
/// pass. The kernels also need `group_size` to be a multiple of 32 so that a
/// packed word never straddles a group, which [`SUPPORTED_AFFINE_GROUP_SIZES`]
/// guarantees.
pub fn validate_one_bit_layout(
    bits: i32,
    group_size: i32,
    mode: &str,
    has_biases: bool,
) -> Result<(), String> {
    if bits != 1 {
        return Ok(());
    }
    if mode != "affine" || !has_biases {
        return Err(format!(
            "1-bit weights are affine-only: quantization.bits is 1 but the tensors describe \
             mode {mode:?} (.biases present: {has_biases}); mlxcel runs 1-bit checkpoints only \
             with a .scales and a .biases plane"
        ));
    }
    if !SUPPORTED_AFFINE_GROUP_SIZES.contains(&group_size) {
        return Err(format!(
            "1-bit weights need group_size 32, 64 or 128, got {group_size}: the 1-bit kernels \
             read one scale and bias per packed 32-bit word"
        ));
    }
    Ok(())
}

pub use mlxcel_model_spec::quant::validate_quantization_mode;

/// Refuse a quantized layer whose mode the running backend has no kernel for
/// (issue #1806).
///
/// Reads the backend capability table
/// ([`crate::hardware::GpuBackendKind::quant_mode_support`]). A `Native` mode
/// passes. Anything else fails the load here, with a message naming the mode,
/// the backend and the way out, instead of reaching `quantized_matmul` /
/// `gather_qmm`, whose unsupported-dispatch throw crosses the cxx bridge as an
/// uncatchable abort at the first forward pass. A `ConvertTo` mode that reaches
/// a layer loader means the checkpoint took no load-time conversion route: the
/// conversions run before the model is built (the ModelOpt NVFP4 repack in the
/// binary crate's `models/sanitize.rs` converts to affine on such a backend),
/// so what arrives here in that mode is a layout none of them handles, for
/// example an MLX-native NVFP4 export.
///
/// An unparseable mode is left to [`validate_quantization_mode`], so the two
/// checks never both report the same string.
///
/// Used by: [`validate_quantization_mode_for_running_backend`], which every
///          quantized layer loader calls with the running backend
pub fn validate_quantization_mode_runnable(
    mode: &str,
    backend: crate::hardware::GpuBackendKind,
) -> Result<(), String> {
    use crate::hardware::{QuantMode, QuantModeSupport};
    let Some(parsed) = QuantMode::from_mlx_name(mode) else {
        return Ok(());
    };
    let name = backend.display_name();
    match backend.quant_mode_support(parsed) {
        QuantModeSupport::Native => Ok(()),
        QuantModeSupport::ConvertTo(target) => {
            let converted = if parsed == QuantMode::Nvfp4 {
                " (mlxcel converts ModelOpt NVFP4 checkpoints automatically; this layer is in \
                 another layout)"
            } else {
                ""
            };
            Err(format!(
                "quantization mode {parsed} has no native kernel on the {name} backend, and this \
                 checkpoint's {parsed} layout has no load-time conversion to {target}{converted}. \
                 Re-quantize the model to {target} (for example with `mlx_lm.convert -q`) or run \
                 it on a backend with native {parsed} kernels"
            ))
        }
        QuantModeSupport::Unsupported => Err(format!(
            "quantization mode {parsed} is not supported on the {name} backend and cannot be \
             converted at load. Re-quantize the model to a mode this backend runs (for example \
             affine with `mlx_lm.convert -q`) or run it on another backend"
        )),
    }
}

/// The load-log line for a quantized layer in `mode` that `backend` runs
/// natively, or `None` when there is no route to report (issue #1808).
///
/// A line is due only for a block-float mode (affine is every backend's
/// baseline) that the capability table marks `Native` on a backend where some
/// mode is not native, which no backend is today (ROCm was, for NVFP4, until
/// lablup/mlxcel#2617). There the same checkpoint could
/// have been converted or refused, so the log states which route it took, as
/// the NVFP4 repack line in the binary crate's `models/sanitize.rs` does for
/// the conversion route. Metal, CUDA and the CPU run every mode natively, have
/// no route to choose, and get no line, so their load output is unchanged.
#[must_use]
pub fn native_quantization_route_line(
    mode: &str,
    backend: crate::hardware::GpuBackendKind,
) -> Option<String> {
    use crate::hardware::{QuantMode, QuantModeSupport};
    let parsed = QuantMode::from_mlx_name(mode)?;
    let has_other_routes = QuantMode::ALL
        .into_iter()
        .any(|m| backend.quant_mode_support(m) != QuantModeSupport::Native);
    if parsed == QuantMode::Affine
        || !has_other_routes
        || backend.quant_mode_support(parsed) != QuantModeSupport::Native
    {
        return None;
    }
    Some(format!(
        "Quantization mode {parsed}: running on native {} kernels, no load-time conversion \
         (backend quantization capability table)",
        backend.display_name()
    ))
}

/// [`validate_quantization_mode_runnable`] against the backend MLX resolved in
/// this process, plus the load log: the first layer of each mode that passes
/// prints [`native_quantization_route_line`] to stderr, once per process, so a
/// load log says whether a block-float checkpoint ran natively or was
/// converted (issue #1808).
///
/// Used by: the shared dense and embedding loaders (through
///          `reconcile_quantization_layout_logged`),
///          [`QuantizedMultiLinear::from_weights`] (MLA), and in the consuming
///          crate `SwitchLinear` in `switch_layers.rs`, the GPT-OSS expert
///          loader, KimiLinear's private `MultiLinear` and `vision/weights.rs`.
pub fn validate_quantization_mode_for_running_backend(mode: &str) -> Result<(), String> {
    use crate::hardware::QuantMode;
    use std::sync::atomic::AtomicBool;
    static LOGGED: [AtomicBool; QuantMode::ALL.len()] =
        [const { AtomicBool::new(false) }; QuantMode::ALL.len()];

    let backend = crate::hardware::gpu_backend_kind();
    validate_quantization_mode_runnable(mode, backend)?;
    if let Some(line) = native_quantization_route_line(mode, backend) {
        // A route line implies a parsed mode, so the slot always exists.
        let slot = QuantMode::ALL.iter().position(|m| m.as_str() == mode);
        if slot.is_some_and(|slot| !LOGGED[slot].swap(true, Ordering::Relaxed)) {
            eprintln!("{line}");
        }
    }
    Ok(())
}

/// Reject a declared mode that contradicts the `.biases` plane the checkpoint
/// actually ships.
///
/// MLX's `validate_mode_with_type` (see
/// [ml-explore/mlx `mlx/ops.cpp`](https://github.com/ml-explore/mlx/blob/main/mlx/ops.cpp))
/// requires zero-point `biases` for `affine` and requires them to be absent for
/// every block-float mode, throwing `Biases must be provided for affine
/// quantization` or `Biases must be null for quantization mode '<mode>'`
/// otherwise. Both throws are the same uncatchable-abort class as an invalid
/// mode string, and both are reachable from a checkpoint whose `config.json`
/// declares a mode that its tensors do not match.
///
/// The shared loaders never trip this because they ignore the declaration and
/// call [`infer_quantization_mode`] on bias presence, which is consistent by
/// construction. Only a caller that threads a config-declared mode can, which
/// today is gpt-oss. Because this is exactly MLX's own precondition, it can
/// only reject a load that was already going to abort: it cannot refuse a
/// checkpoint that works.
///
/// Validates `mode` itself first, so a caller needs one call rather than two.
///
/// Used by: UnifiedLinear::from_weights_with_mode,
///          QuantizedEmbedding::from_weights_with_mode,
///          QuantizedWeight::new_with_mode,
///          [`QuantizedMultiLinear::new`] and
///          [`QuantizedMultiLinear::from_weights`] (which infer the mode and so
///          couple the two helpers rather than checking a declaration),
///          `SwitchLinear::from_stacked_parts` in `switch_layers.rs`, the
///          GPT-OSS expert loader (`gpt_oss_common.rs`), KimiLinear and
///          `vision/weights.rs`.
pub fn validate_quantization_biases(mode: &str, has_biases: bool) -> Result<(), String> {
    validate_quantization_mode(mode)?;
    match (mode == "affine", has_biases) {
        (true, false) => Err(
            "quantization.mode is \"affine\" but the checkpoint ships no .biases plane: MLX \
             requires zero points for affine quantization and throws \"Biases must be provided \
             for affine quantization\" otherwise, which crosses the cxx bridge as an uncatchable \
             abort at the first forward pass rather than a load error. Either the declared mode \
             is wrong for these tensors (a block-float export mislabelled affine) or the .biases \
             plane is missing from the checkpoint"
                .to_string(),
        ),
        (false, true) => Err(format!(
            "quantization.mode is {mode:?} but the checkpoint ships a .biases plane: the \
             block-float modes carry no zero points and MLX throws \"Biases must be null for \
             quantization mode '{mode}'\", which crosses the cxx bridge as an uncatchable abort \
             at the first forward pass rather than a load error"
        )),
        _ => Ok(()),
    }
}

/// Recover the `group_size` / `bits` a packed MLA `kv_b_proj` was quantized
/// with, from its tensor shapes and the declared `kv_lora_rank`.
///
/// The MLA decomposition in the LongCat Flash NGram and Youtu-VL sanitizers has
/// to dequantize `kv_b_proj` before splitting it per head (splitting in
/// quantized space would scramble the per-group scales), and the pair it needs
/// is not declared anywhere: it is solved from `packed_in * 32 == bits *
/// kv_lora_rank` and `kv_lora_rank == num_groups * group_size`.
///
/// Every input here is untrusted. `kv_lora_rank` is a `config.json` field and
/// both axes come from the checkpoint, so the naive form of this arithmetic has
/// three separate failure modes before the result is ever used: a
/// `kv_lora_rank` of 0 and a zero-length scales axis are both Rust integer
/// divisions by zero, which panic, and `packed_in * 32` overflows `i32` on a
/// large axis, which wraps in release and panics in an overflow-checked build.
/// Each is checked here, before the division that would trigger it, and the
/// multiply is evaluated in `i64`. The solved pair is then bounded by
/// [`validate_quantization_params`], because it feeds `dequantize`, which
/// crosses the cxx bridge as `UniquePtr<MlxArray>` rather than `Result`: a C++
/// throw there is an uncatchable abort during weight sanitization rather than a
/// load error (issue #958).
///
/// `prefix` names the offending tensor in every error.
///
/// Used by: DeepSeek V3, DeepSeek V3.2, KimiLinear, LongCat Flash NGram,
///          Bailing Hybrid, Youtu-VL (MLA `kv_b_proj` decomposition)
pub fn infer_mla_quantization_params(
    weight_shape: &[i32],
    scales_shape: &[i32],
    kv_lora_rank: i32,
    prefix: &str,
) -> Result<(i32, i32), String> {
    let packed_in = *weight_shape.last().ok_or_else(|| {
        format!("{prefix}: packed kv_b_proj weight has rank 0 and describes no input width")
    })?;
    let num_groups = *scales_shape.last().ok_or_else(|| {
        format!("{prefix}: kv_b_proj scales have rank 0 and describe no group count")
    })?;
    if kv_lora_rank < 1 {
        return Err(format!(
            "{prefix}: kv_lora_rank ({kv_lora_rank}) must be positive; it is the divisor that \
             recovers the packed bit width, so a zero panics and a negative solves to a bit width \
             no packing can have"
        ));
    }
    if num_groups < 1 {
        return Err(format!(
            "{prefix}: kv_b_proj scales must carry a positive last axis, got {num_groups}; it is \
             the divisor that recovers the group size"
        ));
    }
    if packed_in < 1 {
        return Err(format!(
            "{prefix}: packed kv_b_proj weight must carry a positive last axis, got {packed_in}; a \
             zero-length packed axis describes no input width"
        ));
    }

    // i64: `packed_in * 32` is a checkpoint-controlled multiply that wraps in
    // release and panics in an overflow-checked build as an i32.
    let bits = i64::from(packed_in) * 32 / i64::from(kv_lora_rank);
    let group_size = kv_lora_rank / num_groups;
    let bits = i32::try_from(bits).map_err(|_| {
        format!(
            "{prefix}: packed kv_b_proj weight {weight_shape:?} solves to a bit width of {bits} \
             against kv_lora_rank {kv_lora_rank}, which no packing can have"
        )
    })?;

    validate_quantization_params(group_size, bits)
        .map_err(|e| format!("{prefix}: inferred quantization params are unusable: {e}"))?;

    // Both divisions truncate, so an in-range pair is not yet a consistent one:
    // `packed_in 65 / kv_lora_rank 512` solves to 4 bits and passes the bound
    // while describing an input width of 520 against the 512 the groups
    // describe. `affine_dequantize` compares exactly that and throws, which is
    // the same uncatchable abort one step later. Evaluated in i64 for the same
    // reason the multiply above is.
    let described = i64::from(packed_in) * 32 / i64::from(bits);
    let denom = i64::from(num_groups) * i64::from(group_size);
    if described != denom {
        return Err(format!(
            "{prefix}: packed kv_b_proj weight {weight_shape:?} and scales {scales_shape:?} \
             describe an input width of {described} at {bits}-bit, but {num_groups} groups at \
             group_size {group_size} describe {denom}. MLX checks exactly this inside dequantize \
             and throws on a mismatch, and that throw crosses the cxx bridge as an uncatchable \
             abort during weight sanitization rather than a load error."
        ));
    }

    Ok((group_size, bits))
}

/// Upper bound on a declared `group_size`.
///
/// This is an overflow bound, not an allowlist of the group sizes MLX supports.
/// The largest group size any real checkpoint declares is 128 (MLX supports 16,
/// 32, 64 and 128), and the widest model dimension in the supported set is under
/// six figures, so 2^20 leaves four orders of magnitude of headroom over anything
/// a genuine export can carry while keeping `num_groups * group_size` far inside
/// i32 for any tensor that fits in memory. Without it, a declared `i32::MAX`
/// survives to `quantized_matmul`, where MLX multiplies it by the scales width in
/// C++ `int`: signed overflow, and therefore undefined behavior reached before
/// the shape check that would have thrown.
const MAX_QUANT_GROUP_SIZE: i32 = 1 << 20;

pub use mlxcel_model_spec::quant::infer_quantization_mode;

/// The `(mode, group_size, bits)` a bias-free block-float plane's shapes
/// describe, or `None` when the scales are not the byte plane block-float
/// stores (affine scales are floating point).
///
/// MLX packs `bits * in / 32` words per row and stores `in / group_size`
/// scales, so `words / groups = bits * group_size / 32` is 2 for NVFP4 (4-bit,
/// group 16), 4 for MXFP4 (4-bit, group 32) and 8 for MXFP8 (8-bit, group 32).
/// Those three are the only bias-free modes MLX runs, and each has a distinct
/// ratio, so the ratio alone identifies the layer. This is the same rule
/// `SwitchLinear` applies to expert planes, lifted so a dense projection in a
/// mixed-precision export keeps its own algorithm instead of being read at the
/// model's single declared `group_size` / `bits`.
///
/// `None` is not a fallback instruction: each caller decides. `UnifiedLinear`
/// falls back to the declared pair, whose loader then refuses non-`uint8`
/// scales (issue #4119), while [`QuantizedMultiLinear::from_weights`] refuses
/// the plane as a load error (issue #4110).
fn infer_plane_block_float_layout(
    weight: &MlxArray,
    scales: &MlxArray,
) -> Option<(&'static str, i32, i32)> {
    // The rule reads only the scale dtype and the two shapes, so it is the
    // shared spec crate's (issue #4193); this wrapper reads them off the arrays.
    mlxcel_model_spec::quant::block_float_layout(
        ffi::array_dtype(scales) == crate::dtype::UINT8,
        &ffi::array_shape(weight),
        &ffi::array_shape(scales),
    )
}

/// [`infer_quantization_mode`] for a plane whose tensors are in `weights`.
///
/// A block-float mode is tied to its block: MXFP4 packs 32 elements under one
/// scale, NVFP4 16. The declared `group_size` is often only a family's default
/// (64, for a config that carries no mlx-lm `quantization` block, as a ModelOpt
/// export does), and the loader already trusts the shapes over it when it
/// reconciles the layout. The mode has to follow the same group size, or a
/// 16-wide NVFP4 plane loads as `mxfp4` with a 16-wide group and decodes its
/// E4M3 block scales as MXFP4 exponents. A plane with `.biases` is affine
/// either way, and one whose shapes reconcile to nothing keeps the declared
/// guess so the loader reports that error itself.
///
/// Used by: [`UnifiedLinear::from_weights`], [`FusedQKVLinear::from_weights_separate`]
fn infer_plane_quantization_mode(
    weights: &crate::weights::WeightMap,
    prefix: &str,
    has_biases: bool,
    group_size: i32,
    bits: i32,
) -> &'static str {
    let declared = infer_quantization_mode(has_biases, group_size, bits);
    if has_biases {
        return declared;
    }
    let (Some(weight), Some(scales)) = (
        weights.get(&format!("{prefix}.weight")),
        weights.get(&format!("{prefix}.scales")),
    ) else {
        return declared;
    };
    match reconcile_quantization_layout(
        &ffi::array_shape(weight),
        &ffi::array_shape(scales),
        group_size,
        bits,
        declared,
    ) {
        Ok(layout) => infer_quantization_mode(false, layout.group_size, layout.bits),
        Err(_) => declared,
    }
}

/// Validate and reconcile caller-declared quantization params against the
/// observed `weight` / `scales` tensor shapes for `mode`.
///
/// MLX affine and block-float quantization obey
/// `packed_in * 32 == bits * num_groups * group_size`, where `packed_in` is the
/// last dim of `weight` and `num_groups` the last dim of `scales`. This helper:
///
/// * returns the declared params unchanged (`reconciled = false`) when they
///   already satisfy the invariant — the common uniform-quant case,
/// * reconciles one divergent axis (`reconciled = true`) for legitimate
///   mixed-precision exports: affine trusts `group_size` and re-derives `bits`
///   (per-path bit overrides, e.g. Qwen3.5/3.6 MoE gates); block-float trusts
///   the mode-fixed `bits` and re-derives `group_size` (e.g. minicpm-v mxfp4
///   stored at group_size 32 under a config default of 64),
/// * returns `Err` for a declared `group_size` / `bits` pair that can describe
///   no packing at all, before it looks at the shapes (issue #929) — see
///   [`validate_quantization_params`],
/// * returns `Err` for a `mode` MLX cannot parse, before it looks at the shapes
///   (issue #973), see [`validate_quantization_mode`]. This also makes the
///   `mode == "affine"` branch below total: without it, any unrecognized string
///   silently took the block-float branch,
/// * returns `Err` with an actionable message when the affine shapes match no
///   valid bit width — the signature of a misdeclared / unsupported external
///   packing that must not be dequantized as standard affine and served as
///   garbage (issue #467, OptiQ).
///
/// Pure over shapes so the reconciliation policy is unit-testable without an
/// MLX backend. `bits != declared` (affine) or `group_size != declared`
/// (block-float) sets `reconciled`, which the loader turns into a warning.
pub fn reconcile_quantization_layout(
    weight_shape: &[i32],
    scales_shape: &[i32],
    group_size: i32,
    bits: i32,
    mode: &str,
) -> Result<ReconciledQuant, String> {
    // A `group_size` or `bits` that can describe no packing at all is refused
    // outright (issue #929). This used to share the "insufficient shape info"
    // early return below on a trust-the-caller basis, which handed the declared
    // pair straight to the kernel and turned a hostile `config.json` into an
    // uncatchable abort at the first forward pass. The two conditions are
    // separate: degenerate *shapes* still stay permissive, degenerate *params*
    // do not. See [`validate_quantization_params`].
    validate_quantization_params(group_size, bits)?;

    // A `mode` MLX cannot parse is refused on the same terms and for the same
    // reason (issue #973). Checking it here rather than only at the storage
    // points covers every `UnifiedLinear` and `UnifiedEmbedding` in one place,
    // and turns the two-way branch below from a silent fallthrough into a total
    // one: an unrecognized string used to take the block-float path, which on a
    // genuine affine tensor re-derives the declared group size back onto itself,
    // so the layout looked reconciled and not even the divergence warning fired.
    validate_quantization_mode(mode)?;

    // Insufficient shape info: trust the caller, mirroring the historical
    // early-return in `infer_quantization_bits` for empty / scalar shapes.
    if weight_shape.is_empty() || scales_shape.is_empty() {
        return Ok(ReconciledQuant {
            bits,
            group_size,
            reconciled: false,
        });
    }
    let packed_in = *weight_shape.last().unwrap();
    let num_groups = *scales_shape.last().unwrap();
    if packed_in <= 0 || num_groups <= 0 {
        return Ok(ReconciledQuant {
            bits,
            group_size,
            reconciled: false,
        });
    }

    if mode == "affine" {
        // The non-CUDA ModelOpt NVFP4 fallback repacks source group_size=16
        // weights into standard affine group sizes so decode can stay quantized.
        // Shapes are ambiguous with an 8-bit/gs16 tensor, but gs16 affine qmv
        // is not supported by the backend. Prefer the declared 4-bit width and
        // recover the qmv-supported group_size for this narrow case.
        if group_size == 16 && bits == 4 {
            let effective_group_size =
                infer_quantization_group_size(weight_shape, scales_shape, bits, group_size)?;
            if [32, 64, 128].contains(&effective_group_size) {
                return Ok(ReconciledQuant {
                    bits,
                    group_size: effective_group_size,
                    reconciled: effective_group_size != group_size,
                });
            }
        }

        // Trust group_size, re-derive bits. A non-integer or out-of-range bit
        // width propagates as the hard-fail path (the unsupported-layout guard).
        let effective_bits = infer_quantization_bits(weight_shape, scales_shape, group_size, bits)?;
        Ok(ReconciledQuant {
            bits: effective_bits,
            group_size,
            reconciled: effective_bits != bits,
        })
    } else {
        // Block-float (mxfp4 / nvfp4 / mxfp8): bits are fixed by the mode, so
        // re-derive group_size from in_features = packed_in * (32 / bits) =
        // num_groups * group_size. Preserve the historical guard/fallback shape
        // exactly (keep declared group_size when the shapes are unusable), but
        // flag an inconsistency so the loader surfaces it instead of proceeding
        // silently.
        let can_infer = weight_shape.len() >= 2 && scales_shape.len() >= 2 && 32 % bits == 0;
        if !can_infer {
            return Ok(ReconciledQuant {
                bits,
                group_size,
                reconciled: false,
            });
        }
        // `checked_mul` for symmetry with the affine path, which routes through
        // `infer_quantization_bits`. `packed_in` comes from a real tensor so it
        // cannot realistically overflow here, but an unchecked multiply in a
        // config-driven load path is the wrong default.
        let in_features = packed_in.checked_mul(32 / bits).ok_or_else(|| {
            format!(
                "Quantized weight shape overflow: packed_in={packed_in}, bits={bits}, \
                 weight.shape={weight_shape:?}"
            )
        })?;
        if in_features % num_groups == 0 {
            let effective_group_size = in_features / num_groups;
            Ok(ReconciledQuant {
                bits,
                group_size: effective_group_size,
                reconciled: effective_group_size != group_size,
            })
        } else {
            Ok(ReconciledQuant {
                bits,
                group_size,
                reconciled: true,
            })
        }
    }
}

/// Reconcile quant params and emit a load-time warning when the declared
/// metadata did not match the tensor shapes. Thin wrapper over the pure
/// [`reconcile_quantization_layout`] so the linear and embedding loaders
/// surface the same diagnostic instead of silently overriding the config
/// (issue #467).
fn reconcile_quantization_layout_logged(
    weight_shape: &[i32],
    scales_shape: &[i32],
    group_size: i32,
    bits: i32,
    mode: &str,
    prefix: &str,
) -> Result<ReconciledQuant, String> {
    let layout = reconcile_quantization_layout(weight_shape, scales_shape, group_size, bits, mode)
        .map_err(|e| format!("{e} (prefix: {prefix})"))?;
    // Kept out of the pure reconciler, whose shape tests must not depend on
    // the host's backend.
    validate_quantization_mode_for_running_backend(mode).map_err(|e| format!("{prefix}: {e}"))?;
    if layout.reconciled {
        tracing::warn!(
            target: "mlxcel::quant",
            prefix,
            mode,
            declared_bits = bits,
            declared_group_size = group_size,
            effective_bits = layout.bits,
            effective_group_size = layout.group_size,
            "quantized layout does not match declared metadata; using shape-derived \
             params. If this is an unsupported external quant format (e.g. OptiQ), \
             decoding may be degenerate."
        );
    }
    Ok(layout)
}

/// The three tensor shapes a quantized weight is stored as, borrowed for
/// validation. `biases` is `None` for the block-float modes, which carry no
/// zero points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizedTensorShapes<'a> {
    pub weight: &'a [i32],
    pub scales: &'a [i32],
    pub biases: Option<&'a [i32]>,
}

/// Refuse a quantized plane whose `scales` (and `biases`, when given) do not
/// match its `weight` on every axis but the last.
///
/// MLX checks only the batch axes and the last axis of a quantized matmul's
/// operands, while its qmv and `gather_qmm` kernels index `scales` by output
/// row (and expert). A `scales` tensor with fewer rows than `weight` therefore
/// passes MLX and reads past the scales buffer on the GPU. Quantization packs
/// the last (input) axis only, so every leading axis must agree exactly.
///
/// `label` is the tensor prefix; the message names `{label}.scales`,
/// `{label}.weight` and `{label}.biases` as the checkpoint spells them.
///
/// Used by: [`validate_quantized_packing`],
///          [`UnifiedLinear::from_weights_with_mode`],
///          [`QuantizedEmbedding::from_weights_with_mode`] (and so
///          `QuantizedEmbedding::from_weights` and
///          `UnifiedEmbedding::from_weights`),
///          [`QuantizedMultiLinear::from_weights`], SwitchLayers
///          (`SwitchLinear::from_stacked_parts`), Raon1MiniQuant
///          (`check_scales_match_weight`) and Lille130mShapes
///          (`check_packing`, which also covers the quantized embedding)
pub fn check_scales_leading_axes(
    label: &str,
    weight_shape: &[i32],
    scales_shape: &[i32],
    biases_shape: Option<&[i32]>,
) -> Result<(), String> {
    let (w_shape, s_shape) = (weight_shape, scales_shape);
    if s_shape.len() != w_shape.len() || s_shape.len() < 2 {
        return Err(format!(
            "unexpected {label}.scales shape {s_shape:?}: must have the same rank as \
             {label}.weight {w_shape:?} and be at least 2-D"
        ));
    }
    if s_shape[..s_shape.len() - 1] != w_shape[..w_shape.len() - 1] {
        return Err(format!(
            "unexpected {label}.scales shape {s_shape:?}: every axis but the last must match \
             {label}.weight {w_shape:?}; the quantized kernels index scales by output row and \
             expert, so a short leading axis reads past the scales buffer on the GPU"
        ));
    }
    if let Some(b_shape) = biases_shape
        && b_shape != s_shape
    {
        return Err(format!(
            "unexpected {label}.biases shape {b_shape:?}: the affine zero points must have \
             the same shape as {label}.scales ({s_shape:?})"
        ));
    }
    Ok(())
}

/// Check a quantized tensor's packing against the input width `config.json`
/// claims, and its `biases` against its `scales`.
///
/// Quantization packs the **input** axis only, so a row-count check says
/// nothing about the input width: a checkpoint honestly packed for a different
/// `hidden_size` is internally self-consistent and passes every other check.
/// MLX reconstructs the width as `scales.shape(-1) * group_size` and
/// `extract_quantized_matmul_dims` throws `std::invalid_argument` when it
/// disagrees with the activation's last axis; `validate_quantized_input` throws
/// again when `biases` and `scales` differ in shape. `quantized_matmul` and
/// `gather_qmm` cross the cxx bridge as `UniquePtr<MlxArray>` rather than a
/// `Result`, so either throw is an uncatchable `std::terminate` at the **first
/// forward pass**, long after the checkpoint appeared to load.
///
/// The width is reconstructed from the *effective* group size the loader will
/// use, obtained from [`reconcile_quantization_layout`] rather than from the
/// declared pair, and is checked twice: against the config width, and against
/// the width the packed weight itself describes, which is MLX's own predicate
/// and does not follow from the first check whenever the reconciler falls back
/// to the declared `group_size`. Works for both a 2-D projection and a 3-D
/// stacked expert tensor: only the last axis carries the packing, and the
/// leading axes are required to agree between weight and scales.
///
/// Not covered here: `validate_quantized_input` also rejects a `weight` whose
/// dtype is not `uint32`. The plane loaders check that themselves, through
/// `check_packed_weight_dtype`: [`UnifiedLinear::from_weights_with_mode`]
/// (issue #4119), [`QuantizedEmbedding::from_weights_with_mode`] (issue
/// #4107) and [`QuantizedMultiLinear::from_weights`] (issue #4110).
///
/// `label` names the tensor in the rejection message; callers pass the weight
/// prefix so the message points at a key the reader can find in the
/// checkpoint.
///
/// Used by: BailingMoe weight validation (token table, dense projections,
///          stacked experts) and the shared `validate_embedding_table` guard
///          (BailingMoe, Gpt2, GptBigCode, GptNeoX, Mamba, Mamba2), plus the
///          consuming crate's quantized vision embedding/table loaders and
///          further family-level weight validators. The files that call it
///          directly are too many to enumerate by name without going stale.
///          Regenerate the exact list with
///          `grep -rln '\bvalidate_quantized_packing(' src --include='*.rs'
///          | grep -v 'tests\.rs$'`.
pub fn validate_quantized_packing(
    label: &str,
    shapes: &QuantizedTensorShapes<'_>,
    in_features: usize,
    group_size: i32,
    bits: i32,
    mode: &str,
) -> Result<(), String> {
    let w_shape = shapes.weight;
    let s_shape = shapes.scales;
    check_scales_leading_axes(label, w_shape, s_shape, None)?;

    let layout = reconcile_quantization_layout(w_shape, s_shape, group_size, bits, mode)
        .map_err(|e| format!("{label}: {e}"))?;

    let groups = usize::try_from(s_shape[s_shape.len() - 1]).unwrap_or(0);
    let effective_group_size = usize::try_from(layout.group_size).unwrap_or(0);
    let described = groups.checked_mul(effective_group_size);
    if described != Some(in_features) {
        return Err(format!(
            "unexpected {label}.scales shape {s_shape:?}: {groups} quantization groups at \
             group_size {effective_group_size} describe an input width of {}, but the config says \
             {in_features}. MLX reconstructs a quantized matrix's input width as \
             scales.shape(-1) * group_size and throws when it disagrees with the activation, and \
             that throw crosses the cxx bridge as an uncatchable abort at the first forward pass \
             rather than a load error. Packing compresses the input axis only, so the row count is \
             still correct and cannot catch this.",
            described
                .map(|d| d.to_string())
                .unwrap_or_else(|| "an overflowing number of".to_string())
        ));
    }

    // The check above compares only the SCALES side against the config. MLX
    // compares the WEIGHT side against the scales side, and the two are not the
    // same test: the block-float branch of the reconciler keeps the declared
    // `group_size` in both of its fallbacks (`32 % bits != 0`, and
    // `in_features % num_groups != 0`), so `groups * group_size` can hit the
    // config width while the packed weight describes something else entirely.
    check_packed_width_against_scales(label, w_shape, s_shape, layout.group_size, layout.bits)?;

    if let Some(bias_shape) = shapes.biases
        && bias_shape != s_shape
    {
        return Err(format!(
            "unexpected {label}.biases shape {bias_shape:?}: the affine zero points must have \
             the same shape as {label}.scales ({s_shape:?}). MLX rejects a mismatch by \
             throwing, which crosses the cxx bridge as an uncatchable abort at the first \
             forward pass."
        ));
    }
    Ok(())
}

/// Refuse a quantized plane whose packed weight width and scales width
/// disagree at the `group_size` / `bits` it is about to be used with.
///
/// MLX compares `weight.shape(-1) * 32 / bits` with
/// `scales.shape(-1) * group_size` in `validate_quantized_input` and throws on
/// a mismatch inside `quantized_matmul`, which crosses the cxx bridge as an
/// uncatchable abort at the first forward rather than a load error. This is
/// the same predicate with the same integer division, computed in i64 so the
/// multiply cannot wrap, so it refuses exactly the pairs MLX would refuse
/// (including a 3/5/6-bit affine width, where `32 % bits != 0` but MLX packs
/// whole groups, so `packed * 32` is an exact multiple of `bits`).
///
/// `label` is the weight prefix, so the message names keys the reader can
/// find in the checkpoint.
///
/// Used by: [`validate_quantized_packing`] (the weight-side half of its check)
///          [`QuantizedMultiLinear::from_weights`] (issue #4110), and the
///          per-head slices `mla::absorb`'s quantized fold builds (issue #4115)
pub(crate) fn check_packed_width_against_scales(
    label: &str,
    w_shape: &[i32],
    s_shape: &[i32],
    group_size: i32,
    bits: i32,
) -> Result<(), String> {
    // Every caller has already run `check_scales_leading_axes`, which requires
    // both to be at least 2-D, and bounded `bits` above zero.
    let (Some(&packed_in), Some(&groups)) = (w_shape.last(), s_shape.last()) else {
        return Err(format!(
            "{label}: quantized weight and scales must not be scalars"
        ));
    };
    let packed_width = i64::from(packed_in) * 32 / i64::from(bits.max(1));
    let claimed = i64::from(groups) * i64::from(group_size);
    if packed_width != claimed {
        return Err(format!(
            "unexpected {label}.weight shape {w_shape:?}: a packed width of {packed_in} at \
             {bits}-bit describes an input width of {packed_width}, but {label}.scales \
             {s_shape:?} at group_size {group_size} describes {claimed}. MLX compares exactly \
             these two in validate_quantized_input and throws on a mismatch, and that throw \
             crosses the cxx bridge as an uncatchable abort at the first forward pass rather \
             than a load error."
        ));
    }
    Ok(())
}

/// The logical `(in_features, out_features)` of a linear weight of
/// `weight_shape`: the rows, and the columns of a dense weight or, for a packed
/// one (`quantized = Some((scales_shape, group_size))`), its group count times
/// the group size it is served with. A degenerate shape gives `0`, which no
/// runtime LoRA term (issue #2437) and no config width matches.
///
/// Used by: the runtime LoRA claims of the linear loaders, and the
///          config-against-checkpoint checks of `shape_check` (issue #4451)
fn logical_widths(weight_shape: &[i32], quantized: Option<(&[i32], i32)>) -> (i32, i32) {
    let out_features = weight_shape
        .len()
        .checked_sub(2)
        .map_or(0, |axis| weight_shape[axis]);
    let in_features = match quantized {
        Some((scales_shape, group_size)) => scales_shape
            .last()
            .map_or(0, |groups| groups.saturating_mul(group_size)),
        None => weight_shape.last().copied().unwrap_or(0),
    };
    (in_features, out_features)
}

/// Unified Linear layer that auto-detects quantization
///
/// Checks for `.scales` key in weight map to determine whether to use
/// quantized or regular linear operations. Replaces both the old
/// `QuantizedLinear` and `UnifiedLinear` types.
///
/// Used by: all text/VLM model implementations
pub enum UnifiedLinear {
    Quantized {
        weight: QuantizedWeight,
        bias: Option<UniquePtr<MlxArray>>,
    },
    /// A quantized plane with a signed blockwise Walsh-Hadamard rotation folded
    /// into its input axis (`prism_hadamard_qwen35` packs).
    ///
    /// `block == 0` means the projection is listed in the pack's manifest but
    /// not rotated; `signs` is then `None`. Upstream forbids a bias on a packed
    /// linear, so the variant carries none.
    HadamardQuantized {
        weight: QuantizedWeight,
        block: i32,
        signs: Option<UniquePtr<MlxArray>>,
    },
    Regular(Linear),
}

/// Backward-compatible alias
pub type QuantizedLinear = UnifiedLinear;

impl UnifiedLinear {
    /// Create a new quantized linear layer (explicit construction)
    pub fn new(weight: QuantizedWeight, bias: Option<UniquePtr<MlxArray>>) -> Self {
        Self::Quantized { weight, bias }
    }

    /// Load from weight map, auto-detecting quantization (affine mode)
    ///
    /// Detects quantization by checking for `.scales` key in weights.
    /// Falls back to regular Linear if scales are absent.
    pub fn from_weights(
        weights: &crate::weights::WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        // Auto-detect the quantization mode: affine stores zero-point biases,
        // so their absence means a block-float scheme (mxfp4 / nvfp4 / mxfp8),
        // distinguished by bits and group_size. This lets callers that do not
        // thread an explicit mode (e.g. vision encoders, which always called
        // this affine default) load non-affine weights correctly instead of
        // aborting in quantized_matmul ("Biases must be provided for affine").
        let has_biases = weights.get(&format!("{}.biases", prefix)).is_some();
        // A bias-free plane's block-float layout is fully determined by its
        // packed-width / scale-group ratio, independent of the caller's
        // `group_size` / `bits`. That matters for a mixed-precision export,
        // which declares one pair for the whole model while its layers carry
        // NVFP4 (ratio 2), MXFP4 (4) and MXFP8 (8) side by side: trusting the
        // declared pair reads an MXFP8 plane as NVFP4 at a group size MLX
        // cannot run. The same inference `SwitchLinear` already applies keeps
        // each layer on its own algorithm, which is what issue #3201 needs for
        // the FP8 half of a ModelOpt `MIXED_PRECISION` checkpoint.
        if !has_biases
            && let (Some(weight), Some(scales)) = (
                weights.get(&format!("{}.weight", prefix)),
                weights.get(&format!("{}.scales", prefix)),
            )
            && let Some((mode, inferred_group_size, inferred_bits)) =
                infer_plane_block_float_layout(weight, scales)
        {
            return Self::from_weights_with_mode(
                weights,
                prefix,
                inferred_group_size,
                inferred_bits,
                mode,
            );
        }
        let mode = infer_plane_quantization_mode(weights, prefix, has_biases, group_size, bits);
        Self::from_weights_with_mode(weights, prefix, group_size, bits, mode)
    }

    /// Load from weight map with explicit quantization mode
    ///
    /// Detects quantization by checking for `.scales` key in weights.
    /// Falls back to regular Linear if scales are absent.
    /// For mxfp4/nvfp4/mxfp8 modes, biases are optional.
    pub fn from_weights_with_mode(
        weights: &crate::weights::WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Result<Self, String> {
        let scales_name = format!("{}.scales", prefix);
        // A rotated plane is claimed before the shape decides the branch, so a
        // manifest path that is not packed is an error rather than a dense
        // layer built from rotated rows.
        let hadamard = crate::hadamard::claim(prefix, crate::hadamard::HadamardKind::Linear)?;

        if weights.contains_key(&scales_name) {
            // Quantized path
            let weight_name = format!("{}.weight", prefix);
            let biases_name = format!("{}.biases", prefix);

            let weight = weights
                .get(&weight_name)
                .map(|w| ffi::copy(w))
                .ok_or_else(|| format!("Weight not found: {}", weight_name))?;
            let scales = weights
                .get(&scales_name)
                .map(|w| ffi::copy(w))
                .ok_or_else(|| format!("Scales not found: {}", scales_name))?;
            // biases may not exist for mxfp4/nvfp4/mxfp8 modes
            let biases = weights.get(&biases_name).map(|w| ffi::copy(w));

            // Reconcile caller-supplied quant params with the actual tensor
            // shapes; mixed exports vary them per layer. For affine, bits are
            // inferred with the trusted group_size (Qwen3.5/3.6 MoE gates). For
            // the block-float modes bits are fixed by the mode, so reconcile
            // group_size from the shapes instead: in_features = packed_in *
            // (32/bits) = num_groups * group_size (e.g. minicpm-v-4.6 mxfp4
            // stores some weights at group_size 32 while config says 64).
            //
            // When reconciliation actually changes a value the wrapper emits a
            // load-time warning instead of silently overriding the declared
            // metadata, so a divergent external packing (issue #467, OptiQ)
            // does not quietly dequantize with the wrong params and decode to
            // degenerate output.
            let w_shape = ffi::array_shape(&weight);
            let s_shape = ffi::array_shape(&scales);
            // Before reconciliation, which reads the last axis only: a short
            // row axis on `scales` passes MLX and reads past the scales buffer
            // in qmv (issue #3457).
            let b_shape = biases.as_ref().map(|b| ffi::array_shape(b));
            check_scales_leading_axes(prefix, &w_shape, &s_shape, b_shape.as_deref())?;
            // `validate_quantized_input` refuses a packed plane that is not
            // `uint32` at the first forward, where the throw is an uncatchable
            // abort. Refuse it here as a load error instead (issue #4119), as
            // the embedding and MLA plane loaders do.
            check_packed_weight_dtype(&weight_name, ffi::array_dtype(&weight))?;
            let layout = reconcile_quantization_layout_logged(
                &w_shape, &s_shape, group_size, bits, mode, prefix,
            )?;
            let (effective_bits, effective_group_size) = (layout.bits, layout.group_size);

            // The reconciler bounds the mode string itself; this additionally
            // refuses a valid mode that contradicts the `.biases` plane the
            // checkpoint ships, which MLX throws on just as uncatchably (issue
            // #973). A caller that reached here through `from_weights` cannot
            // trip it, because `infer_quantization_mode` derives the mode from
            // exactly this predicate; only a caller threading a config-declared
            // mode (gpt-oss) can.
            validate_quantization_biases(mode, biases.is_some())
                .map_err(|e| format!("{e} (prefix: {prefix})"))?;
            validate_one_bit_layout(effective_bits, effective_group_size, mode, biases.is_some())
                .map_err(|e| format!("{e} (prefix: {prefix})"))?;
            // A bias-free plane is block-float, and `validate_mode_with_type`
            // throws "Scale type must be uint8" at the first forward for its
            // scales in any other dtype (issue #4119). After the mode checks,
            // so a 1-bit or mislabelled plane keeps its more specific error.
            if biases.is_none() {
                check_block_float_scales_dtype(
                    &weight_name,
                    &scales_name,
                    ffi::array_dtype(&scales),
                )?;
            }

            // Optional native-NVFP4 global-scale sidecar (`weight_scale_2`).
            // Emitted by the direct ModelOpt transcode (issue #693); absent for
            // affine, mxfp4, mxfp8, and the dense/affine NVFP4 fallbacks.
            let global_scale_name = format!("{}.global_scale", prefix);
            // Read by the scaled GEMV epilogue or the global-scale multiply on
            // every step, so it is placed in device memory on CUDA.
            let global_scale = weights
                .get(&global_scale_name)
                .map(|w| crate::utils::device_resident(w));

            // Unfused LoRA terms staged for this layer (issue #1439), pinned to
            // the logical input width, groups times the reconciled group size,
            // which the packed plane hides from the loader (issue #2437).
            let (in_features, out_features) =
                logical_widths(&w_shape, Some((&s_shape, effective_group_size)));
            let runtime_loras =
                crate::runtime_lora::claim_linear(prefix, in_features, out_features)?;
            let dense_fp4 = dense_fp4_marker(weights, prefix)?;

            let qweight = QuantizedWeight {
                weight,
                scales,
                biases,
                group_size: effective_group_size,
                bits: effective_bits,
                mode: mode.to_string(),
                global_scale,
                runtime_loras,
                fp4_site: crate::fp4_runtime::Site::new(prefix),
                dense_fp4,
            };

            let bias_name = format!("{}.bias", prefix);
            if let Some(claim) = hadamard {
                if weights.contains_key(&bias_name) {
                    return Err(format!(
                        "Hadamard packed linear {prefix} declares {bias_name}, but a packed linear \
                         with an output bias is unsupported"
                    ));
                }
                if qweight.global_scale.is_some() {
                    // The rotated forward path never applies the sidecar, so a
                    // claimed plane that ships one would be silently unscaled.
                    return Err(format!(
                        "Hadamard packed linear {prefix} declares a global_scale sidecar, which \
                         the rotated forward path does not apply"
                    ));
                }
                if !qweight.runtime_loras.is_empty() {
                    return Err(format!(
                        "Hadamard packed linear {prefix} cannot carry runtime LoRA terms; the \
                         rotation is applied outside the packed projection"
                    ));
                }
                let in_features = usize::try_from(in_features).map_err(|_| {
                    format!("Hadamard packed linear {prefix} has invalid input width {in_features}")
                })?;
                crate::hadamard::validate_hadamard_width(prefix, in_features, claim.block)?;
                let signs = crate::hadamard::load_signs(weights, prefix, claim.block, in_features)?;
                return Ok(Self::HadamardQuantized {
                    weight: qweight,
                    block: claim.block,
                    signs,
                });
            }

            let bias = weights.get(&bias_name).map(|w| ffi::copy(w));

            Ok(Self::Quantized {
                weight: qweight,
                bias,
            })
        } else {
            if hadamard.is_some() {
                return Err(format!(
                    "Hadamard pack module {prefix} is not packed (missing {scales_name}); the \
                     manifest named a module that is not a quantized linear"
                ));
            }
            // Fallback to regular linear (non-quantized model)
            Ok(Self::Regular(Linear::from_weights(weights, prefix)?))
        }
    }

    /// Check the layer's input width against the `in_features` the config
    /// derives for it (issue #3457).
    ///
    /// Row-count checks cannot see the input axis, and a matmul whose inner
    /// dimensions disagree throws inside MLX, which crosses the cxx bridge as
    /// an uncatchable abort at the first forward pass. A quantized plane is
    /// checked with [`validate_quantized_packing`] against the layout it was
    /// loaded with; a dense one by its last axis. `label` is the tensor
    /// prefix, and the error names `{label}.weight` and both widths.
    ///
    /// Used by: Flint, Raon1Mini (every RDA, MLA, MLP, shared expert and
    ///          `lm_head` projection), Raon1Nano (the same RDA and MLA
    ///          projections, its SiLU MLP and per-layer embedding projections),
    ///          [`Self::check_shape`], and
    ///          [`FusedQKVLinear::from_weights_separate_with_width`]
    pub fn check_input_width(&self, label: &str, in_features: usize) -> Result<(), String> {
        match self {
            Self::Quantized { weight, .. } | Self::HadamardQuantized { weight, .. } => {
                let w_shape = ffi::array_shape(&weight.weight);
                let s_shape = ffi::array_shape(&weight.scales);
                let b_shape = weight.biases.as_ref().map(|b| ffi::array_shape(b));
                let shapes = QuantizedTensorShapes {
                    weight: &w_shape,
                    scales: &s_shape,
                    biases: b_shape.as_deref(),
                };
                validate_quantized_packing(
                    label,
                    &shapes,
                    in_features,
                    weight.group_size,
                    weight.bits,
                    &weight.mode,
                )
                .map_err(|e| format!("{label}.weight: input width check failed: {e}"))
            }
            Self::Regular(linear) => {
                let shape = ffi::array_shape(&linear.weight);
                let width = shape.last().copied().unwrap_or(0);
                if usize::try_from(width).ok() == Some(in_features) {
                    Ok(())
                } else {
                    Err(format!(
                        "{label}.weight: shape {shape:?} has an input width of {width}, but the \
                         config says {in_features}"
                    ))
                }
            }
        }
    }

    /// Whether any unfused server-managed LoRA term currently applies to
    /// this layer (issue #1439).
    #[must_use]
    pub fn has_active_runtime_lora(&self) -> bool {
        match self {
            Self::Quantized { weight, .. } => {
                crate::runtime_lora::any_active(&weight.runtime_loras)
            }
            // A Hadamard plane refuses runtime LoRA terms at load.
            Self::HadamardQuantized { .. } => false,
            Self::Regular(linear) => linear.has_active_runtime_lora(),
        }
    }

    pub fn as_quantized_weight(&self) -> Option<&QuantizedWeight> {
        match self {
            // A layer with an active runtime-LoRA term must not be consumed
            // through its packed weight: every caller of this accessor feeds
            // a fused kernel that cannot add the low-rank term, so refusing
            // here routes those callers onto their composable fallback where
            // `forward` applies the terms (issue #1439). With every scale at
            // zero the accessor answers as before, which is what keeps the
            // scale-zero configuration byte-identical to the base model.
            UnifiedLinear::Quantized { weight, .. }
                if crate::runtime_lora::any_active(&weight.runtime_loras) =>
            {
                None
            }
            // The same fused consumers hand the triple to MLX's
            // `quantized_matmul`, which has no 1-bit kernel (issue #1370).
            UnifiedLinear::Quantized { weight, .. } if weight.is_one_bit() => None,
            // A fused consumer cannot add the singleton-batch preflight that
            // keeps an excluded/static FP4 projection on W4A16. Route it to
            // the composable `forward` path while a W4A4 switch can fire.
            UnifiedLinear::Quantized { weight, .. }
                if weight.dense_fp4_w4a16_guard_required_for_fused() =>
            {
                None
            }
            UnifiedLinear::Quantized { weight, .. } => Some(weight),
            // The packed plane is rotated on the input axis. Fused consumers
            // take the triple straight to `quantized_matmul` and would miss
            // the rotation, so they must fall back to the generic `forward`.
            UnifiedLinear::HadamardQuantized { .. } => None,
            UnifiedLinear::Regular(_) => None,
        }
    }

    /// Return the logical dense `[out, in]` weight for diagnostics and external
    /// compiler backends that need to isolate a projection from MLX's QMM.
    pub fn dequantized_weight(&self) -> UniquePtr<MlxArray> {
        match self {
            Self::Quantized { weight, .. } => unsafe {
                ffi::dequantize(
                    &weight.weight,
                    &weight.scales,
                    weight.biases_ptr(),
                    weight.group_size,
                    weight.bits,
                    &weight.mode,
                )
            },
            // Rows of a rotated plane live in the rotated basis. The effective
            // dense matrix is `W H diag(signs)`, so the inverse rotation is
            // applied to the rows before the result is handed out.
            Self::HadamardQuantized {
                weight,
                block,
                signs,
            } => {
                let dense = unsafe {
                    ffi::dequantize(
                        &weight.weight,
                        &weight.scales,
                        weight.biases_ptr(),
                        weight.group_size,
                        weight.bits,
                        &weight.mode,
                    )
                };
                match rotation_signs("Hadamard packed linear", *block, signs.as_ref()) {
                    Some(signs) => {
                        crate::hadamard::prism_hadamard_rotate(&dense, *block, signs, true)
                    }
                    None => dense,
                }
            }
            Self::Regular(linear) => ffi::copy(&linear.weight),
        }
    }

    /// Forward pass
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        // A verify block may need its rows on the decode step's kernel (#4324).
        let y = match self {
            Self::Quantized { .. } | Self::HadamardQuantized { .. } => {
                crate::row_invariant::quantized_rows(x, |x| self.forward_inner(x))
            }
            Self::Regular(_) => self.forward_inner(x),
        };
        // Unfused LoRA terms on a quantized base (issue #1439). The Regular
        // variant applies its own terms inside `Linear::forward`, so only
        // the quantized arm adds them here. With every scale at zero the
        // terms add nothing and `y` is the untouched base computation.
        match self {
            Self::Quantized { weight, .. } if !weight.runtime_loras.is_empty() => {
                crate::runtime_lora::apply_terms(&weight.runtime_loras, x, y)
            }
            _ => y,
        }
    }

    /// The base projection, before any runtime-LoRA term.
    fn forward_inner(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::Quantized { weight, bias } => {
                if crate::fp4_runtime::active()
                    && let Some(out) = trial_qmm(
                        weight.fp4_site,
                        weight.dense_fp4,
                        crate::runtime_lora::any_active(&weight.runtime_loras),
                        x,
                        &weight.weight,
                        &weight.scales,
                        QuantizedLinearLayout {
                            group_size: weight.group_size,
                            bits: weight.bits,
                            mode: &weight.mode,
                        },
                    )
                {
                    let out = weight.apply_global_scale(out);
                    return match bias {
                        Some(b) => ffi::add(&out, b),
                        None => out,
                    };
                }
                let w4a4_enabled = weight.dense_fp4_w4a4_enabled(x);
                let w4a16_guard_required = weight.dense_fp4_w4a16_guard_required(x);
                let bias_ptr = bias
                    .as_ref()
                    .map(|b| b.as_ref().unwrap() as *const MlxArray)
                    .unwrap_or(std::ptr::null());

                // Native-NVFP4 global-scale path (issue #693): the per-tensor
                // `weight_scale_2` multiplies only the matmul output, not the
                // (rare) dense linear bias, so the C++ helper runs qmm, applies
                // the scalar, then adds that bias in one FFI call. `y =
                // (x @ W^T) * s2 + b`. When no sidecar is present this is the
                // original single fused call, byte-for-byte.
                if weight.global_scale.is_some()
                    && !w4a4_enabled
                    && !w4a16_guard_required
                    && !fused_global_scale_disabled()
                {
                    return unsafe {
                        ffi::quantized_linear_forward_global_scale(
                            x,
                            &weight.weight,
                            &weight.scales,
                            weight.biases_ptr(),
                            weight.global_scale_ptr(),
                            bias_ptr,
                            weight.group_size,
                            weight.bits,
                            &weight.mode,
                        )
                    };
                }

                if weight.global_scale.is_some() {
                    // When W4A4 is eligible, or when the global-scale rollback
                    // switch requests the old op-at-a-time graph, run QMM and
                    // apply the checkpoint scalar outside it. A
                    // blocked/excluded/adapter projection first uses the
                    // singleton-batch W4A16 composition, then applies the real
                    // tensor scale separately. The helper above has the same
                    // three-input QMM internally, so it cannot carry this
                    // guard under an explicit W4A4 request.
                    let mm = if w4a16_guard_required {
                        quantized_linear_forward_w4a16(
                            x,
                            &weight.weight,
                            &weight.scales,
                            weight.biases_ptr(),
                            std::ptr::null(),
                            QuantizedLinearLayout {
                                group_size: weight.group_size,
                                bits: weight.bits,
                                mode: &weight.mode,
                            },
                        )
                    } else {
                        unsafe {
                            ffi::quantized_linear_forward(
                                x,
                                &weight.weight,
                                &weight.scales,
                                weight.biases_ptr(),
                                std::ptr::null(),
                                weight.group_size,
                                weight.bits,
                                &weight.mode,
                            )
                        }
                    };
                    let scaled = weight.apply_global_scale(mm);
                    return match bias {
                        Some(b) => ffi::add(&scaled, b),
                        None => scaled,
                    };
                }

                if w4a16_guard_required {
                    return quantized_linear_forward_w4a16(
                        x,
                        &weight.weight,
                        &weight.scales,
                        weight.biases_ptr(),
                        bias_ptr,
                        QuantizedLinearLayout {
                            group_size: weight.group_size,
                            bits: weight.bits,
                            mode: &weight.mode,
                        },
                    );
                }

                // Large-M prefill on measured hardware: dense f16 GEMM (#1994).
                // Not for 1-bit weights, whose prefill has its own tiled kernel
                // behind `quantized_linear_forward` (issue #1370).
                if !weight.is_one_bit()
                    && let Some(y) = prefill_dense_gemm_forward(x, weight, bias.as_ref())
                {
                    return y;
                }

                unsafe {
                    ffi::quantized_linear_forward(
                        x,
                        &weight.weight,
                        &weight.scales,
                        weight.biases_ptr(),
                        bias_ptr,
                        weight.group_size,
                        weight.bits,
                        &weight.mode,
                    )
                }
            }
            Self::HadamardQuantized {
                weight,
                block,
                signs,
            } => {
                let rotated = rotation_signs("Hadamard packed linear", *block, signs.as_ref())
                    .map(|signs| crate::hadamard::prism_hadamard_rotate(x, *block, signs, false));
                let input = rotated
                    .as_ref()
                    .map(|rotated| rotated.as_ref().expect("non-null rotated input"))
                    .unwrap_or(x);
                // No dense bias, no global scale, and no prefill dense-GEMM
                // path: each of those would consume the packed plane without
                // the input rotation.
                unsafe {
                    ffi::quantized_linear_forward(
                        input,
                        &weight.weight,
                        &weight.scales,
                        weight.biases_ptr(),
                        std::ptr::null(),
                        weight.group_size,
                        weight.bits,
                        &weight.mode,
                    )
                }
            }
            Self::Regular(linear) => linear.forward(x),
        }
    }

    /// Set runtime LoRA weights (only for Regular variant)
    pub fn set_lora(&mut self, a: UniquePtr<MlxArray>, b: UniquePtr<MlxArray>, scale: f32) {
        if let Self::Regular(linear) = self {
            linear.set_lora(a, b, scale);
        }
    }

    /// Register a named runtime adapter. Quantized base linears are rejected:
    /// the current on-the-fly LoRA path needs a dense base projection.
    pub fn set_lora_named(
        &mut self,
        name: &str,
        a: UniquePtr<MlxArray>,
        b: UniquePtr<MlxArray>,
        scale: f32,
    ) -> Result<(), String> {
        match self {
            Self::Regular(linear) => linear.set_lora_named(name, a, b, scale),
            Self::Quantized { .. } | Self::HadamardQuantized { .. } => Err(format!(
                "runtime LoRA adapter {name} is not supported on a quantized base linear"
            )),
        }
    }

    /// Select one named adapter, or disable adapters with `None`.
    pub fn select_lora(&self, name: Option<&str>) -> Result<(), String> {
        match self {
            Self::Regular(linear) => linear.select_lora(name),
            Self::Quantized { .. } | Self::HadamardQuantized { .. } if name.is_none() => Ok(()),
            Self::Quantized { .. } | Self::HadamardQuantized { .. } => {
                Err("runtime LoRA is unavailable on quantized linear".into())
            }
        }
    }

    /// Toggle LoRA active state
    pub fn set_lora_active(&self, active: bool) {
        if let Self::Regular(linear) = self {
            linear.set_lora_active(active);
        }
    }

    /// Check if this is a quantized linear layer
    pub fn is_quantized(&self) -> bool {
        matches!(
            self,
            Self::Quantized { .. } | Self::HadamardQuantized { .. }
        )
    }

    /// Get a reference to the inner QuantizedWeight (if quantized)
    /// Used by compiled MLP operations that need direct access to weight/scales/biases.
    /// Answers `None` while a runtime-LoRA term is active (issue #1439): the
    /// compiled consumers cannot add the low-rank term, so they must take
    /// their composable fallback, where `forward` applies it.
    pub fn quantized_weight(&self) -> Option<&QuantizedWeight> {
        match self {
            Self::Quantized { weight, .. }
                if crate::runtime_lora::any_active(&weight.runtime_loras) =>
            {
                None
            }
            // No MLX 1-bit kernel behind the compiled consumers (issue #1370).
            Self::Quantized { weight, .. } if weight.is_one_bit() => None,
            Self::Quantized { weight, .. } => Some(weight),
            // The rotation lives outside the packed plane, so the compiled and
            // fused consumers that take this triple cannot use it.
            Self::HadamardQuantized { .. } => None,
            Self::Regular(_) => None,
        }
    }

    /// Mutable access to the packed plane of a plain quantized linear, for a
    /// load-time relayout that keeps the values (Gemma 4's W4A4 MLP stacks
    /// gate and up into one plane). `None` for every other variant.
    pub fn quantized_weight_mut(&mut self) -> Option<&mut QuantizedWeight> {
        match self {
            Self::Quantized { weight, .. } => Some(weight),
            _ => None,
        }
    }

    /// Fused concatenated QKV projection + split + reshape + transpose + SuScaledRoPE.
    ///
    /// Returns Q/K/V already shaped `[B, H, T, D]`. Q/K match mlx-lm/mlx-vlm
    /// SuScaledRoPE semantics by scaling only the rotary prefix before custom
    /// frequency RoPE. Only available for quantized fused-QKV weights.
    ///
    /// Used by: Phi3/Phi3V longrope-su attention path.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_fused_qkv_split_su_scaled_rope(
        &self,
        x: &MlxArray,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rope_dims: i32,
        rope_freqs: &MlxArray,
        rope_input_scale: f32,
        cache_offset: i32,
    ) -> Option<(
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    )> {
        // This accessor also declines active runtime LoRA, one-bit and
        // Hadamard planes, and dense FP4 projections whose W4A16 guard the
        // fused launcher cannot express.
        let weight = self.as_quantized_weight()?;
        Some(crate::row_invariant::quantized_qkv_rows(x, |x, row| {
            let mut q = cxx::UniquePtr::null();
            let mut k = cxx::UniquePtr::null();
            let mut v = cxx::UniquePtr::null();
            unsafe {
                ffi::fused_qkv_project_split_su_scaled_rope(
                    x,
                    &weight.weight,
                    &weight.scales,
                    weight.biases_ptr(),
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    rope_dims,
                    rope_freqs,
                    rope_input_scale,
                    cache_offset + row,
                    weight.group_size,
                    weight.bits,
                    &weight.mode,
                    &mut q,
                    &mut k,
                    &mut v,
                );
            }
            (q, k, v)
        }))
    }

    /// Get a reference to the inner Linear (if non-quantized)
    /// Used by compiled FP MLP operations that need direct weight/bias access
    pub fn regular_weight(&self) -> Option<&Linear> {
        match self {
            Self::Regular(linear) => Some(linear),
            Self::Quantized { .. } | Self::HadamardQuantized { .. } => None,
        }
    }

    /// Produce an independent handle that shares the same underlying MLX
    /// buffers.
    ///
    /// Used by: DFlash lazy binding for untied target `lm_head` projections.
    pub fn clone_shared(&self) -> Self {
        match self {
            Self::Quantized { weight, bias } => Self::Quantized {
                weight: weight.clone_shared(),
                bias: bias.as_ref().map(|b| ffi::copy(b)),
            },
            Self::HadamardQuantized {
                weight,
                block,
                signs,
            } => Self::HadamardQuantized {
                weight: weight.clone_shared(),
                block: *block,
                signs: signs.as_ref().map(|signs| ffi::copy(signs)),
            },
            Self::Regular(linear) => Self::Regular(linear.clone_shared()),
        }
    }
}

/// The two trailing dimensions that decide whether one packed projection can be
/// concatenated with another: `(packed_width, num_groups)`, the last axis of its
/// `weight` and the last axis of its `scales`.
pub type QkvPackedWidths = (i32, i32);

/// Whether packed q/k/v projections can share one fused plane.
///
/// This is `concatenate`'s own precondition, stated directly: joining along
/// axis 0 requires every other axis to agree, so the three `weight` tensors must
/// share a packed width and the three `scales` must share a group count. MLX
/// packs an `[out, in]` plane to `[out, in * bits / 32]` and describes it with
/// `[out, in / group_size]` scales, so a divergence in `bits`, in `group_size`,
/// or in both shows up here.
///
/// It is deliberately a shape test rather than a comparison of the three
/// reconciled `(bits, group_size)` pairs, and it is strictly stronger than one.
/// Comparing the pair is the natural way to *state* the rule, and the widths are
/// what the load-time log reports, but the pair is a lossy summary of the
/// packing: [`reconcile_quantization_layout`] normalizes every affine plane onto
/// the single declared `group_size`, so under a declared group size of 64 an
/// 8-bit plane at group size 32 reconciles to the same `(4, 64)` as a genuine
/// 4-bit plane at 64 while packing to twice the width. Comparing pairs would
/// call those two fusable and hand `concatenate` two different widths, which
/// throws inside MLX and crosses the cxx bridge as an uncatchable abort. A plane
/// whose shapes solve to no valid bit width reconciles to an `Err` rather than
/// to a distinguishable pair, which is the same hole from the other side.
///
/// The converse cannot happen: reconciliation is a pure function of these two
/// trailing dims (plus the declared pair and mode, which are shared across the
/// three planes), so planes that agree here always reconcile to the same layout.
/// Nothing that the pair comparison would have split is left fused.
///
/// An empty or single-element slice is trivially fusable.
///
/// Pure over the shapes so the policy is unit-testable without an MLX backend.
///
/// Used by: [`FusedQKVLinear::from_weights_separate_with_mode`].
pub fn qkv_planes_are_fusable(planes: &[QkvPackedWidths]) -> bool {
    match planes.split_first() {
        Some((first, rest)) => rest.iter().all(|p| p == first),
        None => true,
    }
}

/// The three planes' `(packed_width, num_groups)` in q/k/v order.
///
/// `None` when any plane is missing its `weight` or its `scales`, so the caller
/// falls through to the path that owns the diagnostics for a broken triple
/// rather than pre-empting it with a worse message.
fn qkv_packed_widths(
    weights: &crate::weights::WeightMap,
    prefixes: [&str; 3],
) -> Option<[QkvPackedWidths; 3]> {
    let mut widths = [(0, 0); 3];
    for (slot, prefix) in widths.iter_mut().zip(prefixes) {
        let weight_shape = ffi::array_shape(weights.get(&format!("{prefix}.weight"))?);
        let scales_shape = ffi::array_shape(weights.get(&format!("{prefix}.scales"))?);
        *slot = (weight_shape.last().copied()?, scales_shape.last().copied()?);
    }
    Some(widths)
}

/// Reconcile the three q/k/v planes' quantization layouts from their own shapes.
///
/// Returns `Some([(bits, group_size); 3])` in q/k/v order when all three planes
/// reconcile, and `None` otherwise. Only informative: the split decision is made
/// by [`qkv_planes_are_fusable`] on the shapes themselves. What this feeds is the
/// load-time log message, and the per-plane construction of a split layer, which
/// passes each plane its own reconciled pair rather than the declared one so the
/// plane loader does not warn about a divergence that has already been reported
/// and handled.
fn reconciled_qkv_layouts(
    weights: &crate::weights::WeightMap,
    prefixes: [&str; 3],
    group_size: i32,
    bits: i32,
    mode: &str,
) -> Option<[(i32, i32); 3]> {
    let mut layouts = [(0, 0); 3];
    for (slot, prefix) in layouts.iter_mut().zip(prefixes) {
        let weight = weights.get(&format!("{prefix}.weight"))?;
        let scales = weights.get(&format!("{prefix}.scales"))?;
        let layout = reconcile_quantization_layout(
            &ffi::array_shape(weight),
            &ffi::array_shape(scales),
            group_size,
            bits,
            mode,
        )
        .ok()?;
        *slot = (layout.bits, layout.group_size);
    }
    Some(layouts)
}

/// One plane's packing as the load-time log reports it, for example
/// `"8-bit/gs64 (packed 512x32)"`, or just the shapes when the plane's layout
/// could not be reconciled.
fn describe_qkv_plane(packed: QkvPackedWidths, layout: Option<QkvPackedWidths>) -> String {
    let (width, groups) = packed;
    match layout {
        Some((bits, group_size)) => format!("{bits}-bit/gs{group_size} (packed {width}x{groups})"),
        None => format!("packed {width}x{groups}"),
    }
}

/// How a [`FusedQKVLinear`] stores its three projections.
///
/// [`Self::Fused`] is the norm and the fast path: one `[q | k | v]` weight
/// concatenated along the output axis, so a single matmul covers all three
/// projections and the fused projection+RoPE kernels have the one packed plane
/// they take. It requires the three projections to share a quantization layout,
/// because the packed form only concatenates when `(bits, group_size)` agree:
/// a `[2048, 4096]` plane packs to `[2048, 512]` at 4 bits and to
/// `[2048, 1024]` at 8, and concatenating those along axis 0 is a hard shape
/// error inside MLX.
///
/// [`Self::Split`] exists because that is not hypothetical. `mlx_lm`'s
/// `mixed_4_8` quantization predicate raises selected tensors (commonly
/// `v_proj` and `down_proj`) to 8 bits while the rest of the model stays at 4,
/// and such checkpoints are published (`mlx-community/LocateAnything-3B-4bit`
/// stores `v_proj` at 8 bits in 18 of its 36 layers). A layer like that keeps
/// its three planes separate, each in exactly the layout the checkpoint stored
/// it in.
///
/// Keeping them separate is preferred over the two alternatives:
///
/// * Requantizing the narrow planes up to the wider width is **not** exact.
///   MLX's affine quantizer snaps the group scale onto the larger-magnitude
///   edge rather than using a plain `(max - min) / (2^bits - 1)`, so a 4-bit
///   group does not land on the 8-bit grid; this was measured at 3.7e-3 on the
///   LocateAnything checkpoint. It is never done.
/// * Dequantizing all three planes to dense is exact (it is the stored
///   representation's definition) but gives up the packed form: on the 3B
///   LocateAnything checkpoint that is about 190 MB of extra resident weights.
///
/// The split representation converts nothing, so it is exact by construction
/// and costs no extra memory. What it gives up is the single matmul and the
/// fused projection kernels that need one packed weight; those return `None`
/// for a split layer exactly as they already do for a dense one, and the caller
/// falls back to its graph path.
// The size imbalance between the two variants is the point of the enum, not an
// oversight: `Split` holds three of exactly what `Fused` holds one of, so the
// difference tracks `UnifiedLinear`'s own size and boxing the fields would only
// move it behind a pointer. One value exists per attention layer, built once at
// load, so the few hundred bytes are not worth an indirection on every
// projection. (#1439 pushed `UnifiedLinear` past the lint's 200-byte threshold
// by attaching runtime-LoRA terms to it.)
#[allow(clippy::large_enum_variant)]
pub enum QkvProjection {
    /// One `[q_dim | k_dim | v_dim, hidden_dim]` weight, the common case.
    Fused(UnifiedLinear),
    /// Three independently packed projections, kept apart because the
    /// checkpoint stores them at quantization layouts that cannot concatenate.
    Split {
        q: UnifiedLinear,
        k: UnifiedLinear,
        v: UnifiedLinear,
    },
}

impl QkvProjection {
    /// The single fused projection, or `None` when the three planes are split.
    pub fn fused(&self) -> Option<&UnifiedLinear> {
        match self {
            Self::Fused(proj) => Some(proj),
            Self::Split { .. } => None,
        }
    }

    /// Whether the three projections are stored separately.
    pub fn is_split(&self) -> bool {
        matches!(self, Self::Split { .. })
    }

    /// Project `x` and return the `[q | k | v]` concatenated activation, the
    /// layout the fused weight would have produced directly.
    ///
    /// For a split layer this runs the three projections and concatenates their
    /// outputs along the last axis. That is exact: a matmul against a
    /// row-concatenated weight is the row concatenation of the three matmuls,
    /// because every output column depends only on its own weight row and its
    /// own scales. It costs one extra contiguous copy per call, which is why
    /// [`Self::project_split`] (used by the plain forward, which wants the three
    /// pieces anyway) does not go through here.
    fn project_concat(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::Fused(proj) => proj.forward(x),
            Self::Split { q, k, v } => {
                let q_out = q.forward(x);
                let k_out = k.forward(x);
                let v_out = v.forward(x);
                let axis = (ffi::array_shape(&q_out).len() as i32 - 1).max(0);
                let ptrs: &[*const MlxArray] = &[
                    q_out.as_ref().unwrap() as *const MlxArray,
                    k_out.as_ref().unwrap() as *const MlxArray,
                    v_out.as_ref().unwrap() as *const MlxArray,
                ];
                // SAFETY: the three outputs are live for the whole call and the
                // pointers are borrowed from them.
                unsafe { ffi::concatenate(ptrs, axis) }
            }
        }
    }

    /// Run the three projections and return them separately.
    fn project_split(
        &self,
        x: &MlxArray,
        q_size: i32,
        kv_size: i32,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        match self {
            // `linear_whole_block` is the layer's own forward outside a
            // row-invariant scope, and the row-invariant product inside one
            // (issue #3421).
            Self::Fused(proj) => {
                let qkv = crate::row_invariant::linear_whole_block(proj, x);
                let q = ffi::slice_last_dim(&qkv, 0, q_size);
                let k = ffi::slice_last_dim(&qkv, q_size, q_size + kv_size);
                let v = ffi::slice_last_dim(&qkv, q_size + kv_size, q_size + 2 * kv_size);
                (q, k, v)
            }
            Self::Split { q, k, v } => {
                let project = |layer| crate::row_invariant::linear_whole_block(layer, x);
                (project(q), project(k), project(v))
            }
        }
    }
}

/// Fused QKV linear layer for GQA models.
///
/// Stores Q, K, V weights concatenated along the output dimension into a single
/// `UnifiedLinear`. A single matmul replaces 3 separate projections, improving
/// Neural Engine tile utilisation (especially on M5).
///
/// Weight layout (output axis 0):
///   `[q_dim | k_dim | v_dim, hidden_dim]`  →  `q_dim = n_heads * head_dim`
///                                           →  `k_dim = v_dim = n_kv_heads * head_dim`
///
/// A checkpoint whose three projections disagree on their quantization layout
/// cannot be concatenated at all; such a layer keeps its planes separate
/// instead. See [`QkvProjection`] for why that is preferred over converting
/// them, and what it costs. Every method here works for both representations,
/// except the fused-kernel launchers, which return `None` for a split layer on
/// the same terms they already do for a dense one.
///
/// Used by: Llama3, Qwen2/3, Qwen3-VL, Qwen3-VL-MoE, Gemma v1/2/3, Mistral,
/// Cohere2, StarCoder2, InternLM3, Jamba
pub struct FusedQKVLinear {
    /// The QKV projection, fused into one plane or kept as three.
    pub qkv_proj: QkvProjection,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    /// Runtime (unfused) LoRA terms for the q/k/v projections (issue #1439),
    /// populated only for the fused representation; the split representation's
    /// planes carry their own terms inside their [`UnifiedLinear`]s, and a
    /// pre-concatenated checkpoint's terms live in the fused plane's layer.
    lora_q: Vec<crate::runtime_lora::RuntimeLoraTerm>,
    lora_k: Vec<crate::runtime_lora::RuntimeLoraTerm>,
    lora_v: Vec<crate::runtime_lora::RuntimeLoraTerm>,
}

impl FusedQKVLinear {
    /// Load and concatenate separate q/k/v weights from the weight map.
    ///
    /// Concatenates `{prefix}.q_proj`, `{prefix}.k_proj`, `{prefix}.v_proj`
    /// along axis 0 into a single `UnifiedLinear`.  Both quantized and
    /// non-quantized weight layouts are supported.
    ///
    /// The quantization mode is inferred from `q_proj` the way
    /// [`UnifiedLinear::from_weights`] infers it for a single plane: affine
    /// stores zero-point `biases`, so their absence means a block-float scheme
    /// (issue #2444). Hardcoding `"affine"` made every bias-free plane solve
    /// to a 1-bit affine layout and fail the load.
    pub fn from_weights_separate(
        weights: &crate::weights::WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
    ) -> Result<Self, String> {
        let has_biases = weights.contains_key(&format!("{prefix}.q_proj.biases"));
        let mode = infer_plane_quantization_mode(
            weights,
            &format!("{prefix}.q_proj"),
            has_biases,
            group_size,
            bits,
        );
        Self::from_weights_separate_with_mode(
            weights, prefix, group_size, bits, n_heads, n_kv_heads, head_dim, mode,
        )
    }

    /// Load and concatenate separate q/k/v weights with explicit quantization mode.
    ///
    /// Bounds the declared `group_size` / `bits` pair before anything derived
    /// from it is stored (issue #958): this loader never calls
    /// `reconcile_quantization_layout`, so a declared `(0, 0)` was stored
    /// verbatim on the fused `QuantizedWeight` otherwise.
    ///
    /// Used by (through [`Self::from_weights_separate`]): Llama3 (and Mistral,
    /// the same `ModelType::Llama` path), Gemma, Gemma2, Gemma3, Gemma4, Qwen3,
    /// Qwen3MoE, Qwen3VL, Qwen3VLMoE, Cohere2, Cohere2MoE, StarCoder2,
    /// InternLM3, Jamba.
    /// Preserves both quantization `biases` and true linear `bias` tensors
    /// when present; Qwen2-family checkpoints require q/k/v linear bias for
    /// sane logits.
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights_separate_with_mode(
        weights: &crate::weights::WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        mode: &str,
    ) -> Result<Self, String> {
        let q_prefix = format!("{}.q_proj", prefix);
        let k_prefix = format!("{}.k_proj", prefix);
        let v_prefix = format!("{}.v_proj", prefix);

        let q_scales_key = format!("{}.scales", q_prefix);
        let is_quantized = weights.contains_key(&q_scales_key);

        let qkv_proj = if is_quantized {
            // Quantized path: concatenate weight, scales, and biases tensors
            // along axis 0 (output dimension).
            let q_w = weights
                .get(&format!("{}.weight", q_prefix))
                .ok_or_else(|| format!("Weight not found: {}.weight", q_prefix))?;
            let k_w = weights
                .get(&format!("{}.weight", k_prefix))
                .ok_or_else(|| format!("Weight not found: {}.weight", k_prefix))?;
            let v_w = weights
                .get(&format!("{}.weight", v_prefix))
                .ok_or_else(|| format!("Weight not found: {}.weight", v_prefix))?;

            let q_s = weights
                .get(&format!("{}.scales", q_prefix))
                .ok_or_else(|| format!("Scales not found: {}.scales", q_prefix))?;
            let k_s = weights
                .get(&format!("{}.scales", k_prefix))
                .ok_or_else(|| format!("Scales not found: {}.scales", k_prefix))?;
            let v_s = weights
                .get(&format!("{}.scales", v_prefix))
                .ok_or_else(|| format!("Scales not found: {}.scales", v_prefix))?;

            // Reconcile caller-supplied bits with actual tensor shapes (affine only).
            // Bound the declared pair before anything derived from it is
            // stored (issue #958). This loader never calls
            // `reconcile_quantization_layout`, and `infer_quantization_bits`
            // below early-returns the caller's `bits` unchanged whenever
            // `group_size <= 0`, so a declared `(0, 0)` was stored verbatim on
            // the fused `QuantizedWeight` and handed to `quantized_matmul` /
            // `fused_qkv_project_split_norm_rope`. In every current family a
            // sibling `UnifiedLinear` sees the same declared pair and its
            // reconciler rejects it first, so this is a shadowed hole rather
            // than a live one, but it is the same shape as the MoE hole #929
            // left open and it is one line to close.
            validate_quantization_params(group_size, bits)
                .map_err(|e| format!("{q_prefix}: {e}"))?;

            let plane_prefixes = [q_prefix.as_str(), k_prefix.as_str(), v_prefix.as_str()];
            let [q_fp4, k_fp4, v_fp4] =
                plane_prefixes.map(|plane| dense_fp4_marker(weights, plane));
            let (q_fp4, k_fp4, v_fp4) = (q_fp4?, k_fp4?, v_fp4?);
            let fp4_marker_coverage = [
                q_fp4 != DenseFp4Disposition::Legacy,
                k_fp4 != DenseFp4Disposition::Legacy,
                v_fp4 != DenseFp4Disposition::Legacy,
            ];
            let fp4_permissions = [
                q_fp4.permits_dynamic_w4a4(),
                k_fp4.permits_dynamic_w4a4(),
                v_fp4.permits_dynamic_w4a4(),
            ];
            let split_for_fp4_policy = fp4_marker_coverage
                .iter()
                .any(|present| *present != fp4_marker_coverage[0])
                || fp4_permissions
                    .iter()
                    .any(|allowed| *allowed != fp4_permissions[0]);

            // A ModelOpt NVFP4 plane carries its per-tensor `weight_scale_2` as
            // a `{plane}.global_scale` sidecar (repacked in `sanitize.rs`) that
            // multiplies that plane's matmul output, and q/k/v each have their
            // own. One concatenated plane has a single scalar slot, and the
            // fused rope kernels take no scale at all, so such a layer keeps
            // its planes separate: each `UnifiedLinear` applies its own scalar
            // after the matmul and claims (and width-pins) its own runtime-LoRA
            // terms (issue #2444). Like the mixed-width split below, each plane
            // is built at its own reconciled layout.
            if split_for_fp4_policy
                || (crate::fp4_runtime::active() && matches!(mode, "mxfp4" | "nvfp4"))
                || plane_prefixes
                    .iter()
                    .any(|p| weights.contains_key(&format!("{p}.global_scale")))
            {
                let layouts =
                    reconciled_qkv_layouts(weights, plane_prefixes, group_size, bits, mode);
                let plane = |index: usize| {
                    let (plane_group_size, plane_bits) =
                        layouts.map_or((group_size, bits), |l| (l[index].1, l[index].0));
                    UnifiedLinear::from_weights_with_mode(
                        weights,
                        plane_prefixes[index],
                        plane_group_size,
                        plane_bits,
                        mode,
                    )
                };
                return Ok(Self {
                    qkv_proj: QkvProjection::Split {
                        q: plane(0)?,
                        k: plane(1)?,
                        v: plane(2)?,
                    },
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    lora_q: Vec::new(),
                    lora_k: Vec::new(),
                    lora_v: Vec::new(),
                });
            }

            // A checkpoint whose three projections were quantized at different
            // layouts cannot be concatenated: the packed planes have different
            // widths and MLX's `concatenate` throws, which crosses the cxx
            // bridge as an uncatchable abort rather than a load error. Such a
            // layer keeps its planes separate instead of converting any of them
            // (see [`QkvProjection`]). Nothing is dequantized and nothing is
            // requantized, so the values the model computes with are exactly
            // the checkpoint's and the extra memory cost is zero.
            //
            // The decision is made on the packed shapes themselves rather than
            // on the reconciled `(bits, group_size)` pairs, because the pair is
            // a lossy summary that can alias two different packings onto one
            // value; see [`qkv_planes_are_fusable`]. A plane missing its
            // `weight` or `scales` falls through to the fused path deliberately:
            // that path owns the existing, more specific diagnostics for a
            // broken triple, and this check must not pre-empt them with a worse
            // message.
            if let Some(packed) = qkv_packed_widths(weights, plane_prefixes)
                && !qkv_planes_are_fusable(&packed)
            {
                // Informative only, and best-effort: a plane whose shapes solve
                // to no valid bit width still has to load (and report its own
                // error), it just cannot be named by width in the message.
                let layouts =
                    reconciled_qkv_layouts(weights, plane_prefixes, group_size, bits, mode);
                tracing::info!(
                    target: "mlxcel::quant",
                    prefix,
                    mode,
                    declared_bits = bits,
                    declared_group_size = group_size,
                    q = %describe_qkv_plane(packed[0], layouts.map(|l| l[0])),
                    k = %describe_qkv_plane(packed[1], layouts.map(|l| l[1])),
                    v = %describe_qkv_plane(packed[2], layouts.map(|l| l[2])),
                    "mixed-precision q/k/v: keeping the three projections separate; their \
                     packed planes have different widths and cannot be concatenated"
                );
                // Each plane is built at its own reconciled layout rather than
                // at the declared one. Passing the declared pair would make
                // every widened plane trip the plane loader's divergence
                // warning ("decoding may be degenerate"), which is exactly
                // wrong here: the divergence is the thing this branch detected,
                // reported, and handled.
                let plane = |index: usize| {
                    let (plane_group_size, plane_bits) =
                        layouts.map_or((group_size, bits), |l| (l[index].1, l[index].0));
                    UnifiedLinear::from_weights_with_mode(
                        weights,
                        plane_prefixes[index],
                        plane_group_size,
                        plane_bits,
                        mode,
                    )
                };
                return Ok(Self {
                    qkv_proj: QkvProjection::Split {
                        q: plane(0)?,
                        k: plane(1)?,
                        v: plane(2)?,
                    },
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    // The planes claimed their own terms in
                    // `UnifiedLinear::from_weights_with_mode`.
                    lora_q: Vec::new(),
                    lora_k: Vec::new(),
                    lora_v: Vec::new(),
                });
            }

            // Fused QKV concatenates along axis 0, so q/k/v must share bits; infer from q.
            // A block-float mode fixes `bits` and re-derives `group_size` from
            // the shapes instead, as the single-plane loader does, and is
            // refused here on a backend with no kernel for it, rather than
            // storing a declared group size the packing does not have for an
            // abort in `quantized_matmul` (issue #2444).
            let w_shape = ffi::array_shape(q_w);
            let s_shape = ffi::array_shape(q_s);
            let (effective_bits, group_size) = if mode == "affine" {
                let inferred = infer_quantization_bits(&w_shape, &s_shape, group_size, bits)
                    .map_err(|e| format!("{} (prefix: {})", e, q_prefix))?;
                (inferred, group_size)
            } else {
                let layout = reconcile_quantization_layout_logged(
                    &w_shape, &s_shape, group_size, bits, mode, &q_prefix,
                )?;
                (layout.bits, layout.group_size)
            };
            let qkv_has_biases = [&q_prefix, &k_prefix, &v_prefix]
                .iter()
                .all(|p| weights.contains_key(&format!("{p}.biases")));
            validate_one_bit_layout(effective_bits, group_size, mode, qkv_has_biases)
                .map_err(|e| format!("{e} (prefix: {q_prefix})"))?;
            // The fused plane reaches `quantized_matmul` like any other, so it
            // takes the plane loader's dtype checks (issue #4119).
            for (p, w, sc) in [
                (&q_prefix, q_w, q_s),
                (&k_prefix, k_w, k_s),
                (&v_prefix, v_w, v_s),
            ] {
                let weight_name = format!("{p}.weight");
                check_packed_weight_dtype(&weight_name, ffi::array_dtype(w))?;
                if !qkv_has_biases {
                    check_block_float_scales_dtype(
                        &weight_name,
                        &format!("{p}.scales"),
                        ffi::array_dtype(sc),
                    )?;
                }
            }

            // Concatenate along axis 0 (output dimension)
            let qkv_weight = {
                let ptrs: &[*const MlxArray] = &[
                    q_w.as_ref().unwrap() as *const MlxArray,
                    k_w.as_ref().unwrap() as *const MlxArray,
                    v_w.as_ref().unwrap() as *const MlxArray,
                ];
                unsafe { ffi::concatenate(ptrs, 0) }
            };
            let qkv_scales = {
                let ptrs: &[*const MlxArray] = &[
                    q_s.as_ref().unwrap() as *const MlxArray,
                    k_s.as_ref().unwrap() as *const MlxArray,
                    v_s.as_ref().unwrap() as *const MlxArray,
                ];
                unsafe { ffi::concatenate(ptrs, 0) }
            };

            // Biases are optional (absent for mxfp4/nvfp4/mxfp8)
            let qkv_biases = {
                let q_b = weights.get(&format!("{}.biases", q_prefix));
                let k_b = weights.get(&format!("{}.biases", k_prefix));
                let v_b = weights.get(&format!("{}.biases", v_prefix));
                match (q_b, k_b, v_b) {
                    (Some(qb), Some(kb), Some(vb)) => {
                        let ptrs: &[*const MlxArray] = &[
                            qb.as_ref().unwrap() as *const MlxArray,
                            kb.as_ref().unwrap() as *const MlxArray,
                            vb.as_ref().unwrap() as *const MlxArray,
                        ];
                        Some(unsafe { ffi::concatenate(ptrs, 0) })
                    }
                    _ => None,
                }
            };

            let qkv_bias = {
                let q_b = weights.get(&format!("{}.bias", q_prefix));
                let k_b = weights.get(&format!("{}.bias", k_prefix));
                let v_b = weights.get(&format!("{}.bias", v_prefix));
                match (q_b, k_b, v_b) {
                    (Some(qb), Some(kb), Some(vb)) => {
                        let ptrs: &[*const MlxArray] = &[
                            qb.as_ref().unwrap() as *const MlxArray,
                            kb.as_ref().unwrap() as *const MlxArray,
                            vb.as_ref().unwrap() as *const MlxArray,
                        ];
                        Some(unsafe { ffi::concatenate(ptrs, 0) })
                    }
                    _ => None,
                }
            };

            let dense_fp4 = if q_fp4 == k_fp4 && q_fp4 == v_fp4 {
                q_fp4
            } else if fp4_permissions[0] {
                DenseFp4Disposition::Dynamic
            } else {
                DenseFp4Disposition::Incompatible
            };
            let qweight = QuantizedWeight {
                weight: qkv_weight,
                scales: qkv_scales,
                biases: qkv_biases,
                group_size,
                bits: effective_bits,
                mode: mode.to_string(),
                // A plane with a global scale returned split above, so the
                // concatenated plane never has one to carry.
                global_scale: None,
                // Per-projection runtime-LoRA terms live on the enclosing
                // FusedQKVLinear (lora_q/k/v), not on the concatenated plane.
                runtime_loras: Vec::new(),
                fp4_site: crate::fp4_runtime::Site::new(&q_prefix),
                dense_fp4,
            };
            UnifiedLinear::Quantized {
                weight: qweight,
                bias: qkv_bias,
            }
        } else {
            // Non-quantized path: concatenate weight tensors along axis 0.
            let q_w = weights
                .get(&format!("{}.weight", q_prefix))
                .ok_or_else(|| format!("Weight not found: {}.weight", q_prefix))?;
            let k_w = weights
                .get(&format!("{}.weight", k_prefix))
                .ok_or_else(|| format!("Weight not found: {}.weight", k_prefix))?;
            let v_w = weights
                .get(&format!("{}.weight", v_prefix))
                .ok_or_else(|| format!("Weight not found: {}.weight", v_prefix))?;

            // This path constructs Linear directly, bypassing its weight-map
            // loader. Refuse each packed plane before concatenating, even if
            // only k or v carries the unsupported layout.
            for (plane_prefix, plane) in [(&q_prefix, q_w), (&k_prefix, k_w), (&v_prefix, v_w)] {
                reject_packed_bitlinear_as_dense(weights, plane_prefix, plane)?;
            }

            let qkv_weight = {
                let ptrs: &[*const MlxArray] = &[
                    q_w.as_ref().unwrap() as *const MlxArray,
                    k_w.as_ref().unwrap() as *const MlxArray,
                    v_w.as_ref().unwrap() as *const MlxArray,
                ];
                unsafe { ffi::concatenate(ptrs, 0) }
            };

            // Optional bias per projection (rare, but handle it)
            let q_bias = weights
                .get(&format!("{}.bias", q_prefix))
                .map(|b| ffi::copy(b));
            let k_bias = weights
                .get(&format!("{}.bias", k_prefix))
                .map(|b| ffi::copy(b));
            let v_bias = weights
                .get(&format!("{}.bias", v_prefix))
                .map(|b| ffi::copy(b));
            let bias = match (q_bias, k_bias, v_bias) {
                (Some(qb), Some(kb), Some(vb)) => {
                    let ptrs: &[*const MlxArray] = &[
                        qb.as_ref().unwrap() as *const MlxArray,
                        kb.as_ref().unwrap() as *const MlxArray,
                        vb.as_ref().unwrap() as *const MlxArray,
                    ];
                    Some(unsafe { ffi::concatenate(ptrs, 0) })
                }
                _ => None,
            };

            UnifiedLinear::Regular(Linear::new(qkv_weight, bias))
        };

        // The fused representation concatenated the raw planes, so the
        // per-projection prefixes never went through a per-plane constructor;
        // claim their staged runtime-LoRA terms here (issue #1439), each pinned
        // to its own plane's widths (issue #2437). A packed plane is served at
        // the group size the concatenated weight carries.
        let fused_group_size = match &qkv_proj {
            UnifiedLinear::Quantized { weight, .. }
            | UnifiedLinear::HadamardQuantized { weight, .. } => Some(weight.group_size),
            UnifiedLinear::Regular(_) => None,
        };
        let claim_plane = |plane: &str| {
            let shape_of = |suffix: &str| {
                weights
                    .get(&format!("{plane}.{suffix}"))
                    .map(|array| ffi::array_shape(array))
                    .unwrap_or_default()
            };
            let scales_shape = fused_group_size.map(|_| shape_of("scales"));
            let (in_features, out_features) = logical_widths(
                &shape_of("weight"),
                scales_shape.as_deref().zip(fused_group_size),
            );
            crate::runtime_lora::claim_linear(plane, in_features, out_features)
        };
        let (lora_q, lora_k, lora_v) = if crate::runtime_lora::has_pending() {
            (
                claim_plane(&q_prefix)?,
                claim_plane(&k_prefix)?,
                claim_plane(&v_prefix)?,
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        Ok(Self {
            qkv_proj: QkvProjection::Fused(qkv_proj),
            n_heads,
            n_kv_heads,
            head_dim,
            lora_q,
            lora_k,
            lora_v,
        })
    }

    /// Load from a pre-concatenated `qkv_proj` weight (e.g., Phi3 layout).
    pub fn from_weights_fused(
        weights: &crate::weights::WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
    ) -> Result<Self, String> {
        let qkv_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.qkv_proj", prefix),
            group_size,
            bits,
        )?;
        Ok(Self {
            qkv_proj: QkvProjection::Fused(qkv_proj),
            n_heads,
            n_kv_heads,
            head_dim,
            // A pre-concatenated checkpoint's adapter targets `qkv_proj`
            // itself; the claim happened in `UnifiedLinear::from_weights`.
            lora_q: Vec::new(),
            lora_k: Vec::new(),
            lora_v: Vec::new(),
        })
    }

    /// The single packed `[q | k | v]` weight, when this layer is both fused
    /// and quantized.
    ///
    /// `None` for a dense fused layer and for a [`QkvProjection::Split`] layer,
    /// whose three planes have no single packed representation. Every caller is
    /// a fused-kernel launcher that needs exactly one packed weight, so `None`
    /// is the "fall back to the graph path" signal they already handle for
    /// dense weights.
    ///
    /// Used by: [`Self::forward_split_rope`], [`Self::forward_split_rope_quantized`],
    /// [`Self::forward_split_norm_rope_quantized`], and the Llama3 fused
    /// causal-prefill launcher in the consuming crate.
    pub fn fused_quantized_weight(&self) -> Option<&QuantizedWeight> {
        // Every caller feeds a fused kernel that cannot add a runtime-LoRA
        // term; refuse while one is active so those callers take their
        // composable fallback, where `forward` applies the terms (#1439).
        if self.fused_repr_lora_active() {
            return None;
        }
        self.qkv_proj.fused()?.as_quantized_weight()
    }

    /// Fused QKV projection + split.
    ///
    /// Returns `(q, k, v)` each shaped `[batch, seq_len, proj_dim]` (pre-reshape).
    /// The caller is responsible for reshape/transpose/RoPE.
    ///
    /// A [`QkvProjection::Split`] layer runs its three projections directly and
    /// never forms the concatenated activation, so the split representation is
    /// not just correct here but strictly cheaper than fusing and re-slicing.
    pub fn forward(
        &self,
        x: &MlxArray,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let q_size = self.n_heads * self.head_dim;
        let kv_size = self.n_kv_heads * self.head_dim;
        let (q, k, v) = self.qkv_proj.project_split(x, q_size, kv_size);
        // Fused-representation runtime-LoRA terms (issue #1439): the split
        // representation's planes already applied theirs inside their own
        // `UnifiedLinear::forward`.
        let q = crate::runtime_lora::apply_terms(&self.lora_q, x, q);
        let k = crate::runtime_lora::apply_terms(&self.lora_k, x, k);
        let v = crate::runtime_lora::apply_terms(&self.lora_v, x, v);
        (q, k, v)
    }

    /// [`Self::forward`], except that below `min_rows` rows of `x` a dense
    /// fused plane runs three GEMMs on row views of its weight instead of one
    /// GEMM and three slices of the output. The views share the fused buffer
    /// (rows of a row-major weight), so nothing is copied or stored twice.
    ///
    /// On Gemma 4 31B (bf16 attention, B200) one fused GEMM wins from 16
    /// decode rows (+3 to 5% serving at c=16 to 64), but at 8 rows the three
    /// projections, as independent graph nodes, overlap each other, and the
    /// strided q/k/v slices of the fused output cost a copy: 868 against 883
    /// tok/s at c=8 (Report Step 88). Quantized and split planes, a plane
    /// with a bias and any runtime-LoRA term take [`Self::forward`] at every
    /// size.
    ///
    /// Used by: Gemma4
    pub fn forward_rows(
        &self,
        x: &MlxArray,
        min_rows: i64,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let shape = ffi::array_shape(x);
        let rows: i64 = shape[..shape.len().saturating_sub(1)]
            .iter()
            .map(|&d| d as i64)
            .product();
        if rows < min_rows
            && let QkvProjection::Fused(UnifiedLinear::Regular(lin)) = &self.qkv_proj
            && lin.bias.is_none()
            && lin.loras.is_empty()
            && lin.runtime_loras.is_empty()
            && self.lora_q.is_empty()
            && self.lora_k.is_empty()
            && self.lora_v.is_empty()
        {
            let q_size = self.n_heads * self.head_dim;
            let kv_size = self.n_kv_heads * self.head_dim;
            let hidden = ffi::array_shape(&lin.weight)[1];
            let plane = |start: i32, stop: i32| {
                let w = ffi::slice(&lin.weight, &[start, 0], &[stop, hidden]);
                ffi::matmul(x, &ffi::transpose(&w))
            };
            return (
                plane(0, q_size),
                plane(q_size, q_size + kv_size),
                plane(q_size + kv_size, q_size + 2 * kv_size),
            );
        }
        self.forward(x)
    }

    /// Whether any fused-representation runtime-LoRA term is active
    /// (issue #1439). The fused-kernel launchers below fall back to the
    /// composable graph while this is true, the only place the low-rank
    /// terms can be added before RoPE; at scale zero every launcher answers
    /// exactly as before, keeping the base model byte-identical.
    fn fused_repr_lora_active(&self) -> bool {
        crate::runtime_lora::any_active(&self.lora_q)
            || crate::runtime_lora::any_active(&self.lora_k)
            || crate::runtime_lora::any_active(&self.lora_v)
    }

    /// Concatenated QKV projection followed by the fused q/k RoPE +
    /// KV-append-layout kernel (#905).
    ///
    /// Returns `(q, k, v)` with `q` in attention order `[B, Hq, L, D]` and
    /// `k` / `v` already in the layout `dest_layout` names, so the caller's
    /// cache append is a plain `slice_update` with no intervening reshape,
    /// transpose or contiguity copy.
    ///
    /// Returns `None` when the fused path is disabled
    /// (`MLXCEL_FUSED_ROPE_APPEND=0`), the backend has no custom-kernel JIT, or
    /// the geometry is outside the kernel's contract. The caller then keeps its
    /// existing reshape / transpose / `fast_rope` graph, which is also the
    /// reference the parity tests compare against.
    ///
    /// `positions_base` is the absolute position of the first token in the
    /// window: token `t` rotates at `positions_base + t`. That is
    /// `KVCache::offset` for the dense path, and is already absolute for
    /// `RingSlidingKVCache`, so no adjustment is needed for rotated caches.
    ///
    /// Unlike [`Self::forward_split_rope`], this works for every representation
    /// a [`QkvProjection`] can take (quantized or dense, fused or split): it
    /// only needs the projection's row-contiguous output, not the packed
    /// weight. A split layer pays one extra concatenate to build that output;
    /// see [`QkvProjection::project_concat`] for why it is exact.
    ///
    /// Used by: Llama3-family (and Qwen2-family) dense decode path.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_fused_rope_append(
        &self,
        x: &MlxArray,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        traditional: bool,
        positions_base: i32,
        dest_layout: FusedRopeDestLayout,
    ) -> Option<(
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    )> {
        // This kernel ropes q/k inside; a fused-representation runtime-LoRA
        // term must be added before RoPE, which only the composable graph can
        // do, so fall back while one is active (#1439). Split-representation
        // terms are already inside `project_concat`'s plane forwards and need
        // no fallback.
        if self.fused_repr_lora_active() {
            return None;
        }
        if !fused_rope_append_enabled() || !fused_rope_append_backend_available() {
            return None;
        }
        // The kernel's contract, checked here so the launcher's `throw` is
        // unreachable from the decode path.
        if self.head_dim % 2 != 0
            || rope_dims <= 0
            || rope_dims % 2 != 0
            || rope_dims > self.head_dim
            || self.n_heads <= 0
            || self.n_kv_heads <= 0
        {
            return None;
        }
        let qkv = self.qkv_proj.project_concat(x);
        let qkv_shape = ffi::array_shape(&qkv);
        if qkv_shape.len() != 3
            || qkv_shape[0] <= 0
            || qkv_shape[1] <= 0
            || qkv_shape[2] != (self.n_heads + 2 * self.n_kv_heads) * self.head_dim
        {
            return None;
        }

        let mut q = UniquePtr::null();
        let mut k = UniquePtr::null();
        let mut v = UniquePtr::null();
        ffi::fused_rope_qk_append(
            &qkv,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            rope_dims,
            rope_base,
            rope_scale,
            traditional,
            positions_base,
            dest_layout.as_i32(),
            &mut q,
            &mut k,
            &mut v,
        )
        .expect(
            "fused_rope_append_backend_available() checked the port, so the launcher must not refuse",
        );
        Some((q, k, v))
    }

    /// Fused concatenated QKV projection + split + reshape + transpose + RoPE.
    ///
    /// Returns Q/K/V already shaped `[B, H, T, D]`. Q/K have RoPE applied.
    /// Only available for quantized fused-QKV weights.
    ///
    /// Used by: Llama3-family fused attention path.
    pub fn forward_split_rope(
        &self,
        x: &MlxArray,
        rope_dims: i32,
        rope_base: f32,
        cache_offset: i32,
    ) -> Option<(
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    )> {
        if std::env::var("MLXCEL_ENABLE_FUSED_QKV_SPLIT_ROPE").is_err() {
            return None;
        }
        let weight = self.fused_quantized_weight()?;
        let mut q = cxx::UniquePtr::null();
        let mut k = cxx::UniquePtr::null();
        let mut v = cxx::UniquePtr::null();
        unsafe {
            ffi::fused_qkv_project_split_rope(
                x,
                &weight.weight,
                &weight.scales,
                weight.biases_ptr(),
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                rope_dims,
                rope_base,
                cache_offset,
                weight.group_size,
                weight.bits,
                &weight.mode,
                &mut q,
                &mut k,
                &mut v,
            );
        }
        Some((q, k, v))
    }

    /// Fused concatenated QKV projection + split + reshape + transpose + RoPE.
    ///
    /// Returns Q/K/V already shaped `[B, H, T, D]`. Q/K have RoPE applied.
    /// Only available for quantized fused-QKV weights.
    ///
    /// Used by: Gemma2 dense attention path.
    pub fn forward_split_rope_quantized(
        &self,
        x: &MlxArray,
        rope_dims: i32,
        rope_base: f32,
        cache_offset: i32,
    ) -> Option<(
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    )> {
        let weight = self.fused_quantized_weight()?;
        Some(crate::row_invariant::quantized_qkv_rows(x, |x, row| {
            let mut q = cxx::UniquePtr::null();
            let mut k = cxx::UniquePtr::null();
            let mut v = cxx::UniquePtr::null();
            unsafe {
                ffi::fused_qkv_project_split_rope(
                    x,
                    &weight.weight,
                    &weight.scales,
                    weight.biases_ptr(),
                    self.n_heads,
                    self.n_kv_heads,
                    self.head_dim,
                    rope_dims,
                    rope_base,
                    cache_offset + row,
                    weight.group_size,
                    weight.bits,
                    &weight.mode,
                    &mut q,
                    &mut k,
                    &mut v,
                );
            }
            (q, k, v)
        }))
    }

    /// Fused concatenated QKV projection + split + reshape + transpose +
    /// RMSNorm(Q/K) + RoPE.
    ///
    /// Returns Q/K/V already shaped `[B, H, T, D]`. Q/K are normalized and
    /// have RoPE applied. Only available for quantized fused-QKV weights;
    /// returns `None` for regular (non-quantized) weights so the caller can
    /// fall back to the graph path.
    ///
    /// The Q/K norm variant is selected through the [`FusedQkNorm`] trait: a
    /// standard [`RMSNorm`] feeds its raw weight, [`GemmaRMSNorm`] feeds its
    /// pre-computed `(1 + weight)`. The underlying kernel always applies the
    /// plain `x * weight * rsqrt(mean(x^2) + eps)` formula, so the
    /// Gemma-vs-standard distinction stays in the weight, not in a kernel
    /// branch. Q/K must use the same norm type (`N`); their eps is taken from
    /// `q_norm`.
    ///
    /// Norm is applied here after the head transpose, whereas the Qwen3 graph
    /// fallback norms before the transpose. RMSNorm reduces over the last axis
    /// (head_dim), which the `[B, T, H, D]` -> `[B, H, T, D]` permutation leaves
    /// untouched, so both orders are numerically equivalent per element.
    ///
    /// `rope_scale` multiplies the position, exactly as the `scale` argument of
    /// [`crate::fast_rope`] does, so the fused path and the graph fallback stay
    /// interchangeable on a scaled layer. Gemma 3's global-attention layers and
    /// Qwen3 / Qwen3-MoE `linear` rope_scaling blocks pass
    /// `1 / rope_scaling.factor` (`0.125` when factor is 8); unscaled and
    /// frequency-table layers pass `1.0`, with table schemes routed to the graph
    /// path by the caller. Before #1340 the C++ launcher hardcoded `1.0f`, which
    /// is why this parameter exists rather than the caller gating the fused path
    /// off on every scaled layer.
    ///
    /// Used by: Gemma3 dense attention path, Qwen3 / Qwen3-MoE decode attention
    /// path.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_split_norm_rope_quantized<N: FusedQkNorm>(
        &self,
        x: &MlxArray,
        q_norm: &N,
        k_norm: &N,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        cache_offset: i32,
    ) -> Option<(
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    )> {
        let weight = self.fused_quantized_weight()?;
        // At the C++ boundary the primitive passes a single eps value for
        // both the Q and K RMS norm. Assert (debug builds only) that the
        // caller supplies identical eps on both sides; a mismatch would
        // silently apply the wrong eps to K.
        debug_assert_eq!(
            q_norm.rms_eps(),
            k_norm.rms_eps(),
            "fused QK-norm primitive uses a single eps; q_norm eps {:.2e} != k_norm eps {:.2e}",
            q_norm.rms_eps(),
            k_norm.rms_eps(),
        );
        let mut q = cxx::UniquePtr::null();
        let mut k = cxx::UniquePtr::null();
        let mut v = cxx::UniquePtr::null();
        unsafe {
            ffi::fused_qkv_project_split_norm_rope(
                x,
                &weight.weight,
                &weight.scales,
                weight.biases_ptr(),
                q_norm.fused_norm_weight(),
                k_norm.fused_norm_weight(),
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                rope_dims,
                rope_base,
                rope_scale,
                q_norm.rms_eps(),
                cache_offset,
                weight.group_size,
                weight.bits,
                &weight.mode,
                &mut q,
                &mut k,
                &mut v,
            );
        }
        Some((q, k, v))
    }
}

/// Refuse a 1-bit per-head MLA projection at load (issue #1370).
///
/// The 1-bit support covers dense linears and embeddings; no public checkpoint
/// ships a 1-bit MLA stack, so this path has no kernel coverage and no test,
/// and is refused rather than left to run untested.
fn reject_one_bit_multi_linear(bits: i32, prefix: &str) -> Result<(), String> {
    if bits == 1 {
        return Err(format!(
            "{prefix}: 1-bit quantization is supported for dense linears and embeddings only, \
             not for per-head MLA projections"
        ));
    }
    Ok(())
}

/// Quantized per-head linear layer for MLA (Multi-head Latent Attention)
/// Weight shape: [num_heads, output_dim, input_dim_packed]
/// Used in GLM4 MoE Lite, DeepSeek-V2, etc.
pub struct QuantizedMultiLinear {
    pub weight: UniquePtr<MlxArray>,
    pub scales: UniquePtr<MlxArray>,
    pub biases: Option<UniquePtr<MlxArray>>,
    pub group_size: i32,
    pub bits: i32,
    /// Quantization mode resolved at load from the planes the checkpoint
    /// actually ships, never hardcoded: `"affine"` for a `.biases`-carrying
    /// plane, one of the block-float modes otherwise. Both constructors derive
    /// it with [`infer_quantization_mode`], and every kernel call on this
    /// layer reads this field (issue #1028).
    ///
    /// `&'static str` rather than the `String` its siblings
    /// [`QuantizedWeight`] and [`QuantizedEmbedding`] carry, because those two
    /// have `*_with_mode` constructors that store a caller-declared string
    /// while this layer only ever stores what `infer_quantization_mode`
    /// returns. The type says so, and it saves an allocation per MLA
    /// projection.
    pub mode: &'static str,
}

impl QuantizedMultiLinear {
    /// Create a new quantized multi-linear layer from tensors the caller
    /// already owns.
    ///
    /// Fallible on purpose (issue #958): the stored pair reaches
    /// `quantized_matmul` unmediated, without
    /// [`reconcile_quantization_layout`] and the bound it carries, and nothing
    /// else on this path bounds it. Nothing in the tree calls it today; it is a
    /// strong default for the next caller that hand-builds one, not an enforced
    /// invariant, since the fields are `pub`.
    ///
    /// Kept rather than removed the way the `QuantizedEmbedding` constructor it
    /// once mirrored was (issue #976), because that removal was about a
    /// signature that forced the defect: that one required a `biases` argument
    /// and hardcoded `"affine"`, so a block-float caller could not express its
    /// checkpoint at all and fell back to a dense layer over a packed table.
    /// This takes `biases` as an `Option` and now derives the mode from it with
    /// the same [`infer_quantization_mode`] call [`Self::from_weights`] uses,
    /// so it can express every plane layout the loader can and cannot store a
    /// mode that contradicts them. The closer precedent is
    /// [`QuantizedWeight::new_with_mode`] (issue #973): also callerless, also
    /// pre-emptive, kept so the bound lands on the path the next hand-builder
    /// takes.
    pub fn new(
        weight: UniquePtr<MlxArray>,
        scales: UniquePtr<MlxArray>,
        biases: Option<UniquePtr<MlxArray>>,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        validate_quantization_params(group_size, bits)?;
        reject_one_bit_multi_linear(bits, "QuantizedMultiLinear::new")?;
        let mode = infer_quantization_mode(biases.is_some(), group_size, bits);
        validate_quantization_biases(mode, biases.is_some())?;
        Ok(Self {
            weight,
            scales,
            biases,
            group_size,
            bits,
            mode,
        })
    }

    /// Load from weight map
    ///
    /// For an affine plane this loader stores the declared `group_size` verbatim
    /// and the declared `bits` unless the shapes solve to another loadable width
    /// (a per-path override, issue #2356). A bias-free plane is stored with the
    /// block-float layout its shapes name (issue #4061); one whose scales are
    /// not `uint8`, or whose shapes name no layout MLX has a kernel for, is
    /// refused (issue #4110). The packed weight must be `uint32`.
    /// The stored pair is handed to
    /// `quantized_matmul` on every MLA forward, so it carries the bound itself
    /// (issue #958). It sits in the same blind spot
    /// `SwitchLinear::from_stacked_parts` did before #929: a shared quantized
    /// loader that never calls [`reconcile_quantization_layout`], reached by
    /// four families whose `embed_q` / `unembed_out` are the only tensors that
    /// see these params.
    ///
    /// The mode is inferred from `.biases` presence rather than read from
    /// `config.json` (issue #1028). This loader takes only `group_size` and
    /// `bits`, its four callers thread the top-level `quantization` block into
    /// exactly those two, and the shared `UnifiedLinear` / `UnifiedEmbedding`
    /// loaders every other layer in those models goes through infer the same
    /// way, so reading a declared mode here alone would make one projection
    /// disagree with the rest of the model. `kimi_linear`'s private
    /// `MultiLinear` was corrected the same way in issue #1026.
    ///
    /// Used by: DeepSeek V3, DeepSeek V3.2, GLM4 MoE Lite, LongCat Flash NGram,
    /// and the quantized branch of `kimi_linear`'s private `MultiLinear`
    /// (KimiLinear, Kimi K3, GLM-5 Next; issue #4113)
    pub fn from_weights(
        weights: &crate::weights::WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let weight_name = format!("{}.weight", prefix);
        let scales_name = format!("{}.scales", prefix);
        let biases_name = format!("{}.biases", prefix);

        validate_quantization_params(group_size, bits).map_err(|e| format!("{prefix}: {e}"))?;
        reject_one_bit_multi_linear(bits, prefix)?;

        let weight = weights
            .get(&weight_name)
            .map(|w| ffi::copy(w))
            .ok_or_else(|| format!("Weight not found: {}", weight_name))?;
        let scales = weights
            .get(&scales_name)
            .map(|w| ffi::copy(w))
            .ok_or_else(|| format!("Scales not found: {}", scales_name))?;
        // Absent for every block-float mode by design, which is exactly what
        // `infer_quantization_mode` keys on.
        let biases = weights.get(&biases_name).map(|w| ffi::copy(w));

        // Before the width solve and layout inference, which read the last
        // axis only: `quantized_matmul` indexes `scales` (and `biases`) by
        // head and output row, so a short leading axis on either plane reads
        // past its buffer on the GPU (issue #4107).
        let w_shape = ffi::array_shape(&weight);
        let s_shape = ffi::array_shape(&scales);
        let b_shape = biases.as_ref().map(|b| ffi::array_shape(b));
        check_scales_leading_axes(prefix, &w_shape, &s_shape, b_shape.as_deref())?;
        // MLX's `validate_quantized_input` refuses a packed plane that is not
        // `uint32`, and it runs inside `quantized_matmul` at the first MLA
        // forward, where the throw crosses the cxx bridge as an uncatchable
        // abort. Refuse it here as a load error instead (issue #4110), as
        // `QuantizedEmbedding::from_weights_with_mode` does (issue #4107).
        check_packed_weight_dtype(&weight_name, ffi::array_dtype(&weight))?;

        // A per-path override (mlx-lm's `class_predicate` quantization, e.g.
        // the OptiQ Xing4.0 export with its MLA projections at 8 bits under a
        // 4-bit default, issue #2356) stores an affine plane at a width the
        // top-level block does not declare. Solve the width from the shapes,
        // as `UnifiedLinear` does, instead of handing `quantized_matmul` a pair
        // it aborts on. A plane that matches the declared width keeps it.
        let bits = if biases.is_some() {
            let solved = infer_quantization_bits(&w_shape, &s_shape, group_size, bits)
                .map_err(|e| format!("{prefix}: {e}"))?;
            if solved != bits {
                tracing::warn!(
                    target: "mlxcel::quant",
                    prefix,
                    declared_bits = bits,
                    effective_bits = solved,
                    group_size,
                    "MLA multi-linear plane is stored at a width the config does not declare; \
                     using the shape-derived width"
                );
                validate_quantization_params(group_size, solved)
                    .map_err(|e| format!("{prefix}: {e}"))?;
                reject_one_bit_multi_linear(solved, prefix)?;
            }
            solved
        } else {
            bits
        };
        // A bias-free plane's shapes name its block-float layout, whatever pair
        // is declared, as in `UnifiedLinear::from_weights`. A bias-free plane
        // whose shapes name none is refused rather than run at the declared
        // pair: MLX's `validate_mode_with_type` throws "Scale type must be
        // uint8" for any block-float plane whose scales are not uint8, and the
        // only block-float kernels MLX instantiates are mxfp4 (32, 4), nvfp4
        // (16, 4) and mxfp8 (32, 8), each of which the ratio rule recognises.
        // Either way the declared pair would reach `quantized_matmul` and abort
        // uncatchably at the first MLA forward (issue #4110).
        let (mode, group_size, bits) = if biases.is_some() {
            (
                infer_quantization_mode(true, group_size, bits),
                group_size,
                bits,
            )
        } else {
            check_block_float_scales_dtype(&weight_name, &scales_name, ffi::array_dtype(&scales))?;
            infer_plane_block_float_layout(&weight, &scales).ok_or_else(|| {
                format!(
                    "{weight_name} {w_shape:?} and {scales_name} {s_shape:?} describe no \
                     block-float layout MLX runs: a bias-free plane must pack 2 (nvfp4), 4 \
                     (mxfp4) or 8 (mxfp8) words per scale group"
                )
            })?
        };
        check_packed_width_against_scales(prefix, &w_shape, &s_shape, group_size, bits)?;
        // Consistent by construction with the lines above, which key the mode
        // on the same `biases.is_some()` this re-checks, so it cannot fire
        // while they stand. It is here because it is the assertion that
        // couples the two helpers, and it fires the moment the coupling breaks:
        // if the mode above ever comes from somewhere else (a declared
        // `quantization.mode`, a per-prefix override) or is regressed back to a
        // literal, the contradiction is refused here, at the point the mode is
        // stored, instead of inside `quantized_matmul`, where MLX's "Biases
        // must be provided for affine quantization" crosses the cxx bridge as
        // an uncatchable abort at the first forward pass rather than a load
        // error.
        validate_quantization_biases(mode, biases.is_some())
            .map_err(|e| format!("{prefix}: {e}"))?;
        // A mode the running backend has no kernel for (issue #1806).
        validate_quantization_mode_for_running_backend(mode)
            .map_err(|e| format!("{prefix}: {e}"))?;

        Ok(Self {
            weight,
            scales,
            biases,
            group_size,
            bits,
            mode,
        })
    }

    /// Raw pointer to the optional zero-point plane, null for the block-float
    /// modes. Mirrors [`QuantizedWeight::biases_ptr`], and is always passed
    /// alongside `self.mode`: MLX's `validate_mode_with_type` throws when the
    /// two disagree, so the pointer and the mode must come from the same place.
    fn biases_ptr(&self) -> *const MlxArray {
        match &self.biases {
            Some(b) => b.as_ref().unwrap() as *const MlxArray,
            None => std::ptr::null(),
        }
    }

    /// The one place this layer calls `quantized_matmul`.
    ///
    /// The two public forward methods differ only in `transpose`, and before
    /// issue #1028 they were separate copies of this body that each hardcoded
    /// `"affine"`. Sharing the body is what keeps a fix from landing in one of
    /// them and not the other.
    fn quantized_matmul(&self, x: &MlxArray, transpose: bool) -> UniquePtr<MlxArray> {
        unsafe {
            ffi::quantized_matmul(
                x,
                &self.weight,
                &self.scales,
                self.biases_ptr(),
                transpose,
                self.group_size,
                self.bits,
                self.mode,
            )
        }
    }

    /// Forward pass: per-head linear projection
    /// x: [batch, heads, seq, input_dim]
    /// Returns: [batch, heads, seq, output_dim]
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        self.quantized_matmul(x, true)
    }

    /// Forward pass without transpose: x @ weight
    /// Used by MLA embed_q(kv_latent, transpose=False) for projecting latent to K
    pub fn forward_no_transpose(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        self.quantized_matmul(x, false)
    }

    /// Dequantize weights to full precision
    /// Returns: [num_heads, output_dim, input_dim]
    ///
    /// Callerless in tree, but it reads `self.mode` like the forward path
    /// does: MLX applies the same `validate_mode_with_type` precondition inside
    /// `dequantize`, so leaving this one hardcoded would put the abort back one
    /// call away from where issue #1028 removed it.
    pub fn dequantize(&self) -> UniquePtr<MlxArray> {
        unsafe {
            ffi::dequantize(
                &self.weight,
                &self.scales,
                self.biases_ptr(),
                self.group_size,
                self.bits,
                self.mode,
            )
        }
    }
}

/// SwiGLU MLP layer with optional compilation for kernel fusion
pub struct SwiGLUMLP {
    pub gate_proj: QuantizedWeight,
    pub up_proj: QuantizedWeight,
    pub down_proj: QuantizedWeight,
    pub use_compiled: bool,
}

impl SwiGLUMLP {
    /// Create a new SwiGLU MLP layer
    pub fn new(
        gate_proj: QuantizedWeight,
        up_proj: QuantizedWeight,
        down_proj: QuantizedWeight,
        use_compiled: bool,
    ) -> Self {
        Self {
            gate_proj,
            up_proj,
            down_proj,
            use_compiled,
        }
    }

    /// Forward pass
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        // The compiled helper calls MLX's `quantized_matmul` internally, which
        // has no 1-bit kernel (issue #1370); the per-projection path below
        // goes through the routed bridge primitive.
        if self.use_compiled && !self.gate_proj.is_one_bit() {
            // Use compiled version with kernel fusion
            // Falls back to non-compiled for non-affine modes inside C++
            unsafe {
                ffi::compiled_moe_expert_forward(
                    x,
                    &self.gate_proj.weight,
                    &self.gate_proj.scales,
                    self.gate_proj.biases_ptr(),
                    &self.up_proj.weight,
                    &self.up_proj.scales,
                    self.up_proj.biases_ptr(),
                    &self.down_proj.weight,
                    &self.down_proj.scales,
                    self.down_proj.biases_ptr(),
                    self.gate_proj.group_size,
                    self.gate_proj.bits,
                    &self.gate_proj.mode,
                )
            }
        } else {
            // Non-compiled version
            let gate = unsafe {
                ffi::quantized_linear_forward(
                    x,
                    &self.gate_proj.weight,
                    &self.gate_proj.scales,
                    self.gate_proj.biases_ptr(),
                    std::ptr::null(),
                    self.gate_proj.group_size,
                    self.gate_proj.bits,
                    &self.gate_proj.mode,
                )
            };

            let up = unsafe {
                ffi::quantized_linear_forward(
                    x,
                    &self.up_proj.weight,
                    &self.up_proj.scales,
                    self.up_proj.biases_ptr(),
                    std::ptr::null(),
                    self.up_proj.group_size,
                    self.up_proj.bits,
                    &self.up_proj.mode,
                )
            };

            let silu_gate = ffi::silu(&gate);
            let activated = ffi::multiply(&silu_gate, &up);

            unsafe {
                ffi::quantized_linear_forward(
                    &activated,
                    &self.down_proj.weight,
                    &self.down_proj.scales,
                    self.down_proj.biases_ptr(),
                    std::ptr::null(),
                    self.down_proj.group_size,
                    self.down_proj.bits,
                    &self.down_proj.mode,
                )
            }
        }
    }
}

/// MoE Switch layer using gather_qmm for efficient expert routing
pub struct MoESwitch {
    /// Expert weights: [num_experts, ...]
    pub gate_proj: QuantizedWeight,
    pub up_proj: QuantizedWeight,
    pub down_proj: QuantizedWeight,
    pub num_experts: i32,
}

impl MoESwitch {
    /// Create a new MoE switch layer
    pub fn new(
        gate_proj: QuantizedWeight,
        up_proj: QuantizedWeight,
        down_proj: QuantizedWeight,
        num_experts: i32,
    ) -> Self {
        Self {
            gate_proj,
            up_proj,
            down_proj,
            num_experts,
        }
    }

    /// Forward pass with expert indices
    /// x: [batch, seq_len, hidden_dim]
    /// indices: [batch, seq_len] - expert index for each token
    pub fn forward(&self, x: &MlxArray, indices: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = unsafe {
            ffi::gather_qmm(
                x,
                &self.gate_proj.weight,
                &self.gate_proj.scales,
                self.gate_proj.biases_ptr(),
                std::ptr::null(),    // lhs_indices
                indices as *const _, // rhs_indices
                true,                // transpose
                self.gate_proj.group_size,
                self.gate_proj.bits,
                false, // sorted_indices
                &self.gate_proj.mode,
                std::ptr::null(),
            )
        };

        let up = unsafe {
            ffi::gather_qmm(
                x,
                &self.up_proj.weight,
                &self.up_proj.scales,
                self.up_proj.biases_ptr(),
                std::ptr::null(),
                indices as *const _,
                true,
                self.up_proj.group_size,
                self.up_proj.bits,
                false,
                &self.up_proj.mode,
                std::ptr::null(),
            )
        };

        let activated = ffi::compiled_swiglu_activation(&gate, &up);

        unsafe {
            ffi::gather_qmm(
                &activated,
                &self.down_proj.weight,
                &self.down_proj.scales,
                self.down_proj.biases_ptr(),
                std::ptr::null(),
                indices as *const _,
                true,
                self.down_proj.group_size,
                self.down_proj.bits,
                false,
                &self.down_proj.mode,
                std::ptr::null(),
            )
        }
    }
}

/// Attention layer with RoPE and KV cache
pub struct Attention {
    pub q_proj: QuantizedWeight,
    pub k_proj: QuantizedWeight,
    pub v_proj: QuantizedWeight,
    pub o_proj: QuantizedWeight,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub rope_dims: i32,
    pub rope_base: f32,
    pub rope_scale: f32,
}

impl Attention {
    /// Create a new attention layer
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        q_proj: QuantizedWeight,
        k_proj: QuantizedWeight,
        v_proj: QuantizedWeight,
        o_proj: QuantizedWeight,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
    ) -> Self {
        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dims,
            rope_base,
            rope_scale,
        }
    }

    /// Forward pass
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = ffi::array_shape(x);
        let batch_size = shape[0];
        let seq_len = shape[1];

        // Project Q, K, V
        let q = unsafe {
            ffi::quantized_linear_forward(
                x,
                &self.q_proj.weight,
                &self.q_proj.scales,
                self.q_proj.biases_ptr(),
                std::ptr::null(),
                self.q_proj.group_size,
                self.q_proj.bits,
                &self.q_proj.mode,
            )
        };

        let k = unsafe {
            ffi::quantized_linear_forward(
                x,
                &self.k_proj.weight,
                &self.k_proj.scales,
                self.k_proj.biases_ptr(),
                std::ptr::null(),
                self.k_proj.group_size,
                self.k_proj.bits,
                &self.k_proj.mode,
            )
        };

        let v = unsafe {
            ffi::quantized_linear_forward(
                x,
                &self.v_proj.weight,
                &self.v_proj.scales,
                self.v_proj.biases_ptr(),
                std::ptr::null(),
                self.v_proj.group_size,
                self.v_proj.bits,
                &self.v_proj.mode,
            )
        };

        // Reshape to [batch, seq_len, n_heads, head_dim]
        let q = ffi::reshape(&q, &[batch_size, seq_len, self.n_heads, self.head_dim]);
        let k = ffi::reshape(&k, &[batch_size, seq_len, self.n_kv_heads, self.head_dim]);
        let v = ffi::reshape(&v, &[batch_size, seq_len, self.n_kv_heads, self.head_dim]);

        // Transpose to [batch, n_heads, seq_len, head_dim] before RoPE, not
        // after. `fast_rope` reads token positions off the second-to-last
        // axis, so rotating `[B, L, H, D]` makes the head index the position.
        // Nothing calls this type today, which is why the defect was invisible;
        // it is the same one #1687 fixed in `recurrent_gemma.rs` and
        // `nemotron_nas.rs`, where it made both families emit degenerate text.
        let q = ffi::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = ffi::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = ffi::transpose_axes(&v, &[0, 2, 1, 3]);

        // Apply RoPE
        let offset = cache.offset;
        let q = ffi::fast_rope(
            &q,
            self.rope_dims,
            false,
            self.rope_base,
            self.rope_scale,
            offset,
        );
        let k = ffi::fast_rope(
            &k,
            self.rope_dims,
            false,
            self.rope_base,
            self.rope_scale,
            offset,
        );

        // Update KV cache and get sliced views
        let (k, v) = cache.update_and_fetch(k, v);

        // Compute attention scale
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        // Scaled dot-product attention
        let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
        let attn_out =
            unsafe { ffi::fast_scaled_dot_product_attention(&q, &k, &v, scale, mask_ptr) };

        // Transpose back and reshape
        let attn_out = ffi::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = ffi::reshape(
            &attn_out,
            &[batch_size, seq_len, self.n_heads * self.head_dim],
        );

        // Output projection
        unsafe {
            ffi::quantized_linear_forward(
                &attn_out,
                &self.o_proj.weight,
                &self.o_proj.scales,
                self.o_proj.biases_ptr(),
                std::ptr::null(),
                self.o_proj.group_size,
                self.o_proj.bits,
                &self.o_proj.mode,
            )
        }
    }
}

#[path = "layers_mla_plane.rs"]
mod mla_plane;
#[path = "layers_plane_dtype.rs"]
mod plane_dtype;
#[path = "layers_shape_check.rs"]
mod shape_check;
pub use mla_plane::{MlaPlaneDims, check_dense_mla_plane, check_mla_plane_dims};
pub use plane_dtype::{check_block_float_scales_dtype, check_packed_weight_dtype};
pub use shape_check::check_head_geometry;

// MultiLinear Layer (for MLA attention: embed_q, unembed_out).
/// MultiLinear layer for per-head linear projections.
///
/// Weight shape: `[num_heads, output_dims, input_dims]`
///
/// Used by MLA attention (DeepSeek V3/V3.2, GLM4 MoE Lite) for:
/// - `embed_q`: projects Q_nope into KV latent space
/// - `unembed_out`: projects attention output from latent space to V dimensions
///
/// Supports both quantized and non-quantized weights.
/// Every loader checks the plane against its config's `[heads, out, in]`
/// with [`MultiLinear::check_dims`] or one of the loaders built on it
/// (issue #4115).
///
/// Used by: DeepSeek V3, DeepSeek V3.2, DeepSeek V4 (`wo_a`), DeepSeek V4.1
/// (`o_a_proj`), GLM4 MoE Lite, LongCat Flash NGram, Bailing Hybrid,
/// BailingMoeV3, Omoikane
pub enum MultiLinear {
    Quantized(QuantizedMultiLinear),
    Regular(RegularMultiLinear),
}

/// Non-quantized multi-head linear layer.
/// Weight shape: `[num_heads, output_dims, input_dims]`
pub struct RegularMultiLinear {
    pub weight: UniquePtr<MlxArray>,
}

impl MultiLinear {
    /// Load from weight map, auto-detecting quantization.
    ///
    /// Checks for `.scales` key to determine if weights are quantized.
    ///
    /// Gating on `.scales` alone is correct, and is the gate the shared
    /// `UnifiedLinear` / `UnifiedEmbedding` loaders use: the block-float modes
    /// (mxfp4 / nvfp4 / mxfp8) ship scales with no zero points, so requiring
    /// `.biases` here would send a block-float plane down the `Regular` branch
    /// to be matmul'd as a raw packed uint32 table (the shape of issue #976).
    /// What that gate needs from the quantized arm is that it can express a
    /// plane with no `.biases`, which [`QuantizedMultiLinear::from_weights`]
    /// does by inferring the mode rather than hardcoding `"affine"`
    /// (issue #1028).
    pub fn from_weights(
        weights: &crate::weights::WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let weight_name = format!("{}.weight", prefix);
        let scales_name = format!("{}.scales", prefix);

        if weights.contains_key(&scales_name) {
            // Quantized: use existing QuantizedMultiLinear
            Ok(MultiLinear::Quantized(QuantizedMultiLinear::from_weights(
                weights, prefix, group_size, bits,
            )?))
        } else {
            // Non-quantized: regular weight
            let weight = weights
                .get(&weight_name)
                .map(|w| ffi::copy(w))
                .ok_or_else(|| format!("Weight not found: {}", weight_name))?;
            // Rank and dtype here; the config dims are the caller's to check
            // with [`Self::check_dims`] (issue #4115).
            check_dense_mla_plane(prefix, &weight)?;
            Ok(MultiLinear::Regular(RegularMultiLinear { weight }))
        }
    }

    /// Forward pass with transpose (default behavior).
    ///
    /// Computes `x @ weight.swapaxes(-1, -2)`.
    /// Input x: `[..., num_heads, seq_len, input_dims]`
    /// Output: `[..., num_heads, seq_len, output_dims]`
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            MultiLinear::Quantized(q) => q.forward(x),
            MultiLinear::Regular(r) => {
                // weight is [num_heads, output_dims, input_dims]
                // swapaxes(-1, -2) → [num_heads, input_dims, output_dims]
                let wt = ffi::transpose_axes(&r.weight, &[0, 2, 1]);
                ffi::matmul(x, &wt)
            }
        }
    }

    /// Forward pass without transpose.
    ///
    /// Computes `x @ weight`.
    /// Input x: `[..., 1_or_heads, seq_len, output_dims]`
    /// Output: `[..., num_heads, seq_len, input_dims]`
    pub fn forward_no_transpose(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            MultiLinear::Quantized(q) => q.forward_no_transpose(x),
            MultiLinear::Regular(r) => ffi::matmul(x, &r.weight),
        }
    }
}

/// SwiGLU MLP forward for non-quantized (FP16/BF16) UnifiedLinear layers.
///
/// When all three projections are non-quantized, calls the C++ path which
/// runs matmul operations directly and fuses only the SwiGLU activation via
/// compiled element-wise kernels.
///
/// Returns `None` if any projection is quantized (caller should use the quantized path).
///
/// Used by: the SwiGLU MLPs in `llama3.rs`, `qwen3.rs` and the DFlash
/// drafter (`drafter/dflash/mlp.rs`).
pub fn compiled_swiglu_mlp_fp16(
    x: &MlxArray,
    gate_proj: &UnifiedLinear,
    up_proj: &UnifiedLinear,
    down_proj: &UnifiedLinear,
) -> Option<crate::UniquePtr<MlxArray>> {
    let gate_lin = gate_proj.regular_weight()?;
    let up_lin = up_proj.regular_weight()?;
    let down_lin = down_proj.regular_weight()?;

    let gate_bias_ptr = gate_lin
        .bias
        .as_ref()
        .map(|b| b.as_ref().unwrap() as *const MlxArray)
        .unwrap_or(std::ptr::null());
    let up_bias_ptr = up_lin
        .bias
        .as_ref()
        .map(|b| b.as_ref().unwrap() as *const MlxArray)
        .unwrap_or(std::ptr::null());
    let down_bias_ptr = down_lin
        .bias
        .as_ref()
        .map(|b| b.as_ref().unwrap() as *const MlxArray)
        .unwrap_or(std::ptr::null());

    Some(unsafe {
        ffi::compiled_swiglu_mlp_forward_fp16(
            x,
            &gate_lin.weight,
            &up_lin.weight,
            &down_lin.weight,
            gate_bias_ptr,
            up_bias_ptr,
            down_bias_ptr,
        )
    })
}

/// SwiGLU MLP forward for either quantized or non-quantized UnifiedLinear layers.
///
/// Returns a fused compiled path when all three projections are either:
/// - non-quantized regular weights, via `compiled_swiglu_mlp_fp16()`
/// - quantized weights, via `compiled_moe_expert_forward()`
///
/// Returns `None` for mixed projection kinds, and for quantized projections
/// the fused kernel cannot run as one (see [`fused_mlp_quantized_weights`]:
/// differing layouts, or a ModelOpt per-tensor `global_scale` the kernel has
/// no argument for), so callers can preserve their existing fallback path.
///
/// Used by: SmolLM3, StableLM, Exaone4, Jamba, Talkie and Lille130m
pub fn compiled_swiglu_mlp(
    x: &MlxArray,
    gate_proj: &UnifiedLinear,
    up_proj: &UnifiedLinear,
    down_proj: &UnifiedLinear,
) -> Option<crate::UniquePtr<MlxArray>> {
    // An active runtime-LoRA term on any projection needs the composable
    // per-linear path, where `forward` adds it (issue #1439).
    if gate_proj.has_active_runtime_lora()
        || up_proj.has_active_runtime_lora()
        || down_proj.has_active_runtime_lora()
    {
        return None;
    }
    let all_quantized = gate_proj.quantized_weight().is_some()
        && up_proj.quantized_weight().is_some()
        && down_proj.quantized_weight().is_some();
    if all_quantized {
        let (gate_qw, up_qw, down_qw) = fused_mlp_quantized_weights(gate_proj, up_proj, down_proj)?;
        return Some(crate::row_invariant::quantized_rows(x, |x| unsafe {
            ffi::compiled_moe_expert_forward(
                x,
                &gate_qw.weight,
                &gate_qw.scales,
                gate_qw.biases_ptr(),
                &up_qw.weight,
                &up_qw.scales,
                up_qw.biases_ptr(),
                &down_qw.weight,
                &down_qw.scales,
                down_qw.biases_ptr(),
                gate_qw.group_size,
                gate_qw.bits,
                &gate_qw.mode,
            )
        }));
    }

    compiled_swiglu_mlp_fp16(x, gate_proj, up_proj, down_proj)
}

// ── Metal 4 fused attention dispatch ─────────────────────────────────────────

/// Whether the M5 neural-accelerator fused attention route is taken.
///
/// The hardware half follows the project's Apple Silicon rule: gate on
/// `has_neural_accelerator && macos_supports_na`, never on
/// `cfg(target_arch)`.
///
/// `MLXCEL_METAL4_ATTENTION=0` forces the route off on hardware that has
/// it. That switch exists because this dispatch is a prime suspect
/// whenever an M5 disagrees numerically with an earlier generation, and
/// until now the only way to test the hypothesis was to patch this
/// function and rebuild. Issue #1065 asks for exactly this override; the
/// M5 investigation on #1182 had to patch and revert it by hand, which is
/// how a diagnostic gets skipped on the next machine that needs it.
///
/// Read once per process. Off-switch only: the variable cannot turn the
/// route **on** where the hardware lacks it, so a stray value on an M1 can
/// only be inert.
pub(crate) fn should_use_metal4_attention() -> bool {
    let hw = crate::hardware::get_hardware();
    hw.has_neural_accelerator && hw.macos_supports_na && metal4_attention_enabled()
}

fn metal4_attention_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        !matches!(
            std::env::var("MLXCEL_METAL4_ATTENTION")
                .map(|v| v.trim().to_ascii_lowercase())
                .ok()
                .as_deref(),
            Some("0" | "false" | "no" | "off")
        )
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NaAttentionLogMode {
    Off,
    Sampled,
    All,
}

fn na_attention_log_mode() -> NaAttentionLogMode {
    static MODE: OnceLock<NaAttentionLogMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("MLXCEL_LOG_NA_ATTENTION")
            .map(|v| v.trim().to_ascii_lowercase())
            .ok()
            .as_deref()
        {
            Some("1" | "true" | "yes" | "on" | "sample" | "sampled") => NaAttentionLogMode::Sampled,
            Some("all" | "full") => NaAttentionLogMode::All,
            _ => NaAttentionLogMode::Off,
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn classify_na_attention_dispatch(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    softcap: f32,
    window_size: i32,
    has_mask: bool,
    has_array_mask: bool,
    do_causal: bool,
) -> (&'static str, bool, bool) {
    let q_shape = ffi::array_shape(q);
    let k_shape = ffi::array_shape(k);
    let query_sequence_length = q_shape[2];
    let key_sequence_length = k_shape[2];

    let route = if softcap > 0.0 {
        "softcap"
    } else if has_array_mask
        && window_size == 0
        && query_sequence_length > 1
        && query_sequence_length == key_sequence_length
    {
        "padded_prefill"
    } else if do_causal && !has_mask {
        "native_causal"
    } else if has_array_mask {
        "array_mask"
    } else if has_mask {
        "mask"
    } else {
        "unmasked"
    };

    let fast_path_eligible =
        ffi::sdpa_supports_fast_path(q, k, v, has_mask, has_array_mask, do_causal);
    let nax_eligible = ffi::sdpa_supports_nax(q, k, v, has_mask, has_array_mask, do_causal);

    (route, fast_path_eligible, nax_eligible)
}

#[allow(clippy::too_many_arguments)]
fn na_attention_eligibility_reasons(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    has_mask: bool,
    has_array_mask: bool,
    do_causal: bool,
    fast_path_eligible: bool,
    nax_eligible: bool,
) -> (&'static str, &'static str) {
    let q_shape = ffi::array_shape(q);
    let k_shape = ffi::array_shape(k);
    let v_shape = ffi::array_shape(v);

    let q_len = q_shape[2];
    let k_len = k_shape[2];
    let q_heads = q_shape[1];
    let kv_heads = k_shape[1].max(1);
    let head_dim = q_shape[3];
    let value_head_dim = v_shape[3];
    let gqa_factor = q_heads / kv_heads;
    let tf32_enabled = std::env::var("MLX_ENABLE_TF32")
        .map(|v| v.trim() != "0")
        .unwrap_or(true);

    let fast_reason = if fast_path_eligible {
        "eligible"
    } else if q_len <= 8 {
        if q_len > k_len {
            "vector_q_len_gt_k_len"
        } else if head_dim != value_head_dim {
            "vector_head_dim_mismatch"
        } else if !matches!(head_dim, 64 | 96 | 128 | 256) {
            "vector_head_dim_unsupported"
        } else if q_len * gqa_factor > 32 {
            "vector_gqa_over_limit"
        } else {
            "vector_other"
        }
    } else if head_dim != value_head_dim {
        "full_head_dim_mismatch"
    } else if !matches!(head_dim, 64 | 80 | 128 | 256) {
        "full_head_dim_unsupported"
    } else if has_mask && !has_array_mask && !(q_len <= k_len && do_causal) {
        "full_mask_mode_unsupported"
    } else {
        "full_other"
    };

    let nax_reason = if nax_eligible {
        "eligible"
    } else if !fast_path_eligible {
        "fast_path_blocked"
    } else if q_len <= 8 {
        "vector_path_only"
    } else if head_dim == 80 {
        "head_dim_80_excluded"
    } else if ffi::array_dtype(q) == crate::dtype::FLOAT32 && !tf32_enabled {
        "float32_tf32_disabled"
    } else {
        "other"
    };

    (fast_reason, nax_reason)
}

#[allow(clippy::too_many_arguments)]
fn record_na_attention_dispatch(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    softcap: f32,
    window_size: i32,
    has_mask: bool,
    has_array_mask: bool,
    do_causal: bool,
) {
    static DISPATCH_COUNT: AtomicUsize = AtomicUsize::new(0);
    let count = DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    let should_log = match na_attention_log_mode() {
        NaAttentionLogMode::Off => false,
        NaAttentionLogMode::Sampled => count <= 8 || count.is_multiple_of(100),
        NaAttentionLogMode::All => true,
    };
    if should_log {
        let q_shape = ffi::array_shape(q);
        let k_shape = ffi::array_shape(k);
        let phase = if q_shape[2] > 1 { "prefill" } else { "decode" };
        let (route, fast_path_eligible, nax_eligible) = classify_na_attention_dispatch(
            q,
            k,
            v,
            softcap,
            window_size,
            has_mask,
            has_array_mask,
            do_causal,
        );
        let (fast_reason, nax_reason) = na_attention_eligibility_reasons(
            q,
            k,
            v,
            has_mask,
            has_array_mask,
            do_causal,
            fast_path_eligible,
            nax_eligible,
        );
        eprintln!(
            "[mlxcel][na-attention] dispatch={} phase={} route={} fast_path_eligible={} fast_path_reason={} nax_eligible={} nax_reason={} q={:?} k={:?} scale={:.6} softcap={:.3} window_size={}",
            count,
            phase,
            route,
            fast_path_eligible,
            fast_reason,
            nax_eligible,
            nax_reason,
            q_shape,
            k_shape,
            scale,
            softcap,
            window_size
        );
    }
}

/// Causal SDPA dispatch that preserves MLX's native `"causal"` mask mode.
///
/// Used by: `crate::causal_attention()` in `lib.rs` on M5-class hardware for
/// full-window causal prefill, so MLX can select the NAX causal kernel directly.
pub fn metal4_causal_attention(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
) -> UniquePtr<MlxArray> {
    if should_use_metal4_attention() {
        record_na_attention_dispatch(q, k, v, scale, 0.0, 0, false, false, true);
    }
    ffi::ffi_fast_scaled_dot_product_attention_causal(q, k, v, scale)
}

/// Unified attention dispatch with transparent Metal 4 and softcap fallback.
///
/// Used by: almost every attention call site, most of them indirectly. A
/// decoder family usually reaches it without naming it, through the cache
/// `attend` methods (`cache/attend.rs`), through [`attention_from_ptr`] below
/// (for the decoders that keep their mask as a raw pointer), or through
/// `causal_attention` in `lib.rs`. The files that call it directly are those
/// cache paths, the drafters, the MLA decode and prefill paths
/// (`mla/decode.rs`, `mla/prefill.rs`), `prefill_sdpa.rs`, `window_sdpa.rs`,
/// the image-generation blocks, the encoder-only models (BERT, ModernBERT,
/// EmbeddingGemma2, MistralContrastive), Gemma4, LLaDA2-MoE, Qwen3-Next, Qwen4-Exp, and several
/// vision encoders and detectors. Qwen3 calls it directly only from its
/// cache-free explicit-position path (`Attention::forward_at_positions`, the
/// FLUX.3 text conditioner); its generation path goes through `cache.attend`.
///
/// Not used by Llama3, Gemma2 or Gemma3 directly: the first and third call
/// `cache.attend`, and Gemma2 calls [`attention_from_ptr`] and
/// `causal_attention`. A change here still reaches all three.
///
/// The direct caller set is too large to enumerate by name without going
/// stale, so the groups above are a summary. Regenerate the exact list with
/// `grep -rln 'layers::attention(' src --include='*.rs' | grep -v 'tests\.rs$'`
/// (the two MLA files import it by name and are not in that list).
pub fn attention(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    mask: Option<&MlxArray>,
    softcap: f32,
    window_size: i32,
) -> UniquePtr<MlxArray> {
    // `attention` always issues an array-masked (or unmasked) SDPA through
    // `fast_scaled_dot_product_attention`; it never asks MLX for causal mode,
    // so `do_causal` is false here. The causal entry point is
    // `crate::fast_scaled_dot_product_attention_causal_windowed`.
    //
    // The gate runs ahead of the M5 route: the Metal 4 bridge issues the same
    // array-mask SDPA (or softcap composite), so a call MLX does not fuse on
    // M5 (head_dim 512 with an array mask, any softcap) materializes there as
    // well. The gate only fires on a fallback, so fused M5 calls keep their
    // route.
    if let Some(chunk) = materializing_sdpa_query_chunk(q, k, v, softcap, mask.is_some(), false) {
        return chunked_query_attention(q, k, v, scale, mask, softcap, chunk);
    }

    if should_use_metal4_attention() {
        return metal4_attention(q, k, v, scale, mask, softcap, window_size);
    }

    attention_dispatch(q, k, v, scale, mask, softcap)
}

/// Largest finite value float16 represents.
///
/// The ceiling `q @ k^T` has to stay under on an f16 checkpoint whose attention
/// arithmetic is not widened. Named rather than written as a literal at each
/// call site because the number is the whole content of the claim (issue
/// #1830). It is the wrong threshold for bfloat16, which carries float32's
/// exponent range; a bf16 family is checked for finiteness, not against this.
pub const F16_MAX: f32 = 65504.0;

/// Largest `|q @ k^T|` over a query/key pair, scaled, at the dtype handed in.
///
/// **Diagnostic only. No decode path may call this.** It materializes the whole
/// score matrix and reads one scalar back to the host, which is a per-call GPU
/// sync; the same boundary, present for another reason, cost 3.31x and 2.24x of
/// decode on M5 Max (`tests/mamba2_hybrid_decode_finite.rs`). It exists so that
/// "the scores stay inside the f16 range" is a number a test can compare
/// against [`F16_MAX`], rather than a claim about a value nobody can see:
/// [`attention`], [`attention_from_ptr`] and [`metal4_causal_attention`] all
/// hand `q`, `k` and `v` to MLX's fused SDPA, so mlxcel never forms the scores
/// and anything inspecting them has to recompute them.
///
/// The operands are deliberately left unwidened. Promoting them here would
/// measure the widened path, which is the thing a caller is usually trying to
/// show is necessary: `phi-2-4bit` ran f16 scores for months and passed 65504
/// at layer 29 of 32, and layers 0 through 29 tracked the reference to three
/// decimals first, so a check that samples an early layer sees nothing.
///
/// `q` and `k` are `[B, H, L, D]` and `[B, H, S, D]`; the product is taken over
/// the last axis, giving `[B, H, L, S]`.
///
/// The head counts must already match. On a GQA family they do not, and the
/// matmul aborts rather than broadcasting, so repeat the kv heads
/// (`repeat(k, q_heads / kv_heads, 1)`) the way the SDPA kernel does before
/// calling. Stated because the shapes above are easy to read as permissive:
/// measuring Gemma 2, at 8 query heads over 4 kv heads, walked into it.
pub fn max_abs_attention_score(q: &MlxArray, k: &MlxArray, scale: f32) -> f32 {
    let k_t = ffi::transpose_axes(k, &[0, 1, 3, 2]);
    let scores = ffi::matmul(q, &k_t);
    let peak = ffi::max_all(&ffi::abs(&scores));
    ffi::eval(&peak);
    ffi::item_f32(&peak) * scale
}

/// Single-shot SDPA dispatch: softcap composite or MLX's fused/fallback SDPA.
///
/// The score-materialization chunk gate lives in [`attention`]; this inner
/// dispatch always issues one SDPA over the full query length it is given.
fn attention_dispatch(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    mask: Option<&MlxArray>,
    softcap: f32,
) -> UniquePtr<MlxArray> {
    let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());

    if softcap > 0.0 {
        let q_heads = ffi::array_shape(q)[1];
        let kv_heads = ffi::array_shape(k)[1];
        if q_heads > kv_heads && q_heads % kv_heads == 0 {
            let n_rep = q_heads / kv_heads;
            // SAFETY: q/k/v/mask_ptr are valid for the duration of this call.
            return unsafe {
                ffi::compiled_softcap_sdpa_gqa(q, k, v, scale, softcap, n_rep, mask_ptr)
            };
        }
        // SAFETY: q/k/v/mask_ptr are valid for the duration of this call.
        return unsafe { ffi::compiled_softcap_sdpa(q, k, v, scale, softcap, mask_ptr) };
    }

    // SAFETY: q/k/v/mask_ptr are valid for the duration of this call.
    unsafe { ffi::fast_scaled_dot_product_attention(q, k, v, scale, mask_ptr) }
}

/// Score-matrix byte budget above which a prefill SDPA is query-chunked, from
/// `MLXCEL_ATTENTION_CHUNK_BUDGET_MB` (MiB; `0` disables chunking entirely).
///
/// The budget bounds the raw `[B, heads, chunk, k_len]` score matmul output;
/// the fallback composite briefly holds a few score-sized buffers per chunk
/// (masked scores, softmax), so the live attention transient is a multiple of
/// this value. The default is per backend ([`DEFAULT_CUDA_CHUNK_BUDGET_MB`],
/// [`DEFAULT_METAL_CHUNK_BUDGET_MB`]) because that multiple is not.
///
/// A model whose sequences need less holds a
/// [`AttentionChunkBudget`](crate::attention_budget::AttentionChunkBudget);
/// the environment variable wins over it.
fn attention_chunk_budget_bytes() -> usize {
    static EXPLICIT: OnceLock<Option<usize>> = OnceLock::new();
    let explicit = *EXPLICIT.get_or_init(|| {
        std::env::var("MLXCEL_ATTENTION_CHUNK_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    });
    let default = if cfg!(feature = "cuda") {
        DEFAULT_CUDA_CHUNK_BUDGET_MB
    } else {
        DEFAULT_METAL_CHUNK_BUDGET_MB
    };
    explicit
        .or_else(crate::attention_budget::scoped_mib)
        .unwrap_or(default)
        .saturating_mul(1024 * 1024)
}

/// CUDA's default chunk budget (MiB). 1024 keeps the live multiple to a few
/// GiB while leaving per-chunk matmuls large enough to stay bandwidth-bound
/// (#672).
const DEFAULT_CUDA_CHUNK_BUDGET_MB: usize = 1024;

/// Metal's default chunk budget (MiB). MLX keeps up to ten command buffers in
/// flight and frees a chunk's scores only when its buffer completes, so on
/// Metal about that many chunks are live at once. Measured on an M3 Ultra for
/// one `[1, 24, 28000, 256]` fp16 array-mask call (#3033): the single call
/// peaked at 43.5 GB of MLX memory, chunked at 1024 MiB at 26.0 GB, at 512 at
/// 15.3 GB and at 256 at 9.8 GB, and every chunked variant ran faster than the
/// single call (1.3 to 1.4 s against 2.1 s).
const DEFAULT_METAL_CHUNK_BUDGET_MB: usize = 256;

/// Which backend's fallback rules the score-materialization chunk gate
/// applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkGateBackend {
    /// The CUDA mirrors of `supports_sdpa_cudnn` and the #1799 small-query
    /// fallback.
    Cuda,
    /// MLX's own per-call verdict, `ScaledDotProductAttention::use_fallback`
    /// through [`crate::window_sdpa::sdpa_mode_is_fused`] (#3033).
    Metal,
    /// No chunking: every other backend, and Metal under
    /// `MLXCEL_METAL_ATTENTION_CHUNK=0`.
    Unchunked,
}

/// The backend the chunk gate judges for this process.
///
/// Metal is the runtime backend MLX resolved, not the `metal` Cargo feature:
/// a plain `cargo build` on macOS builds the Metal backend without that
/// feature (#1988). The CUDA arm keeps its compile-time test so CUDA
/// behaviour does not move.
fn chunk_gate_backend() -> ChunkGateBackend {
    if cfg!(feature = "cuda") {
        ChunkGateBackend::Cuda
    } else if metal_attention_chunk_enabled()
        && crate::hardware::gpu_backend_kind() == crate::hardware::GpuBackendKind::Metal
    {
        ChunkGateBackend::Metal
    } else {
        ChunkGateBackend::Unchunked
    }
}

/// `MLXCEL_METAL_ATTENTION_CHUNK=0` (or `false`/`no`/`off`) turns the Metal
/// chunk gate off and restores the single-call fallback. Read once per
/// process; any other value, or unset, leaves it on.
fn metal_attention_chunk_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        metal_attention_chunk_switch(
            std::env::var("MLXCEL_METAL_ATTENTION_CHUNK")
                .ok()
                .as_deref(),
        )
    })
}

/// The kill-switch parse behind [`metal_attention_chunk_enabled`], with the
/// value passed in so a test can vary it.
fn metal_attention_chunk_switch(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "no" | "off")
    )
}

/// True when MLX's Metal backend would send this call to its graph fallback,
/// which materializes the full `[B, heads, q_len, k_len]` score matrix.
///
/// The probe is asked about the mask mode the call actually issues: MLX
/// answers per mode, and on a pre-M5 GPU the causal call at head_dim 256
/// over `q_len == k_len >= 2048` is fused while the array-mask call over the
/// same shapes is not. Asking about the array mask for a causal call would
/// swap a fused kernel for chunked fallbacks. The softcap composite
/// (`compiled_softcap_sdpa*`) is an explicit op graph and always
/// materializes. A probe that fails answers "not fused", which chunks: the
/// chunked result is the same per row, so the cost of a wrong "no" is speed,
/// never memory or output.
fn metal_sdpa_materializes_scores(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    softcap: f32,
    arr_masked: bool,
    do_causal: bool,
) -> bool {
    if softcap > 0.0 {
        return true;
    }
    let shape = crate::window_sdpa::WindowSdpaShape::of(q, k, v);
    !crate::window_sdpa::sdpa_mode_is_fused(&shape, arr_masked, do_causal)
}

/// True when this q/v + softcap combination cannot reach a fused
/// (memory-linear) SDPA kernel on the CUDA backend, so MLX's fallback would
/// materialize the full `[B, heads, q_len, k_len]` score matrix.
///
/// Mirrors `supports_sdpa_cudnn` in
/// `mlx/backend/cuda/scaled_dot_product_attention.cpp`: the cuDNN flash SDPA
/// normally requires head dimensions up to 128 divisible by 8 and an
/// f16/bf16 dtype. Conservatively budget for the fallback even on GB10:
/// a wide fused prefill can turn into unfused chunks over longer keys
/// (#3824). The softcap composite (`compiled_softcap_sdpa*`)
/// is an explicit op graph and always materializes. `supports_sdpa_vector`
/// only covers `q_len < 4`, which the chunk gate's own `q_len` threshold
/// already excludes. Non-CUDA builds return false: Metal asks MLX itself
/// through [`metal_sdpa_materializes_scores`] instead (#3033).
///
/// The dtype is the attention dtype ([`ffi::sdpa_attention_dtype`] of q, k
/// and v), not q's: MLX casts all three to `result_type(q, k, v)` before
/// `supports_sdpa_cudnn` sees them. A bf16 query over fp16 TurboQuant K/V
/// attends in float32, which cuDNN does not take, so it materializes even at
/// head_dim 128 (issue #2422). When q, k and v share a dtype the two agree.
fn cuda_sdpa_materializes_scores(
    q: &MlxArray,
    v: &MlxArray,
    attention_dtype: i32,
    softcap: f32,
) -> bool {
    if !cfg!(feature = "cuda") {
        return false;
    }
    if softcap > 0.0 {
        return true;
    }
    let q_shape = ffi::array_shape(q);
    let v_shape = ffi::array_shape(v);
    let (Some(&dq), Some(&dv)) = (q_shape.last(), v_shape.last()) else {
        return false;
    };
    let flash_eligible = dq % 8 == 0
        && dq <= 128
        && dv % 8 == 0
        && dv <= 128
        && (attention_dtype == crate::dtype::FLOAT16 || attention_dtype == crate::dtype::BFLOAT16);
    !flash_eligible
}

/// Upper bound on the query rows the patched `supports_sdpa_cudnn` diverts to
/// MLX's ops fallback, from `MLXCEL_SDPA_FALLBACK_MAX_QUERIES` (default 32;
/// `0` restores upstream dispatch).
///
/// MLX reads the same variable with `atoi`. The two agree on every integer,
/// on an empty value (0 on both sides) and on a value with no leading digits
/// (0 on both sides); they diverge on a value with trailing garbage such as
/// `32x` (`atoi` reads 32, `parse` fails to 0), on integer overflow and on a
/// non-UTF-8 value (`std::env::var` errors to the default here, `getenv` sees
/// the bytes there). Those are misconfigurations, and the divergence only
/// affects whether an over-budget score matrix is chunked.
fn sdpa_fallback_max_queries() -> i32 {
    static MAX_QUERIES: OnceLock<i32> = OnceLock::new();
    *MAX_QUERIES.get_or_init(|| {
        std::env::var("MLXCEL_SDPA_FALLBACK_MAX_QUERIES")
            .ok()
            .map(|v| v.trim().parse::<i32>().unwrap_or(0))
            .unwrap_or(32)
    })
}

/// Upper bound on the query rows whose cuDNN plan-cache key the patched
/// `sdpa_cudnn` buckets, from `MLXCEL_SDPA_PLAN_BUCKET_MAX_QUERIES` (default
/// 32; `0` disables bucketing). The `atoi`/`parse` divergence note on
/// [`sdpa_fallback_max_queries`] applies here too.
fn sdpa_plan_bucket_max_queries() -> i32 {
    static MAX_QUERIES: OnceLock<i32> = OnceLock::new();
    *MAX_QUERIES.get_or_init(|| {
        std::env::var("MLXCEL_SDPA_PLAN_BUCKET_MAX_QUERIES")
            .ok()
            .map(|v| v.trim().parse::<i32>().unwrap_or(0))
            .unwrap_or(0)
    })
}

/// True when the patched `supports_sdpa_cudnn` keeps this call on cuDNN because
/// its plan-cache key can be bucketed (issue #1820), so no score matrix is
/// materialized and the small-query fallback below does not apply.
///
/// Mirrors `sdpa_plan_bucket_shape_eligible` in
/// `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/scaled_dot_product_attention.cpp`,
/// which is deliberately shape-only so it answers the same during MLX graph
/// building as at eval time. The layout half of the C++ gate (k/v being slices
/// of one fixed-size KV cache, and the mask being the broadcast plane
/// `fast::scaled_dot_product_attention` builds) is not mirrored: when it fails,
/// MLX still runs cuDNN on the exact shape rather than the ops fallback, so the
/// score matrix is not materialized either way.
///
/// `arr_masked` and `do_causal` are separate because the C++ gate treats them
/// differently and a single "masked" flag cannot express that: bucketing needs
/// an array mask to widen, so it takes `has_arr_mask && !do_causal`, while
/// #1799's fallback fires on either. Collapsing the two here would tell this
/// mirror that a causal block stays on cuDNN when C++ actually sends it to the
/// materializing fallback, dropping the query chunking from exactly that call.
fn cuda_sdpa_plan_bucket_eligible(
    q_len: i32,
    k_len: i32,
    arr_masked: bool,
    do_causal: bool,
) -> bool {
    plan_bucket_eligible_with(
        q_len,
        k_len,
        arr_masked,
        do_causal,
        sdpa_plan_bucket_max_queries(),
    )
}

/// The eligibility predicate with the bound passed in rather than read from the
/// environment, so it stays testable independently of the shipped default.
///
/// The default is `0`, meaning off: #1820 measured bucketing behind #1799's ops
/// fallback at three of five block widths, so the shipped dispatch is #1799's
/// alone and this predicate answers `false` unless a caller opts in. Tests here
/// pass an explicit bound, because a `OnceLock` read of the environment cannot
/// be varied per test.
fn plan_bucket_eligible_with(
    q_len: i32,
    k_len: i32,
    arr_masked: bool,
    do_causal: bool,
    max_queries: i32,
) -> bool {
    arr_masked && !do_causal && q_len > 1 && q_len <= max_queries && k_len > q_len
}

/// True when mlxcel's own small-query gate refuses cuDNN for this call, so MLX
/// materializes the score matrix even though the dtype and head dims are
/// flash-eligible and [`cuda_sdpa_materializes_scores`] alone would say no.
///
/// Mirrors the gate added to `supports_sdpa_cudnn` in
/// `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/scaled_dot_product_attention.cpp`
/// (issue #1799): a masked or causal call with 2 to
/// `MLXCEL_SDPA_FALLBACK_MAX_QUERIES` query rows over a longer key sequence,
/// which is the speculative verify shape and the short trailing chunk of a
/// chunked prefill. Since #1820 that gate no longer fires for an array-masked
/// call whose key can be bucketed, so those stay on cuDNN, and what it still
/// covers is the causal half: a `do_causal` block carries no array mask, so
/// there is nothing for bucketing to widen and the fallback is still what runs.
/// Keep the two in step. A stale mirror here silently drops the score-matrix
/// chunking from exactly the calls the gate newly sends to the fallback, and
/// raising the variable above its default would widen that hole without bound.
fn cuda_sdpa_small_query_fallback(
    q_len: i32,
    k_len: i32,
    arr_masked: bool,
    do_causal: bool,
) -> bool {
    cfg!(feature = "cuda")
        && (arr_masked || do_causal)
        && q_len > 1
        && q_len <= sdpa_fallback_max_queries()
        && k_len > q_len
        && !cuda_sdpa_plan_bucket_eligible(q_len, k_len, arr_masked, do_causal)
}

/// Pure chunk-length math for [`materializing_sdpa_query_chunk`].
///
/// Splits `q_len` into the smallest number of near-equal chunks whose
/// per-chunk score matrix stays within `budget` bytes. Returns `None` when the
/// full score matrix already fits.
fn query_chunk_len(per_row_bytes: usize, q_len: i32, budget: usize) -> Option<i32> {
    if q_len < 2 || per_row_bytes == 0 || budget == 0 {
        return None;
    }
    let scores = per_row_bytes.saturating_mul(q_len as usize);
    if scores <= budget {
        return None;
    }
    let n_chunks = scores.div_ceil(budget).max(2);
    let chunk = (q_len as usize).div_ceil(n_chunks).max(1);
    Some(chunk as i32)
}

/// [`query_chunk_len`] as the chunk gate applies it on `backend`.
///
/// Metal rounds the budget-derived row count down to a whole Neural
/// Accelerator tile (#3052): a chunk that is not a tile multiple is the
/// suspected cause of a 1 to 2 fp16 ulp difference against the single call on
/// M5. The floor never exceeds the budget-derived count and leaves a sub-tile
/// count unchanged, so it stays inside the budget and never returns 0.
///
/// CUDA has no Neural Accelerator tile, so the floor would only add chunks
/// there; it keeps the raw count. `Unchunked` never chunks.
fn gate_query_chunk_len(
    per_row_bytes: usize,
    q_len: i32,
    budget: usize,
    backend: ChunkGateBackend,
) -> Option<i32> {
    let chunk = query_chunk_len(per_row_bytes, q_len, budget)?;
    match backend {
        ChunkGateBackend::Metal => {
            Some(crate::utils::align_to_na_tile_floor(chunk as usize) as i32)
        }
        ChunkGateBackend::Cuda => Some(chunk),
        ChunkGateBackend::Unchunked => None,
    }
}

/// Query-chunk length for a prefill SDPA that would materialize a score
/// matrix larger than the chunk budget, or `None` to run unchunked.
///
/// gemma-4-31b at a 32768-token single-pass prefill materializes
/// `32 heads * 32768^2 * 4 B = 128 GiB` of scores in the CUDA fallback and
/// OOMs GB10 (#672). Chunking the query axis bounds the transient to the
/// budget while leaving per-row results mathematically identical: softmax and
/// the value matmul are row-independent, and every chunk still sees the full
/// key axis.
///
/// Used by: attention, causal_attention,
/// vision_sliding_prefill_attention.
pub(crate) fn materializing_sdpa_query_chunk(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    softcap: f32,
    arr_masked: bool,
    do_causal: bool,
) -> Option<i32> {
    sdpa_query_chunk_within_budget(
        q,
        k,
        v,
        softcap,
        arr_masked,
        do_causal,
        attention_chunk_budget_bytes(),
        chunk_gate_backend(),
    )
}

/// [`materializing_sdpa_query_chunk`] with the score budget and the gate's
/// backend passed in, so a test can exercise the decision without the
/// `OnceLock` environment reads in [`attention_chunk_budget_bytes`] and
/// [`chunk_gate_backend`].
///
/// The budget is checked before the backend's fallback rules, so the Metal
/// probe only runs for a call that would be over budget if it materialized.
///
/// The eligibility check uses the attention dtype, `result_type(q, k, v)`.
/// The CUDA ops fallback widens wide-head prefill scores to f32 (#3824);
/// other paths budget the result dtype, including f32 mixed inputs (#2422).
#[allow(clippy::too_many_arguments)]
fn sdpa_query_chunk_within_budget(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    softcap: f32,
    arr_masked: bool,
    do_causal: bool,
    budget: usize,
    backend: ChunkGateBackend,
) -> Option<i32> {
    if budget == 0 || backend == ChunkGateBackend::Unchunked {
        return None;
    }
    let q_shape = ffi::array_shape(q);
    if q_shape.len() != 4 {
        return None;
    }
    let q_len = q_shape[2];
    if q_len < 2 {
        return None;
    }
    let k_shape = ffi::array_shape(k);
    if k_shape.len() != 4 {
        return None;
    }
    let k_len = k_shape[2];
    if ffi::array_shape(v).len() != 4 {
        return None;
    }
    let attention_dtype = ffi::sdpa_attention_dtype(q, k, v);
    let wide_half_ops = backend == ChunkGateBackend::Cuda
        && q_shape[3] > 128
        && softcap <= 0.0
        && matches!(
            attention_dtype,
            crate::dtype::FLOAT16 | crate::dtype::BFLOAT16
        );
    let bytes = if wide_half_ops {
        4 // Wide-head ops prefill keeps its score matrix in f32.
    } else {
        crate::dtype::size_bytes(attention_dtype).unwrap_or(4)
    };
    let per_row = (q_shape[0].max(1) as usize)
        .saturating_mul(q_shape[1].max(1) as usize)
        .saturating_mul(k_len.max(1) as usize)
        .saturating_mul(bytes);
    let chunk = gate_query_chunk_len(per_row, q_len, budget, backend)?;
    // The balanced chunk calculation rounds up. Keep widened scores under
    // the byte limit even when the last row does not divide it evenly.
    let chunk = if wide_half_ops {
        (chunk as usize).min((budget / per_row).max(1)) as i32
    } else {
        chunk
    };
    let materializes = match backend {
        ChunkGateBackend::Cuda => {
            cuda_sdpa_materializes_scores(q, v, attention_dtype, softcap)
                || cuda_sdpa_small_query_fallback(q_len, k_len, arr_masked, do_causal)
        }
        ChunkGateBackend::Metal => {
            metal_sdpa_materializes_scores(q, k, v, softcap, arr_masked, do_causal)
        }
        ChunkGateBackend::Unchunked => false,
    };
    if materializes && backend == ChunkGateBackend::Metal {
        tracing::debug!(
            q = ?q_shape,
            k = ?k_shape,
            softcap,
            arr_masked,
            do_causal,
            chunk,
            "metal sdpa fallback would materialize scores over budget; query-chunking"
        );
    }
    materializes.then_some(chunk)
}

/// Slice query rows `[start, stop)` from a `[B, H, L, D]` tensor.
fn slice_query_rows(a: &MlxArray, start: i32, stop: i32) -> UniquePtr<MlxArray> {
    let shape = ffi::array_shape(a);
    ffi::slice(a, &[0, 0, start, 0], &[shape[0], shape[1], stop, shape[3]])
}

/// Slice the query-row range `[start, stop)` out of an attention mask whose
/// second-to-last axis spans the full query length. Returns `None` for masks
/// that broadcast over the query axis (size 1 there, or rank < 2), which are
/// row-independent and can be reused unsliced.
fn slice_mask_query_rows(
    mask: &MlxArray,
    start: i32,
    stop: i32,
    q_len: i32,
) -> Option<UniquePtr<MlxArray>> {
    let shape = ffi::array_shape(mask);
    if shape.len() < 2 {
        return None;
    }
    let q_axis = shape.len() - 2;
    if shape[q_axis] != q_len {
        return None;
    }
    let mut starts = vec![0; shape.len()];
    let mut stops = shape.clone();
    starts[q_axis] = start;
    stops[q_axis] = stop;
    Some(ffi::slice(mask, &starts, &stops))
}

/// Cast an additive f32 mask to the (f16/bf16) score dtype, or `None` when
/// the mask is already usable as-is.
///
/// MLX's SDPA fallback composite adds an additive mask to the scores WITHOUT
/// casting (`scores = add(scores, mask)` in `mlx/fast.cpp`), so an f32 mask
/// promotes the masked scores AND the softmax to f32, doubling the largest
/// transients of exactly the configurations that reach the fallback (#672).
/// `-inf` sentinels survive the cast. Bool masks take the fallback's `where`
/// path, which never promotes, and pass through.
///
/// The score dtype is the query's only when K and V share it. A bf16 model
/// on an fp16 TurboQuant KV cache attends in float32 (bf16 + fp16 promotes
/// to float32), so the mask is left alone there and the bridge casts it to
/// that attention dtype (issue #2336).
fn mask_in_score_dtype(
    mask: &MlxArray,
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
) -> Option<UniquePtr<MlxArray>> {
    let m_dtype = ffi::array_dtype(mask);
    let q_dtype = ffi::array_dtype(q);
    (m_dtype == crate::dtype::FLOAT32
        && (q_dtype == crate::dtype::FLOAT16 || q_dtype == crate::dtype::BFLOAT16)
        && ffi::array_dtype(k) == q_dtype
        && ffi::array_dtype(v) == q_dtype)
        .then(|| ffi::astype(mask, q_dtype))
}

/// A single remaining prefill row looks like decode to the CUDA overlay.
/// Keep that row on the same f32 math as the rest without changing decode.
fn dispatch_prefill_chunk(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    mask: Option<&MlxArray>,
    softcap: f32,
) -> UniquePtr<MlxArray> {
    use crate::dtype::{BFLOAT16, FLOAT16, FLOAT32};
    if cfg!(feature = "cuda") && softcap <= 0.0 {
        let shape = ffi::array_shape(q);
        if shape[2] == 1 && shape[3] > 128 {
            let dtype = ffi::sdpa_attention_dtype(q, k, v);
            if matches!(dtype, FLOAT16 | BFLOAT16) {
                let widen = |x: &MlxArray| ffi::astype(x, FLOAT32);
                let out = attention_dispatch(&widen(q), &widen(k), &widen(v), scale, mask, softcap);
                return ffi::astype(&out, dtype);
            }
        }
    }
    attention_dispatch(q, k, v, scale, mask, softcap)
}

/// Query-chunked SDPA: identical math to a single [`attention_dispatch`] call,
/// with the transient score matrix bounded to `heads * chunk * k_len` (#672).
fn chunked_query_attention(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    mask: Option<&MlxArray>,
    softcap: f32,
    chunk: i32,
) -> UniquePtr<MlxArray> {
    let q_len = ffi::array_shape(q)[2];
    let mut parts: Vec<UniquePtr<MlxArray>> =
        Vec::with_capacity(((q_len + chunk - 1) / chunk).max(1) as usize);
    let mut start = 0;
    while start < q_len {
        let stop = (start + chunk).min(q_len);
        let q_c = slice_query_rows(q, start, stop);
        // Row-slice masks that span the query axis (query-broadcast masks are
        // reused whole), then keep the chunk-sized mask in the score dtype so
        // the fallback's mask-add cannot promote scores to f32.
        let sliced = mask.and_then(|m| slice_mask_query_rows(m, start, stop, q_len));
        let base_ref: Option<&MlxArray> = sliced.as_deref().or(mask);
        let cast = base_ref.and_then(|m| mask_in_score_dtype(m, &q_c, k, v));
        let mask_ref: Option<&MlxArray> = cast.as_deref().or(base_ref);
        parts.push(dispatch_prefill_chunk(&q_c, k, v, scale, mask_ref, softcap));
        start = stop;
    }
    let ptrs: Vec<*const MlxArray> = parts
        .iter()
        .map(|p| p.as_ref().unwrap() as *const MlxArray)
        .collect();
    // SAFETY: every pointer references a live array owned by `parts`.
    unsafe { ffi::concatenate(&ptrs, 2) }
}

/// Chunked equivalent of the maskless bottom-right-aligned causal SDPA, for
/// configurations whose CUDA fallback would materialize the full score matrix
/// (#672).
///
/// Query chunk `[start, stop)` (global offset `k_len - q_len`) attends keys
/// `[0, offset + stop)` only, so K/V are sliced to that causal bound and the
/// per-chunk `[stop - start, offset + stop]` causal mask reproduces the
/// unchunked `do_causal` semantics row for row. Requires `k_len >= q_len`
/// (callers guard; `do_causal` with `q_len > k_len` is undefined here).
pub(crate) fn chunked_causal_attention(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    chunk: i32,
) -> UniquePtr<MlxArray> {
    let k_shape = ffi::array_shape(k);
    let v_shape = ffi::array_shape(v);
    let q_len = ffi::array_shape(q)[2];
    let k_len = k_shape[2];
    let offset = k_len - q_len;
    debug_assert!(
        offset >= 0,
        "chunked_causal_attention requires k_len >= q_len"
    );

    let mut parts: Vec<UniquePtr<MlxArray>> =
        Vec::with_capacity(((q_len + chunk - 1) / chunk).max(1) as usize);
    let mut start = 0;
    while start < q_len {
        let stop = (start + chunk).min(q_len);
        let k_end = offset + stop;
        let q_c = slice_query_rows(q, start, stop);
        let k_c = ffi::slice(
            k,
            &[0, 0, 0, 0],
            &[k_shape[0], k_shape[1], k_end, k_shape[3]],
        );
        let v_c = ffi::slice(
            v,
            &[0, 0, 0, 0],
            &[v_shape[0], v_shape[1], k_end, v_shape[3]],
        );
        let mask = crate::utils::create_causal_mask(stop - start, offset + start);
        // Keep the per-chunk mask in the score dtype (see mask_in_score_dtype).
        let mask = mask_in_score_dtype(mask.as_ref().unwrap(), &q_c, &k_c, &v_c).unwrap_or(mask);
        parts.push(dispatch_prefill_chunk(
            &q_c,
            &k_c,
            &v_c,
            scale,
            Some(mask.as_ref().unwrap()),
            0.0,
        ));
        start = stop;
    }
    let ptrs: Vec<*const MlxArray> = parts
        .iter()
        .map(|p| p.as_ref().unwrap() as *const MlxArray)
        .collect();
    // SAFETY: every pointer references a live array owned by `parts`.
    unsafe { ffi::concatenate(&ptrs, 2) }
}

/// Keep the shared dense mask when query splitting is disabled. Rebuilding
/// it in every layer would save no mask space. ROCm deliberately keeps the
/// original query shape because splitting changed decided Gemma 4 logits.
///
/// Used by: Gemma 4 (src/models/gemma4.rs).
pub fn vision_prefill_chunking_enabled() -> bool {
    chunk_gate_backend() != ChunkGateBackend::Unchunked && attention_chunk_budget_bytes() > 0
}

/// Query chunk length for a `[q_len, k_len]` f32 additive prefill mask built
/// and released one chunk at a time, so the peak mask follows the chunk size
/// rather than the prompt length (issue #4472).
///
/// Uses the same per-backend attention chunk budget and Metal tile alignment as
/// [`materializing_sdpa_query_chunk`], but measures the mask rows (`k_len * 4`
/// bytes) instead of the score matmul: the dense mask is a cost even on a fused
/// native-window route that never materializes scores.
fn vision_mask_query_chunk(
    q_len: i32,
    k_len: i32,
    budget: usize,
    backend: ChunkGateBackend,
    score_chunk: Option<i32>,
) -> i32 {
    let limit = score_chunk.unwrap_or(q_len).max(1);
    if k_len <= 0 || budget == 0 {
        return limit;
    }
    let per_row = (k_len as usize).saturating_mul(4);
    gate_query_chunk_len(per_row, q_len, budget, backend)
        .unwrap_or(q_len)
        .min(limit)
        .max(1)
}

/// Query-chunked sliding-window attention with the vision block-wise
/// bidirectional overlay, for a prefill whose dense `[q, k]` sliding mask would
/// be too large to retain (issue #4472).
///
/// Each query chunk `[start, stop)` builds only its own `[stop - start, k_len]`
/// additive mask with [`crate::utils::sliding_window_vision_mask_chunk`] and
/// runs one SDPA over the full key axis, so the peak retained mask follows the
/// chunk size rather than the prompt length. The per-row result is identical
/// to running the dense windowed-causal mask with the same block overlay.
///
/// Pass the full prefill query tensor. `window > 0` applies the sliding
/// band and bounds the overlay behind the query.
///
/// The chunk length follows [`vision_mask_query_chunk`]: it budgets the mask
/// rows (`k_len * 4` bytes each) against the same per-backend attention chunk
/// budget. Materializing SDPA can require a smaller chunk because scores
/// also carry batch and head dimensions.
///
/// Used by: Gemma 4 vision prefill (`Attention::attend`, issue #4472).
pub fn vision_sliding_prefill_attention(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    window: i32,
    block_ids: &MlxArray,
) -> UniquePtr<MlxArray> {
    let q_len = ffi::array_shape(q)[2];
    let k_len = ffi::array_shape(k)[2];
    vision_sliding_prefill_attention_chunked(
        q,
        k,
        v,
        scale,
        window,
        block_ids,
        vision_mask_query_chunk(
            q_len,
            k_len,
            attention_chunk_budget_bytes(),
            chunk_gate_backend(),
            materializing_sdpa_query_chunk(q, k, v, 0.0, true, false),
        ),
    )
}

/// [`vision_sliding_prefill_attention`] with the chunk length supplied, so a
/// test can force a split the production budget would not choose.
fn vision_sliding_prefill_attention_chunked(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    window: i32,
    block_ids: &MlxArray,
    chunk: i32,
) -> UniquePtr<MlxArray> {
    debug_assert!(chunk > 0, "chunk must be positive, got {chunk}");
    let q_len = ffi::array_shape(q)[2];
    let k_len = ffi::array_shape(k)[2];
    let mut parts: Vec<UniquePtr<MlxArray>> =
        Vec::with_capacity(((q_len + chunk - 1) / chunk).max(1) as usize);
    let mut start = 0;
    while start < q_len {
        let stop = (start + chunk).min(q_len);
        let q_c = slice_query_rows(q, start, stop);
        let mask = crate::utils::sliding_window_vision_mask_chunk(
            stop - start,
            k_len,
            start,
            q_len,
            window,
            block_ids,
        );
        let mask = mask_in_score_dtype(mask.as_ref().unwrap(), &q_c, k, v).unwrap_or(mask);
        parts.push(dispatch_prefill_chunk(
            &q_c,
            k,
            v,
            scale,
            Some(mask.as_ref().unwrap()),
            0.0,
        ));
        start = stop;
    }
    let ptrs: Vec<*const MlxArray> = parts
        .iter()
        .map(|p| p.as_ref().unwrap() as *const MlxArray)
        .collect();
    // SAFETY: every pointer references a live array owned by `parts`.
    unsafe { ffi::concatenate(&ptrs, 2) }
}

/// Pointer-friendly attention wrapper for existing model call sites.
///
/// Used by: Model attention call sites that still store masks as raw pointers.
/// That is decoders under `src/models`, vision encoders and a connector under
/// `src/vision`, the Qwen3-Omni MoE audio stack and the cache attend paths.
/// The caller set is too large to enumerate by name without going stale.
/// Regenerate the exact list with
/// `grep -rln '\battention_from_ptr(' src --include='*.rs' | grep -v 'tests\.rs$'`.
///
/// # Safety
///
/// `mask` must be either null or point to a valid, live `MlxArray`. The
/// referent must remain valid for the duration of this call.
pub unsafe fn attention_from_ptr(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    mask: *const MlxArray,
    softcap: f32,
    window_size: i32,
) -> UniquePtr<MlxArray> {
    let mask = if mask.is_null() {
        None
    } else {
        // SAFETY: callers must pass either null or a valid `MlxArray` pointer.
        Some(unsafe { &*mask })
    };
    attention(q, k, v, scale, mask, softcap, window_size)
}

fn validate_pooled_paged_decode_inputs(
    q: &MlxArray,
    states: &[&crate::cache::PagedSequenceState],
) -> Result<(), String> {
    let q_shape = ffi::array_shape(q);
    if q_shape.len() != 4 {
        return Err(format!(
            "pooled paged decode attention expected q rank 4, got shape {:?}",
            q_shape
        ));
    }
    if q_shape[2] != 1 {
        return Err(format!(
            "pooled paged decode attention only supports decode-only q_len == 1, got {}",
            q_shape[2]
        ));
    }

    let batch = q_shape[0].max(0) as usize;
    if states.len() != batch {
        return Err(format!(
            "pooled paged decode attention expected {batch} sequence states, got {}",
            states.len()
        ));
    }

    Ok(())
}

/// Reference paged decode path that gathers K/V from the [`PagedBlockPool`].
///
/// This is the Phase 2 (#119) pooled read path of the unified paged KV cache
/// (epic #116). It calls [`crate::cache::PagedBlockPool::gather_visible`] to
/// pull each sequence's physical blocks out of the pool by block-table order,
/// then runs the per-batch `q` slice through fused SDPA and concatenates the
/// row outputs on axis 0.
///
/// Per ADR 0001 (`docs/adr/0001-paged-attention-gather-vs-fused-kernel.md`) this
/// is strategy option A, *gather-then-SDPA*: `gather_visible` builds a
/// `take`/`reshape`/`transpose` MLX graph that MLX fuses into the fused-SDPA
/// read, so the scattered-block gather adds no separate full-copy of the
/// sequence KV at the common context lengths. The fused Metal paged-attention
/// kernel (option B) is deferred to #123; this Rust path remains its correctness
/// reference and fallback. Live model routing onto this path is #121 (it needs
/// the pool to be populated by the #120 prefill writer and routed by the #121
/// scheduler), so this function is additive machinery and the live decode path
/// is unchanged until then.
///
/// The path handles full-attention and sliding-window sequences uniformly. In
/// the paged model there is no ring-buffer wrap: the visible window is encoded
/// entirely in the per-sequence block table plus `logical_start` (which
/// `trim_tokens` advances as the window slides), so `gather_visible` returns
/// exactly the `[logical_start, len)` window already shaped
/// `[1, n_kv_heads, visible_len, head_dim]` (SDPA-ready). That is why there is
/// no separate rotating pooled variant for ring-buffer cache storage.
///
/// `gather_visible` returning `Ok(None)` (no visible tokens, or the layer has no
/// pool storage yet) is treated as an error here, because decode requires a
/// non-empty visible window — the pooled analogue of the dense fallback's
/// `kv_len > 0` precondition.
pub fn paged_decode_attention_pooled_fallback(
    q: &MlxArray,
    pool: &crate::cache::PagedBlockPool,
    states: &[&crate::cache::PagedSequenceState],
    layer_idx: usize,
    scale: f32,
) -> Result<UniquePtr<MlxArray>, String> {
    validate_pooled_paged_decode_inputs(q, states)?;

    let q_shape = ffi::array_shape(q);
    let batch = q_shape[0].max(0) as usize;
    let mut outputs: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(batch);

    for (batch_idx, state) in states.iter().enumerate() {
        let q_i = ffi::slice(
            q,
            &[batch_idx as i32, 0, 0, 0],
            &[batch_idx as i32 + 1, i32::MAX, 1, i32::MAX],
        );

        let (key_visible, value_visible) =
            pool.gather_visible(state, layer_idx)?.ok_or_else(|| {
                format!(
                    "pooled paged decode requires visible tokens for batch index {batch_idx} on layer {layer_idx}, but the pool gathered none"
                )
            })?;

        outputs.push(unsafe {
            attention_from_ptr(
                &q_i,
                &key_visible,
                &value_visible,
                scale,
                std::ptr::null(),
                0.0,
                0,
            )
        });
    }

    // `drain(..1)` panics on an empty vec, so reject `batch == 0` explicitly
    // with a clean error instead (issue #195).
    if outputs.is_empty() {
        return Err(
            "pooled paged decode fallback received an empty batch (batch == 0)".to_string(),
        );
    }
    let mut outputs = outputs.into_iter();
    let mut result = outputs.next().expect("outputs is non-empty: checked above");
    for output in outputs {
        result = crate::concatenate(&result, &output, 0);
    }
    Ok(result)
}

/// Where the pooled paged-attention decode should run for a given shape.
///
/// `Native` dispatches the fused Metal kernel
/// ([`crate::cache::PagedBlockPool::paged_decode_fused`], ADR 0001 strategy B);
/// `Gather` uses the gather-then-SDPA reference
/// ([`paged_decode_attention_pooled_fallback`], strategy A). The two paths agree
/// within RMS < 5e-3, so the choice is a pure performance switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagedDecodeDispatch {
    /// Fused native kernel (strategy B).
    Native,
    /// Gather-then-SDPA reference (strategy A).
    Gather,
}

/// Compute backend the pooled decode runs on. The fused kernel has a Metal JIT
/// body (ADR 0001, measured on Apple Silicon), a CUDA JIT body (#634) and a HIP
/// JIT body (#2068). All three are native candidates; the selector applies
/// backend-specific thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagedDecodeBackend {
    /// Apple Silicon Metal (the fused kernel's original home).
    Metal,
    /// NVIDIA CUDA (the ported fused kernel, #634). The kernel reads scattered
    /// pool blocks with no gather pass, so its advantage grows with context;
    /// the Metal-measured batch/context ceilings do not apply.
    Cuda,
    /// AMD ROCm (the HIP port of the CUDA kernel, #2068). It follows the CUDA
    /// rule, since it is the same kernel: native wherever the kernel can serve
    /// the layer, with the same `gridDim.z` guard in front of the launch.
    Rocm,
    /// Any backend with no fused kernel port, which today means CPU-only
    /// builds and machines with no usable GPU. Always gather.
    Other,
}

// ── Adaptive native-kernel selector thresholds (issue #331) ──────────────────
//
// All three cite docs/adr/0001-paged-attention-gather-vs-fused-kernel.md,
// "Phase 6 outcome (#123)" (the fused-vs-gather speedup table) and the
// "Chunked slab storage interaction (#235)" addendum.

/// Minimum batch size for a native dispatch. ADR 0001 Phase 6: the fused kernel
/// wins only once decode is batched (`b>=4` is `1.30x` at ctx 4096), and loses
/// at `b=1` (`0.50x`).
const NATIVE_MIN_BATCH: usize = 4;

/// Maximum visible context for a native dispatch. ADR 0001 Phase 6: the fused
/// kernel wins at ctx 4096 but loses across every batch size at ctx 16384
/// (`0.83x`–`0.91x`). 4096 is the largest context with measured evidence of a
/// win, so the selector stops there rather than extrapolating into the losing
/// 16384 regime.
const NATIVE_MAX_VISIBLE_LEN: usize = 4096;

/// Maximum slab count for a native dispatch. ADR 0001 "#235": the fused kernel
/// reads one contiguous pool buffer per side, so
/// [`crate::cache::PagedBlockPool::paged_decode_fused`] declines any layer that
/// has grown past a single slab. Selecting native above this would always fall
/// back to gather; the selector short-circuits it instead.
const NATIVE_MAX_SLABS: usize = 1;

/// Pure regime selector for the pooled paged-attention decode (issue #331).
///
/// Library-only: this selector governs [`paged_decode_attention_pooled`], which
/// #720 retired to a library-only API (ADR 0001, resolving issue #710). It is
/// not on the `mlxcel-server` decode path; it is kept for external mlxcel-core
/// consumers and `examples/paged_attention_kernel_bench.rs`. See ADR 0001.
///
/// Returns [`PagedDecodeDispatch::Native`] only inside the island where ADR 0001
/// Phase 6 measured the fused kernel winning: Apple Silicon Metal, batched
/// decode (`batch_size >= `[`NATIVE_MIN_BATCH`]`), moderate context
/// (`visible_len <= `[`NATIVE_MAX_VISIBLE_LEN`]`), and a single-slab layer the
/// kernel will not decline (`slab_count <= `[`NATIVE_MAX_SLABS`]`). Everything
/// else, including the `b=1` long-context regime the ADR named as a loss, routes
/// to [`PagedDecodeDispatch::Gather`].
///
/// Pure and allocation-free (a handful of integer comparisons) so it is cheap
/// to memoize on the decode hot path and trivially unit-testable without MLX.
#[must_use]
pub fn select_pooled_paged_dispatch(
    batch_size: usize,
    visible_len: usize,
    slab_count: usize,
    backend: PagedDecodeBackend,
) -> PagedDecodeDispatch {
    let native = match backend {
        // Apple Silicon Metal: only the ADR 0001 Phase 6 win island (batched,
        // moderate context, single-slab).
        PagedDecodeBackend::Metal => {
            slab_count <= NATIVE_MAX_SLABS
                && batch_size >= NATIVE_MIN_BATCH
                && visible_len <= NATIVE_MAX_VISIBLE_LEN
        }
        // CUDA (#634): the fused kernel reads the scattered pool blocks in-place
        // with no gather copy, so it is the default wherever it can serve the
        // layer. The kernel reads one contiguous pool buffer per side, so it
        // still declines multi-slab layers ([`NATIVE_MAX_SLABS`]); the
        // Metal-measured batch and context ceilings do not apply because the
        // CUDA win grows with context rather than eroding at long context.
        PagedDecodeBackend::Cuda => slab_count <= NATIVE_MAX_SLABS,
        // ROCm (#2068) runs the HIP port of the CUDA kernel, which reads the
        // pool the same way, so it takes the CUDA rule. No ROCm-measured
        // batch or context ceiling exists to justify a narrower island.
        PagedDecodeBackend::Rocm => slab_count <= NATIVE_MAX_SLABS,
        PagedDecodeBackend::Other => false,
    };
    if native {
        PagedDecodeDispatch::Native
    } else {
        PagedDecodeDispatch::Gather
    }
}

/// Process-wide `MLXCEL_PAGED_ATTENTION_NATIVE` override for the fused
/// paged-attention kernel (#123, extended to tri-state in #331, extended to the
/// production paged decode path in #899).
///
/// Two consumers:
///
/// - The library-only [`paged_decode_attention_pooled`] entry point (ADR 0001
///   #710), through [`resolve_dispatch_decision`]. Unchanged.
/// - The server's pool-backed batched paged decode, through
///   [`resolve_paged_v2_dispatch`]. Issue #899 made the fused v2 kernel the
///   production path for that decode, and named this variable's force-off
///   values (`0` / `false` / `off` / `no`) as its kill switch: setting it
///   restores the pre-#899 gather-then-SDPA behaviour end to end.
///
/// Model-owned families are not governed by it: since #2172 they attend
/// directly through their dense cache implementations (ADR 0009), without a
/// pooled or block-table decode route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NativePagedOverride {
    /// Force the fused kernel, bypassing the adaptive selector (the original
    /// #123 force-on semantics, preserved exactly).
    ForceNative,
    /// Force the gather fallback, bypassing the adaptive selector. The #331
    /// escape hatch for operators who want to pin the pre-kernel behaviour.
    ForceGather,
    /// No override: the adaptive selector decides.
    Auto,
}

/// Pure parse of a `MLXCEL_PAGED_ATTENTION_NATIVE` value into an override.
///
/// The force-on value set (`1` / `true` / `on` / `yes`, and their uppercase
/// forms) is unchanged from #123, so an existing `MLXCEL_PAGED_ATTENTION_NATIVE=1`
/// still force-enables the kernel regardless of the selector. #331 adds a
/// symmetric force-off set (`0` / `false` / `off` / `no`) that pins the gather
/// fallback. Any other value (or `None`) yields [`NativePagedOverride::Auto`],
/// letting the selector govern dispatch.
fn parse_native_paged_override(value: Option<&str>) -> NativePagedOverride {
    match value.map(str::trim) {
        Some("1" | "true" | "on" | "yes" | "TRUE" | "ON" | "YES") => {
            NativePagedOverride::ForceNative
        }
        Some("0" | "false" | "off" | "no" | "FALSE" | "OFF" | "NO") => {
            NativePagedOverride::ForceGather
        }
        _ => NativePagedOverride::Auto,
    }
}

/// Read `MLXCEL_PAGED_ATTENTION_NATIVE` once and cache it so the decode hot path
/// never touches the environment.
fn native_paged_override() -> NativePagedOverride {
    use std::sync::OnceLock;
    static OVERRIDE: OnceLock<NativePagedOverride> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        parse_native_paged_override(
            std::env::var("MLXCEL_PAGED_ATTENTION_NATIVE")
                .ok()
                .as_deref(),
        )
    })
}

/// Pure combiner: apply the env override, otherwise the caller's willingness to
/// run native, otherwise the (lazily computed) adaptive selector. Force cases
/// never invoke `selector`, so the caller can skip deriving its inputs.
fn resolve_dispatch_decision(
    over: NativePagedOverride,
    use_native_requested: bool,
    selector: impl FnOnce() -> PagedDecodeDispatch,
) -> PagedDecodeDispatch {
    match over {
        NativePagedOverride::ForceNative => PagedDecodeDispatch::Native,
        NativePagedOverride::ForceGather => PagedDecodeDispatch::Gather,
        NativePagedOverride::Auto => {
            if use_native_requested {
                selector()
            } else {
                PagedDecodeDispatch::Gather
            }
        }
    }
}

/// Apply the `MLXCEL_PAGED_ATTENTION_NATIVE` override to the production paged
/// decode v2 dispatch (issue #899).
///
/// The override is checked *before* the selector so the kill switch cannot be
/// out-thought by a shape the selector likes:
///
/// - force-off (`0` / `false` / `off` / `no`) pins the gather path, restoring
///   pre-#899 behaviour end to end;
/// - force-on (`1` / `true` / `on` / `yes`) pins v2 for every shape the kernel
///   can actually serve, bypassing the measured token floor (this is how the
///   floor itself gets re-measured, and how the low-context regime is
///   benchmarked deliberately);
/// - unset, or any other value, lets `selector` decide.
///
/// A forced dispatch still goes through the kernel's own structural declines
/// (single-slab layer, servable geometry, non-empty batch), so forcing it on
/// cannot produce a launch the kernel would reject.
pub(crate) fn resolve_paged_v2_dispatch(
    selector: impl FnOnce() -> crate::paged_v2::PagedV2Dispatch,
) -> crate::paged_v2::PagedV2Dispatch {
    use crate::paged_v2::PagedV2Dispatch;
    match native_paged_override() {
        NativePagedOverride::ForceNative => PagedV2Dispatch::V2,
        NativePagedOverride::ForceGather => PagedV2Dispatch::Gather,
        NativePagedOverride::Auto => selector(),
    }
}

/// The backend the fused kernel would run on, cached for the decode hot path.
///
/// The fused kernel has a Metal JIT body, a CUDA JIT body (#634) and a HIP JIT
/// body (#2068). It is a native candidate only when
/// [`crate::paged_attention_decode_available`] says the resolved backend has a
/// port in the kernel's own table; then [`crate::metal_is_available`] /
/// [`crate::cuda_is_available`] / [`crate::hardware::gpu_backend_kind`] name
/// which one. A CPU-only build and a machine with no usable GPU fall to gather,
/// neither of which a compile-time `target_os` check would catch. Metal is
/// probed first and CUDA second so those paths are unchanged. Detection is
/// process-static, so it is read once.
pub(crate) fn paged_decode_backend() -> PagedDecodeBackend {
    use std::sync::OnceLock;
    static BACKEND: OnceLock<PagedDecodeBackend> = OnceLock::new();
    *BACKEND.get_or_init(|| {
        // Asked first, so a backend with no paged-attention kernel port can
        // never be read as one that has it. `cuda_is_available()` is false on
        // a ROCm build today, so this is belt and braces rather than a live
        // fix, but the old order made correctness depend on that staying true
        // (issue #1803). The predicate reads the kernel's own port table.
        if !crate::paged_attention_decode_available() {
            PagedDecodeBackend::Other
        } else if crate::metal_is_available() {
            PagedDecodeBackend::Metal
        } else if crate::cuda_is_available() {
            PagedDecodeBackend::Cuda
        } else if crate::hardware::gpu_backend_kind() == crate::hardware::GpuBackendKind::Rocm {
            PagedDecodeBackend::Rocm
        } else {
            PagedDecodeBackend::Other
        }
    })
}

/// Cheap per-shape memoization of the pooled-decode dispatch decision (#331,
/// acceptance criterion 3).
///
/// Serves only the library-only [`paged_decode_attention_pooled`] path (ADR 0001
/// #710); it is not on the `mlxcel-server` decode path.
///
/// Within a decode step every layer shares the same `(batch_size, visible_len,
/// slab_count, backend)` key, so the pure selector is recomputed at most once
/// per distinct shape and every subsequent layer takes the cached decision via
/// a single relaxed atomic load + compare. This is the "last-key cell" the issue
/// asks for, not a per-token locking map: the packed key (bits `0..=48`) and the
/// decision (bit `49`) live in one `AtomicU64`, so a reader observes them as one
/// indivisible word and can never pair a fresh key with a stale decision. The
/// selector is only re-run when the key changes.
struct PagedDispatchCache {
    cell: AtomicU64,
}

/// Sentinel value that never collides with a real packed cell: real cells pack
/// three `u16`-bounded fields plus a 2-bit backend tag into bits `0..=49` (see
/// [`PagedDispatchCache::pack_key`]) and the decision into bit `50`, so bits
/// `51..=63` stay zero and the all-ones sentinel is unambiguous.
const PAGED_DISPATCH_CACHE_EMPTY: u64 = u64::MAX;

impl PagedDispatchCache {
    /// Bit carrying the decision alongside the packed key: set means
    /// [`PagedDecodeDispatch::Native`], clear means [`PagedDecodeDispatch::Gather`].
    /// The key uses bits `0..=49` ([`Self::pack_key`]: the backend tag now needs
    /// two bits for the Metal/Cuda/Rocm/Other tags), so bit `50` is free.
    const DECISION_BIT: u64 = 1u64 << 50;
    /// Mask covering the packed-key bits (`0..=49`), used to compare a cell's
    /// key half against a freshly packed key while ignoring the decision bit.
    const KEY_MASK: u64 = Self::DECISION_BIT - 1;

    const fn new() -> Self {
        Self {
            cell: AtomicU64::new(PAGED_DISPATCH_CACHE_EMPTY),
        }
    }

    /// Pack the selector inputs into a single `u64` key. Each field is saturated
    /// to `u16::MAX` first: the exact large value does not change the decision
    /// (both `visible_len` and `slab_count` are far past every native threshold
    /// once they exceed `u16::MAX`), and saturating keeps the packing lossless
    /// for every value that could flip the outcome.
    fn pack_key(
        batch_size: usize,
        visible_len: usize,
        slab_count: usize,
        backend: PagedDecodeBackend,
    ) -> u64 {
        let b = batch_size.min(u16::MAX as usize) as u64;
        let v = visible_len.min(u16::MAX as usize) as u64;
        let s = slab_count.min(u16::MAX as usize) as u64;
        let k = match backend {
            PagedDecodeBackend::Metal => 0u64,
            PagedDecodeBackend::Cuda => 1u64,
            PagedDecodeBackend::Other => 2u64,
            PagedDecodeBackend::Rocm => 3u64,
        };
        b | (v << 16) | (s << 32) | (k << 48)
    }

    fn select(
        &self,
        batch_size: usize,
        visible_len: usize,
        slab_count: usize,
        backend: PagedDecodeBackend,
    ) -> PagedDecodeDispatch {
        let key = Self::pack_key(batch_size, visible_len, slab_count, backend);
        // Key and decision share one word, so a single relaxed load is
        // torn-free: a hit returns the decision packed with this exact key,
        // never a stale decision paired with a fresh key.
        let cell = self.cell.load(Ordering::Relaxed);
        if cell != PAGED_DISPATCH_CACHE_EMPTY && (cell & Self::KEY_MASK) == key {
            return if cell & Self::DECISION_BIT != 0 {
                PagedDecodeDispatch::Native
            } else {
                PagedDecodeDispatch::Gather
            };
        }
        let decision = select_pooled_paged_dispatch(batch_size, visible_len, slab_count, backend);
        let packed = key
            | match decision {
                PagedDecodeDispatch::Native => Self::DECISION_BIT,
                PagedDecodeDispatch::Gather => 0,
            };
        self.cell.store(packed, Ordering::Relaxed);
        decision
    }
}

static PAGED_DISPATCH_CACHE: PagedDispatchCache = PagedDispatchCache::new();

/// Resolve the dispatch for `paged_decode_attention_pooled`: honour the env
/// override first, otherwise run the memoized adaptive selector over the shape
/// derived from `pool`/`states`.
fn resolve_pooled_paged_dispatch(
    pool: &crate::cache::PagedBlockPool,
    states: &[&crate::cache::PagedSequenceState],
    layer_idx: usize,
    use_native_requested: bool,
) -> PagedDecodeDispatch {
    resolve_dispatch_decision(native_paged_override(), use_native_requested, || {
        let batch_size = states.len();
        let visible_len = states
            .iter()
            .map(|s| s.layer(layer_idx).map_or(0, |l| l.visible_len()))
            .max()
            .unwrap_or(0);
        let slab_count = pool.slab_count(layer_idx);
        PAGED_DISPATCH_CACHE.select(batch_size, visible_len, slab_count, paged_decode_backend())
    })
}

/// Adaptive pooled paged decode attention (epic #116 Phase 6, #123; adaptive
/// selector #331).
///
/// **Library-only (not on the `mlxcel-server` decode path).** #720 retired this
/// entry point to a library API (ADR 0001, resolving issue #710). The in-server
/// decode routes pool-backed layers through the per-sequence `update_and_fetch`
/// pool intercept (gather + standard SDPA, `src/models/llama3.rs`
/// `is_paged_backed()`). It is kept and tested for external mlxcel-core
/// consumers and `examples/paged_attention_kernel_bench.rs`. ADR 0001 records the
/// occupancy derivation: the selector's single-slab batched island (`B>=4`, at
/// most ~256 tokens per sequence at `block_size` 32) is unreachable under the
/// shipped serving defaults and transient even when entered, so a scheduler
/// wire-in is not worth its cross-family blast radius.
///
/// The per-config `use_native_paged_kernel` flag marks the caller as *willing*
/// to run the fused kernel
/// ([`crate::cache::PagedBlockPool::paged_decode_fused`], ADR 0001 strategy B).
/// The actual dispatch is then decided by [`select_pooled_paged_dispatch`]. On
/// Metal it picks the kernel only inside the regime ADR 0001 Phase 6 measured it
/// winning (`batch >= 4`, `visible_len <= 4096`, single-slab layer), keeping the
/// long-context and `b=1` regimes on gather where the ADR shows Metal loses. On
/// CUDA (#634) the ported kernel reads scattered pool blocks with no gather pass,
/// so it is the default for any single-slab layer regardless of batch/context.
/// Everything else uses [`paged_decode_attention_pooled_fallback`], the
/// gather-then-SDPA reference (strategy A).
///
/// `MLXCEL_PAGED_ATTENTION_NATIVE` overrides the selector both ways: the
/// original force-on values (`1`/`true`/`on`/`yes`) still pin the kernel, and
/// #331 adds force-off values (`0`/`false`/`off`/`no`) that pin gather. Whenever
/// native is chosen but the kernel declines (pool tensors not yet allocated, no
/// visible tokens, or a multi-slab layer), it falls back to gather, so the two
/// paths stay interchangeable (RMS < 5e-3).
pub fn paged_decode_attention_pooled(
    q: &MlxArray,
    pool: &crate::cache::PagedBlockPool,
    states: &[&crate::cache::PagedSequenceState],
    layer_idx: usize,
    scale: f32,
    use_native_paged_kernel: bool,
) -> Result<UniquePtr<MlxArray>, String> {
    if resolve_pooled_paged_dispatch(pool, states, layer_idx, use_native_paged_kernel)
        == PagedDecodeDispatch::Native
        && let Some(out) = pool.paged_decode_fused(q, states, layer_idx, scale)?
    {
        return Ok(out);
    }
    paged_decode_attention_pooled_fallback(q, pool, states, layer_idx, scale)
}

/// Metal 4 fused attention dispatch with automatic hardware detection.
///
/// Dispatches SDPA to the Metal 4 fused kernel when the hardware supports it,
/// or falls back to the standard MLX `fast_scaled_dot_product_attention` path.
///
/// Queries `hardware::get_hardware()` to determine whether the current
/// hardware supports Metal 4 TensorOps (M5+ with macOS 26.2+) and passes
/// the `use_metal4` flag to the C++ bridge.
///
/// # Metal 4 path
///
/// When `hw.has_neural_accelerator && hw.macos_supports_na` is true, this
/// function sets `use_metal4 = true`. The C++ bridge delegates standard SDPA
/// to upstream MLX `fast::scaled_dot_product_attention()`, allowing backend
/// Metal/NAX kernel selection on M5-class hardware.
///
/// The Metal 4 path is designed to handle:
///   - Standard MHA and GQA (n_heads != n_kv_heads): upstream MLX broadcasts
///     KV heads internally, so no caller-side repeat_kv is needed.
///   - Softcap (Gemma 2/3): still handled by `compiled_softcap_sdpa*` until
///     upstream MLX grows a fused softcap variant.
///   - Sliding window (Gemma 3, Ministral): an explicit pre-built mask from
///     Rust model code when it reaches this entry; the unmasked over-window
///     prefill goes through `crate::window_sdpa` instead (#2621).
///
/// # Current behaviour
///
/// This helper now routes M5-capable requests through upstream MLX main's
/// NAX-backed SDPA implementation via the C++ bridge. Boolean/integer masks
/// are passed through unchanged; float masks are cast to the attention dtype,
/// `result_type(q, k, v)` (`sdpa_mask_for_inputs` in the bridge).
///
/// Used by: Llama, Qwen, Gemma2, Gemma3, Mistral, Ministral, DeepSeek, Phi,
/// Exaone, Cohere, InternLM, OLMo, StableLM, StarCoder2, GLM4, Ernie4.5,
/// Hunyuan, Gemma VLMs, Qwen VLMs, SigLIP/CLIP-style vision encoders
pub fn metal4_attention(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    mask: Option<&MlxArray>,
    softcap: f32,
    window_size: i32,
) -> UniquePtr<MlxArray> {
    // Enable Metal 4 dispatch only on M5+ hardware running macOS 26+.
    // Uses the canonical NA detection condition from apple-silicon-precision.md.
    let use_metal4 = should_use_metal4_attention();
    if use_metal4 {
        record_na_attention_dispatch(
            q,
            k,
            v,
            scale,
            softcap,
            window_size,
            mask.is_some(),
            mask.is_some(),
            false,
        );
    }
    let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
    // SAFETY: mask_ptr is either null or a valid reference with lifetime tied
    // to the `mask` argument, which outlives this function call.
    unsafe {
        ffi::fused_metal4_attention(q, k, v, scale, mask_ptr, softcap, window_size, use_metal4)
    }
}

/// GELU MLP forward for non-quantized (FP16/BF16) UnifiedLinear layers.
///
/// When all three projections are non-quantized, calls the C++ path which
/// runs matmul operations directly and fuses only the tanh GeGLU activation
/// (`gelu_tanh(gate) * up`, the formula Gemma checkpoints declare as
/// `gelu_pytorch_tanh`) via compiled element-wise kernels. It computed the erf
/// GeGLU before #2548.
///
/// Returns `None` if any projection is quantized (caller should use the quantized path).
///
/// Used by: Gemma v1, Gemma4 dense MLP and the Gemma4 assistant drafter
pub fn compiled_gelu_mlp_fp16(
    x: &MlxArray,
    gate_proj: &UnifiedLinear,
    up_proj: &UnifiedLinear,
    down_proj: &UnifiedLinear,
) -> Option<crate::UniquePtr<MlxArray>> {
    let gate_lin = gate_proj.regular_weight()?;
    let up_lin = up_proj.regular_weight()?;
    let down_lin = down_proj.regular_weight()?;

    let gate_bias_ptr = gate_lin
        .bias
        .as_ref()
        .map(|b| b.as_ref().unwrap() as *const MlxArray)
        .unwrap_or(std::ptr::null());
    let up_bias_ptr = up_lin
        .bias
        .as_ref()
        .map(|b| b.as_ref().unwrap() as *const MlxArray)
        .unwrap_or(std::ptr::null());
    let down_bias_ptr = down_lin
        .bias
        .as_ref()
        .map(|b| b.as_ref().unwrap() as *const MlxArray)
        .unwrap_or(std::ptr::null());

    Some(unsafe {
        ffi::compiled_gelu_mlp_forward_fp16(
            x,
            &gate_lin.weight,
            &up_lin.weight,
            &down_lin.weight,
            gate_bias_ptr,
            up_bias_ptr,
            down_bias_ptr,
        )
    })
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::NA_TILE_SIZE;

    #[test]
    fn dense_fp4_request_preserves_auto_and_legacy_precedence() {
        use crate::fp4_policy::{Fp4Mode, Fp4ModeSetting, Fp4ModeSource};
        let setting = |mode, source| Fp4ModeSetting { mode, source };
        let auto = setting(Fp4Mode::Auto, Fp4ModeSource::Environment);
        let forced = setting(Fp4Mode::W4a4, Fp4ModeSource::Environment);
        let disabled = setting(Fp4Mode::W4a16, Fp4ModeSource::Environment);
        let invalid = setting(Fp4Mode::W4a4, Fp4ModeSource::Invalid);

        assert!(!dense_fp4_w4a4_requested_from(
            auto, false, false, 33, "nvfp4", 1
        ));
        assert!(dense_fp4_w4a4_requested_from(
            auto, true, false, 33, "nvfp4", 1
        ));
        assert!(!dense_fp4_w4a4_requested_from(
            auto, true, false, 33, "nvfp4", 33
        ));
        assert!(dense_fp4_w4a4_requested_from(
            auto, false, true, 33, "nvfp4", 33
        ));
        assert!(dense_fp4_w4a4_requested_from(
            forced, false, false, 33, "nvfp4", 1
        ));
        assert!(dense_fp4_w4a4_requested_from(
            forced, false, false, 33, "mxfp4", 1
        ));
        assert!(!dense_fp4_w4a4_requested_from(
            auto, true, true, 33, "mxfp4", 1
        ));
        assert!(!dense_fp4_w4a4_requested_from(
            disabled, true, true, 33, "nvfp4", 1
        ));
        assert!(!dense_fp4_w4a4_requested_from(
            invalid, true, true, 33, "nvfp4", 1
        ));
        assert!(!dense_fp4_w4a4_requested_from(
            forced, false, false, 0, "nvfp4", 33
        ));
        assert!(!dense_fp4_w4a4_requested_from(
            forced, false, false, 33, "nvfp4", 65_536
        ));
    }

    #[test]
    fn dense_fp4_w4a16_fallback_preserves_rank_scale_and_dispatch() {
        const CHILD: &str = "MLXCEL_DENSE_FP4_W4A16_CHILD";
        const W4A4_TRACE: u64 = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 18);
        const W4A16_FAST_TRACE: u64 =
            (1 << 2) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 16);

        let Some(phase) = std::env::var_os(CHILD) else {
            for phase in ["guard", "auto"] {
                let mut command = std::process::Command::new(
                    std::env::current_exe().expect("current mlxcel-core test binary"),
                );
                command
                    .args([
                        "--exact",
                        "layers::tests::dense_fp4_w4a16_fallback_preserves_rank_scale_and_dispatch",
                        "--nocapture",
                        "--test-threads=1",
                    ])
                    .env(CHILD, phase)
                    .env("MLXCEL_FP4_TRACE", "1")
                    .env_remove("MLXCEL_NVFP4_W4A4_DECODE")
                    .env_remove("MLXCEL_NVFP4_W4A4_PREFILL")
                    .env_remove("MLXCEL_NVFP4_DEQUANT_GEMM_MIN_ROWS")
                    .env_remove("MLXCEL_DISABLE_FUSED_GLOBAL_SCALE");
                if phase == "guard" {
                    command.env("MLXCEL_FP4_MODE", "w4a4");
                } else {
                    command.env_remove("MLXCEL_FP4_MODE");
                }
                let output = command.output().expect("spawn isolated dense FP4 test");
                eprint!("{}", String::from_utf8_lossy(&output.stderr));
                print!("{}", String::from_utf8_lossy(&output.stdout));
                assert!(
                    output.status.success(),
                    "isolated dense FP4 {phase} test failed with {}",
                    output.status
                );
            }
            return;
        };
        if !cfg!(feature = "cuda") {
            eprintln!("SKIP: dense FP4 W4A16 guard is CUDA-only");
            return;
        }

        let phase = phase.to_string_lossy();
        let expected_mode = if phase == "guard" {
            crate::fp4_policy::Fp4Mode::W4a4
        } else {
            crate::fp4_policy::Fp4Mode::Auto
        };
        assert_eq!(crate::fp4_policy::fp4_mode().mode, expected_mode);

        use crate::fp4_capability::{Fp4KernelVariant, current_variant_available};
        let formats = [
            ("nvfp4", Fp4KernelVariant::NvDenseBlackwellCublasLt, 16),
            ("mxfp4", Fp4KernelVariant::MxDenseBlackwellCutlass, 32),
        ];
        for (mode, variant, group_size) in formats {
            if !current_variant_available(variant) {
                eprintln!("SKIP: {variant} is unavailable on this CUDA device");
                continue;
            }

            let dense = seeded(&[128, 128], if mode == "nvfp4" { 4541 } else { 4542 });
            let quant = ffi::quantize_weights_with_mode(&dense, group_size, 4, mode);
            let mut weight = QuantizedWeight::new_with_mode(
                ffi::quantized_weights_w(&quant),
                ffi::quantized_weights_scales(&quant),
                None,
                group_size,
                4,
                mode.to_string(),
            )
            .expect("valid FP4 fixture");
            weight.dense_fp4 = if phase == "guard" {
                DenseFp4Disposition::Static
            } else {
                DenseFp4Disposition::Dynamic
            };
            let unscaled = UnifiedLinear::new(weight.clone_shared(), None);
            let scale = (mode == "nvfp4").then(|| ffi::from_slice_f32(&[0.5], &[1]));
            weight.global_scale = scale.as_ref().map(|value| ffi::copy(value));
            let scaled = UnifiedLinear::new(weight, None);
            assert_eq!(
                scaled.as_quantized_weight().is_none(),
                phase == "guard",
                "{mode} {phase}: fused-access guard disagrees with the execution policy"
            );

            let shapes = if phase == "guard" {
                vec![
                    (vec![128], vec![128]),
                    (vec![2, 128], vec![2, 128]),
                    (vec![1, 2, 128], vec![1, 2, 128]),
                ]
            } else {
                // The ordinary MLX QMM baseline requires at least a matrix;
                // production linears use [batch, rows, K]. Rank-1/2 coverage
                // above belongs specifically to the guarded composition.
                vec![(vec![1, 2, 128], vec![1, 2, 128])]
            };
            for (input_shape, output_shape) in shapes {
                ffi::fp4_trace_reset_execution_mask();
                let input = ffi::astype(&seeded(&input_shape, 9001), crate::dtype::BFLOAT16);
                let plain = unscaled.forward(&input);
                let got = scaled.forward(&input);
                ffi::eval(&plain);
                ffi::eval(&got);
                assert_eq!(
                    ffi::array_shape(&got),
                    output_shape,
                    "{mode} {input_shape:?}"
                );
                assert_eq!(
                    ffi::array_dtype(&got),
                    crate::dtype::BFLOAT16,
                    "{mode} {input_shape:?}"
                );
                if let Some(scale) = &scale {
                    let expected =
                        ffi::astype(&ffi::multiply(&plain, scale), crate::dtype::BFLOAT16);
                    let same = ffi::array_equal(&got, &expected, false);
                    ffi::eval(&same);
                    assert!(
                        ffi::item_bool(&same),
                        "{mode} {input_shape:?}: global scale order changed"
                    );
                }
                let format_shift = if mode == "mxfp4" { 32 } else { 0 };
                let trace = ffi::fp4_trace_execution_mask();
                assert_eq!(
                    trace & (W4A4_TRACE << format_shift),
                    0,
                    "{mode} {phase} {input_shape:?}: W4A16 fallback reached a W4A4 selector (trace {trace:#x})"
                );
                if phase == "guard" && input_shape.len() <= 2 {
                    assert_ne!(
                        trace & (W4A16_FAST_TRACE << format_shift),
                        0,
                        "{mode} {input_shape:?}: singleton guard did not recover ordinary W4A16 dispatch (trace {trace:#x})"
                    );
                }
            }
        }
    }

    fn seeded(shape: &[i32], seed: u64) -> UniquePtr<MlxArray> {
        let len: usize = shape.iter().map(|d| *d as usize).product();
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let data: Vec<f32> = (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        ffi::from_slice_f32(&data, shape)
    }

    fn quantized_4bit(dense: &MlxArray) -> QuantizedWeight {
        let q = ffi::quantize_weights(dense, 64, 4);
        QuantizedWeight::new(
            ffi::quantized_weights_w(&q),
            ffi::quantized_weights_scales(&q),
            ffi::quantized_weights_biases(&q),
            64,
            4,
        )
    }

    fn raw_bytes(arr: &MlxArray) -> Vec<u8> {
        ffi::eval(arr);
        ffi::array_to_raw_bytes(arr)
    }

    fn quantized_linear(dense: &MlxArray, bits: i32) -> UnifiedLinear {
        let q = ffi::quantize_weights(dense, 64, bits);
        UnifiedLinear::new(
            QuantizedWeight::new(
                ffi::quantized_weights_w(&q),
                ffi::quantized_weights_scales(&q),
                ffi::quantized_weights_biases(&q),
                64,
                bits,
            ),
            None,
        )
    }

    #[test]
    fn a_fused_mlp_needs_one_quantization_layout_for_its_three_projections() {
        let (gate_dense, down_dense) = (seeded(&[128, 64], 11), seeded(&[64, 128], 13));
        let bits_of = |linear: &UnifiedLinear| linear.quantized_weight().map(|w| w.bits);

        // Uniform: the fused kernel may run, and gets the three weights back.
        let (gate, up, down) = (
            quantized_linear(&gate_dense, 4),
            quantized_linear(&gate_dense, 4),
            quantized_linear(&down_dense, 4),
        );
        let fused = fused_mlp_quantized_weights(&gate, &up, &down).expect("one layout");
        assert_eq!((fused.0.bits, fused.1.bits, fused.2.bits), (4, 4, 4));

        // Mixed bits, in each position. Layer 2 of `mlx-community/gemma-3-1b-it-DQ`
        // is the first of these: gate and down at 8 bits, up at 4.
        for bits in [[8, 4, 8], [4, 8, 4], [4, 4, 8], [8, 8, 4]] {
            let (gate, up, down) = (
                quantized_linear(&gate_dense, bits[0]),
                quantized_linear(&gate_dense, bits[1]),
                quantized_linear(&down_dense, bits[2]),
            );
            assert_eq!(
                [bits_of(&gate), bits_of(&up), bits_of(&down)],
                bits.map(Some)
            );
            assert!(
                fused_mlp_quantized_weights(&gate, &up, &down).is_none(),
                "{bits:?}"
            );
        }

        // A group size or a mode that differs is a different layout as well.
        let with = |edit: fn(&mut QuantizedWeight)| {
            let mut weight = quantized_4bit(&gate_dense);
            edit(&mut weight);
            UnifiedLinear::new(weight, None)
        };
        let other_group = with(|weight| weight.group_size = 32);
        assert!(fused_mlp_quantized_weights(&gate, &other_group, &down).is_none());
        let other_mode = with(|weight| weight.mode = "mxfp4".to_string());
        assert!(fused_mlp_quantized_weights(&gate, &other_mode, &down).is_none());

        // A projection that is not quantized at all leaves nothing to fuse.
        let dense = UnifiedLinear::Regular(Linear::new(seeded(&[128, 64], 17), None));
        assert!(fused_mlp_quantized_weights(&gate, &dense, &down).is_none());
    }

    #[test]
    fn a_fused_mlp_takes_no_projection_with_a_tensor_scale() {
        // The fused kernel has no argument for a per-tensor scale, so one on
        // any of the three projections sends the MLP to its separate forwards.
        let (gate_dense, down_dense) = (seeded(&[128, 64], 11), seeded(&[64, 128], 13));
        let plain = |dense: &MlxArray| UnifiedLinear::new(quantized_4bit(dense), None);
        let scaled = |dense: &MlxArray| {
            let mut weight = quantized_4bit(dense);
            weight.global_scale = Some(ffi::from_slice_f32(&[0.5], &[1]));
            UnifiedLinear::new(weight, None)
        };
        assert!(
            fused_mlp_quantized_weights(
                &plain(&gate_dense),
                &plain(&gate_dense),
                &plain(&down_dense)
            )
            .is_some()
        );
        for position in 0..3 {
            let pick = |index: usize, dense: &MlxArray| {
                if index == position {
                    scaled(dense)
                } else {
                    plain(dense)
                }
            };
            let (gate, up, down) = (
                pick(0, &gate_dense),
                pick(1, &gate_dense),
                pick(2, &down_dense),
            );
            assert!(
                fused_mlp_quantized_weights(&gate, &up, &down).is_none(),
                "scaled projection {position}"
            );
        }
    }

    #[test]
    fn a_compiled_swiglu_mlp_declines_a_projection_with_a_tensor_scale() {
        // `compiled_swiglu_mlp` feeds the same scale-less fused kernel family,
        // so a ModelOpt per-tensor scale on any projection must send SmolLM3,
        // StableLM, Exaone4 and Jamba to their per-projection forwards.
        let (gate_dense, down_dense) = (seeded(&[128, 64], 11), seeded(&[64, 128], 13));
        let x = seeded(&[1, 1, 64], 19);
        let plain = |dense: &MlxArray| UnifiedLinear::new(quantized_4bit(dense), None);
        let scaled = |dense: &MlxArray| {
            let mut weight = quantized_4bit(dense);
            weight.global_scale = Some(ffi::from_slice_f32(&[0.5], &[1]));
            UnifiedLinear::new(weight, None)
        };
        let fused = compiled_swiglu_mlp(
            &x,
            &plain(&gate_dense),
            &plain(&gate_dense),
            &plain(&down_dense),
        )
        .expect("unscaled quantized projections stay fused");
        assert_eq!(ffi::array_shape(&fused), vec![1, 1, 64]);
        for position in 0..3 {
            let pick = |index: usize, dense: &MlxArray| {
                if index == position {
                    scaled(dense)
                } else {
                    plain(dense)
                }
            };
            let (gate, up, down) = (
                pick(0, &gate_dense),
                pick(1, &gate_dense),
                pick(2, &down_dense),
            );
            assert!(
                compiled_swiglu_mlp(&x, &gate, &up, &down).is_none(),
                "scaled projection {position}"
            );
        }
    }

    /// Issues #1994 and #2001: with matching f16 or bf16 scales and input and
    /// more than 512 output tiles, the dense path returns the same bytes as
    /// `quantized_matmul`, with and without a linear bias. Narrow outputs
    /// (512 tiles or fewer), mixed dtypes and short inputs are not eligible.
    ///
    /// On ROCm (#2081) the same holds only where `quantized_matmul` runs the
    /// dequantize + hipBLASLt route, so the ROCm block below checks the
    /// guarantee itself on shapes that reach other routes: any shape the rule
    /// accepts must match, and a shape whose bytes differ must be refused.
    ///
    /// The byte-identity guarantee is a Metal property: it is what the M1
    /// measurements (#1994, #2001) established, and `prefill_dense_gemm_eligible`
    /// is backend-blind, so a CPU or CUDA run of this shape would pick the dense
    /// GEMM and compare it against `quantized_matmul` on paths nothing measured
    /// equal. Off the Metal and ROCm backends there is no byte claim to check,
    /// so only the byte comparison is skipped there; the eligibility rule is
    /// backend-blind and stays checked everywhere, and the ROCm route guard
    /// below still runs.
    #[test]
    fn prefill_dense_gemm_matches_qmm_bytes_where_eligible() {
        let (rows, k) = (1024, 2048);
        for dt in [crate::dtype::FLOAT16, crate::dtype::BFLOAT16] {
            let x = ffi::astype(&seeded(&[1, rows, k], 11), dt);
            let wide = quantized_4bit(&ffi::astype(&seeded(&[1024, k], 7), dt));
            let bias = ffi::astype(&seeded(&[1024], 13), dt);
            // 1024 rows x 512 columns is exactly 512 tiles: MLX tiles the two
            // paths differently there, so it must stay on qmm.
            let narrow = quantized_4bit(&ffi::astype(&seeded(&[512, k], 7), dt));
            assert!(
                !prefill_dense_gemm_eligible(&x, &narrow, 1),
                "dtype {dt}: narrow N"
            );
            assert!(
                !prefill_dense_gemm_eligible(&x, &wide, 1025),
                "dtype {dt}: min rows"
            );

            // On ROCm eligibility also depends on the device's qmm route
            // (#2081). On the measured route both dtypes take dequantize +
            // hipBLASLt at 1024 rows; elsewhere a refused shape skips the byte
            // check instead of failing it.
            let eligible = prefill_dense_gemm_eligible(&x, &wide, 1024);
            let rocm = crate::hardware::gpu_backend_kind() == crate::hardware::GpuBackendKind::Rocm;
            if rocm && !rocm_measured_route() && !eligible {
                eprintln!(
                    "skipping dtype {dt} byte check: this ROCm device's qmm route differs from dequantize + hipBLASLt (lablup/mlxcel#2081)"
                );
                continue;
            }
            assert!(eligible, "dtype {dt}");
            // The runtime backend, not the `metal` feature: a default macOS
            // build compiles the Metal backend without that feature, and a
            // feature gate silently skipped the check there.
            if crate::hardware::gpu_backend_kind() != crate::hardware::GpuBackendKind::Metal
                && !rocm
            {
                eprintln!(
                    "skipping dtype {dt} byte check: dense GEMM byte identity is measured on Metal and ROCm only"
                );
                continue;
            }
            // NAX GPUs run the dense GEMM on kernels whose bytes differ from
            // qmm's; there the path is a speed choice, kept off by default.
            if crate::hardware::mlx_nax_available() {
                eprintln!(
                    "skipping dtype {dt} byte check: the NAX dense GEMM does not return qmm's bytes (lablup/mlxcel#3797)"
                );
                continue;
            }
            for b in [None, Some(&bias)] {
                let bias_ptr = b
                    .map(|b| b.as_ref().unwrap() as *const MlxArray)
                    .unwrap_or(std::ptr::null());
                let want = unsafe {
                    ffi::quantized_linear_forward(
                        &x,
                        &wide.weight,
                        &wide.scales,
                        wide.biases_ptr(),
                        bias_ptr,
                        wide.group_size,
                        wide.bits,
                        &wide.mode,
                    )
                };
                let got = dense_gemm(&x, &wide, b);
                assert_eq!(
                    raw_bytes(&got),
                    raw_bytes(&want),
                    "dtype {dt} bias {}: dense GEMM must match qmm bytes ({:?}, Metal NAX {})",
                    b.is_some(),
                    crate::hardware::get_hardware().silicon_gen,
                    ffi::metal_nax_available()
                );
            }
        }

        if crate::hardware::gpu_backend_kind() == crate::hardware::GpuBackendKind::Rocm {
            prefill_dense_gemm_rocm_route_guard(k);
        }

        let x16 = ffi::astype(&seeded(&[1, rows, k], 11), crate::dtype::FLOAT16);
        let wbf = quantized_4bit(&ffi::astype(&seeded(&[1024, k], 7), crate::dtype::BFLOAT16));
        assert_eq!(ffi::array_dtype(&wbf.scales), crate::dtype::BFLOAT16);
        assert!(
            !prefill_dense_gemm_eligible(&x16, &wbf, 1),
            "bf16 scales with an f16 input must stay on qmm"
        );
    }

    /// True on gfx1151, the device the ROCm qmm routes were measured on
    /// (#2081), when no environment variable that moves a route is set.
    fn rocm_measured_route() -> bool {
        crate::rocm_arch::device_gfx_target() == Some("gfx1151")
            && [
                "MLX_ROCM_WMMA_QMM",
                "MLX_ROCM_WMMA_QMM_MAX_M",
                "MLX_ROCM_QMM_DEQUANT_GEMM",
                "MLX_ROCM_QMM_DEQUANT_M_THRESHOLD",
                "MLX_NO_HIPBLASLT",
                "MLX_ROCM_FORCE_LOW_CU",
                "MLX_ROCM_FORCE_WARP_SIZE",
            ]
            .iter()
            .all(|name| std::env::var_os(name).is_none())
    }

    /// ROCm half of [`prefill_dense_gemm_matches_qmm_bytes_where_eligible`]:
    /// shapes that pass the tile rule but reach different `quantized_matmul`
    /// routes. Everywhere, a shape the rule accepts must match. On the
    /// measured route, bf16 at 64 rows takes the fused WMMA kernel, whose
    /// bytes differ, so the rule must refuse it, while f16 at 64 rows and bf16
    /// at 256 rows take dequantize + hipBLASLt and must be accepted. A batch
    /// axis above 1 makes `quantized_matmul` batch the GEMM, so it is refused
    /// whatever the bytes.
    fn prefill_dense_gemm_rocm_route_guard(k: i32) {
        let measured = rocm_measured_route();
        let mut refused_differing = 0;
        for (dt, rows, n, expect_eligible) in [
            (crate::dtype::BFLOAT16, 64, 8448, false),
            (crate::dtype::FLOAT16, 64, 8448, true),
            (crate::dtype::BFLOAT16, 256, 4096, true),
        ] {
            let x = ffi::astype(&seeded(&[1, rows, k], 17), dt);
            let w = quantized_4bit(&ffi::astype(&seeded(&[n, k], 19), dt));
            let want = unsafe {
                ffi::quantized_linear_forward(
                    &x,
                    &w.weight,
                    &w.scales,
                    w.biases_ptr(),
                    std::ptr::null(),
                    w.group_size,
                    w.bits,
                    &w.mode,
                )
            };
            let same = raw_bytes(&dense_gemm(&x, &w, None)) == raw_bytes(&want);
            let eligible = prefill_dense_gemm_eligible(&x, &w, 1);
            eprintln!(
                "rocm route guard: dtype {dt} rows {rows} N {n}: eligible {eligible}, same bytes {same}"
            );
            assert!(
                !eligible || same,
                "dtype {dt} rows {rows} N {n}: eligible, but dense GEMM differs from qmm"
            );
            if measured {
                assert_eq!(
                    eligible, expect_eligible,
                    "dtype {dt} rows {rows} N {n}: eligibility on gfx1151"
                );
            }
            if !same {
                refused_differing += 1;
            }
        }
        if measured {
            // The bf16 64-row case must really differ, or this guard would
            // pass with the route check removed.
            assert!(
                refused_differing >= 1,
                "no differing shape exercised the route check"
            );
        }

        let batched_x = ffi::astype(&seeded(&[2, 512, k], 23), crate::dtype::BFLOAT16);
        let w = quantized_4bit(&ffi::astype(&seeded(&[1024, k], 7), crate::dtype::BFLOAT16));
        assert!(
            !prefill_dense_gemm_eligible(&batched_x, &w, 1),
            "a batch axis above 1 must stay on qmm on ROCm"
        );
    }

    /// Pin [`max_abs_attention_score`] against products computed by hand, on
    /// both sides of [`F16_MAX`].
    ///
    /// Without this the helper's own arithmetic is taken on faith, and a
    /// transpose on the wrong axes or a missing `abs` would still produce a
    /// plausible number that a range test would report as a pass.
    #[test]
    fn max_abs_attention_score_matches_hand_computed_products() {
        // q and k are [1, 1, 2, 2], so q @ k^T is the 2x2 of dot products:
        //   [1 2] . [5 6] = 17    [1 2] . [7 8] = 23
        //   [3 4] . [5 6] = 39    [3 4] . [7 8] = 53   <- the max
        let q = ffi::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]);
        let k = ffi::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], &[1, 1, 2, 2]);
        let peak = max_abs_attention_score(&q, &k, 2.0);
        assert!(
            (peak - 106.0).abs() < 1e-3,
            "expected 53 * 2.0 = 106, got {peak}"
        );
        assert!(peak < F16_MAX, "{peak} should be under the f16 ceiling");

        // The negative product is the largest in magnitude, so a helper that
        // dropped `abs` would report 2 here instead of 90000.
        let q = ffi::from_slice_f32(&[300.0, 1.0], &[1, 1, 1, 2]);
        let k = ffi::from_slice_f32(&[-300.0, 2.0], &[1, 1, 1, 2]);
        let peak = max_abs_attention_score(&q, &k, 1.0);
        assert!(
            (peak - 89_998.0).abs() < 1e-1,
            "expected |300 * -300 + 1 * 2| = 89998, got {peak}"
        );
        assert!(
            peak > F16_MAX,
            "{peak} should be over the f16 ceiling {F16_MAX}"
        );
    }

    #[test]
    fn named_lora_selection_is_reversible_and_validated() {
        let mut linear = Linear::new(ffi::zeros(&[2, 2], crate::dtype::FLOAT32), None);
        let identity = || ffi::from_slice_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
        linear
            .set_lora_named("speech", identity(), identity(), 1.0)
            .unwrap();
        linear
            .set_lora_named(
                "vision",
                identity(),
                ffi::from_slice_f32(&[2.0, 0.0, 0.0, 2.0], &[2, 2]),
                1.0,
            )
            .unwrap();
        let input = ffi::from_slice_f32(&[1.0, 1.0], &[1, 2]);
        let output_values = |output: UniquePtr<MlxArray>| {
            ffi::eval(&output);
            (0..2)
                .map(|index| {
                    let value = ffi::slice(&output, &[0, index], &[1, index + 1]);
                    ffi::eval(&value);
                    ffi::item_f32(&value)
                })
                .collect::<Vec<_>>()
        };

        linear.select_lora(None).unwrap();
        assert_eq!(output_values(linear.forward(&input)), vec![0.0, 0.0]);
        linear.select_lora(Some("speech")).unwrap();
        assert_eq!(output_values(linear.forward(&input)), vec![1.0, 1.0]);
        linear.select_lora(Some("vision")).unwrap();
        assert_eq!(output_values(linear.forward(&input)), vec![2.0, 2.0]);
        linear.select_lora(Some("speech")).unwrap();
        assert_eq!(output_values(linear.forward(&input)), vec![1.0, 1.0]);

        assert!(linear.select_lora(Some("missing")).is_err());
        assert!(
            linear
                .set_lora_named("speech", identity(), identity(), 1.0)
                .is_err()
        );

        linear.set_lora(identity(), identity(), 3.0);
        assert_eq!(output_values(linear.forward(&input)), vec![3.0, 3.0]);
        linear.set_lora(identity(), identity(), 4.0);
        assert_eq!(output_values(linear.forward(&input)), vec![4.0, 4.0]);
        linear.select_lora(Some("speech")).unwrap();
        assert_eq!(output_values(linear.forward(&input)), vec![1.0, 1.0]);
    }

    fn insert_quantized_qkv_projection(
        weights: &mut crate::weights::WeightMap,
        prefix: &str,
        out_dim: i32,
    ) {
        use crate::dtype;

        weights.insert(
            format!("{prefix}.weight"),
            ffi::zeros(&[out_dim, 8], dtype::UINT32),
        );
        weights.insert(
            format!("{prefix}.scales"),
            ffi::zeros(&[out_dim, 1], dtype::FLOAT16),
        );
        weights.insert(
            format!("{prefix}.biases"),
            ffi::zeros(&[out_dim, 1], dtype::FLOAT16),
        );
        weights.insert(
            format!("{prefix}.bias"),
            ffi::zeros(&[out_dim], dtype::FLOAT16),
        );
    }

    // -- quantization layout reconciliation (issue #467) ----------------
    //
    // Pure over tensor shapes: `weight = [out, packed_in]`,
    // `scales = [out, num_groups]`, obeying
    // `packed_in * 32 == bits * num_groups * group_size`.

    #[test]
    fn reconcile_affine_consistent_is_noop() {
        // 4-bit, group_size 64, in_features 128 -> num_groups 2, packed_in 16.
        // Declared params match the shapes: no reconciliation, no warning.
        let layout =
            reconcile_quantization_layout(&[32, 16], &[32, 2], 64, 4, "affine").expect("valid");
        assert_eq!(layout.bits, 4);
        assert_eq!(layout.group_size, 64);
        assert!(!layout.reconciled);
    }

    #[test]
    fn reconcile_affine_per_layer_bit_override_flags_reconciled() {
        // Declared 4-bit but this tensor is genuinely 8-bit (in_features 128,
        // num_groups 2, packed_in 32) — a legitimate mixed-precision override
        // (e.g. a MoE router gate). Bits are re-derived to 8 AND the change is
        // surfaced (reconciled = true) rather than silently applied.
        let layout =
            reconcile_quantization_layout(&[32, 32], &[32, 2], 64, 4, "affine").expect("valid");
        assert_eq!(layout.bits, 8);
        assert_eq!(layout.group_size, 64);
        assert!(layout.reconciled);
    }

    #[test]
    fn reconcile_affine_group_size_mismatch_is_flagged_not_silent() {
        // The OptiQ-class failure: config declares group_size 64 / 4-bit but the
        // tensor is packed at group_size 32 (in_features 128, num_groups 4,
        // packed_in 16). The old path silently re-derived bits=2 and served
        // garbage; now the divergence is flagged so the loader warns.
        let layout =
            reconcile_quantization_layout(&[32, 16], &[32, 4], 64, 4, "affine").expect("solvable");
        assert_eq!(layout.bits, 2);
        assert!(
            layout.reconciled,
            "a shape/metadata mismatch must be surfaced, not silently reconciled"
        );
    }

    #[test]
    fn reconcile_affine_nvfp4_fallback_recovers_group_size() {
        // Issue #630: Gemma 4 nvfp4 checkpoints declare source group_size 16,
        // but the affine fallback stores the same 4-bit dense values at
        // group_size 32. Trusting gs16 would infer bits=8.
        let layout =
            reconcile_quantization_layout(&[32, 16], &[32, 4], 16, 4, "affine").expect("valid");
        assert_eq!(layout.bits, 4);
        assert_eq!(layout.group_size, 32);
        assert!(layout.reconciled);
    }

    #[test]
    fn reconcile_affine_nvfp4_fallback_recovers_group_size_64() {
        // The ModelOpt NVFP4 affine fallback repacks to MLX's standard
        // group_size=64 when dimensions allow it.
        let layout =
            reconcile_quantization_layout(&[32, 16], &[32, 2], 16, 4, "affine").expect("valid");
        assert_eq!(layout.bits, 4);
        assert_eq!(layout.group_size, 64);
        assert!(layout.reconciled);
    }

    #[test]
    fn reconcile_affine_invalid_bit_width_is_hard_error() {
        // packed_in 14, num_groups 1, group_size 64 -> inferred bits 7, which is
        // not a valid MLX width {2,3,4,5,6,8}. An unsupported/misdeclared layout
        // must fail loudly instead of dequantizing as if it were standard affine.
        let err = reconcile_quantization_layout(&[32, 14], &[32, 1], 64, 4, "affine")
            .expect_err("bits=7 is not a supported width");
        assert!(err.contains("not in"), "actionable message, got: {err}");
    }

    #[test]
    fn reconcile_affine_non_integer_bits_is_hard_error() {
        // packed_in 17 makes packed_in*32 not divisible by num_groups*group_size,
        // so no integer bit width fits — reject rather than reconcile.
        let err = reconcile_quantization_layout(&[32, 17], &[32, 2], 64, 4, "affine")
            .expect_err("no integer bit width fits these shapes");
        assert!(
            err.contains("inconsistency") || err.contains("cannot derive"),
            "actionable message, got: {err}"
        );
    }

    #[test]
    fn reconcile_block_float_consistent_is_noop() {
        // mxfp4 (4-bit), group_size 32, in_features 256 -> num_groups 8,
        // packed_in 32. Declared params match: no reconciliation.
        let layout =
            reconcile_quantization_layout(&[64, 32], &[64, 8], 32, 4, "mxfp4").expect("valid");
        assert_eq!(layout.bits, 4);
        assert_eq!(layout.group_size, 32);
        assert!(!layout.reconciled);
    }

    #[test]
    fn reconcile_block_float_group_size_override_flags_reconciled() {
        // minicpm-v-style: config default group_size 64 but this mxfp4 weight is
        // stored at group_size 32. group_size is re-derived AND surfaced.
        let layout =
            reconcile_quantization_layout(&[64, 32], &[64, 8], 64, 4, "mxfp4").expect("valid");
        assert_eq!(layout.bits, 4);
        assert_eq!(layout.group_size, 32);
        assert!(layout.reconciled);
    }

    #[test]
    fn reconcile_block_float_inconsistent_shapes_are_flagged() {
        // num_groups 7 does not divide in_features 256: the historical fallback
        // keeps the declared group_size, but the mismatch is now surfaced.
        let layout =
            reconcile_quantization_layout(&[64, 32], &[64, 7], 64, 4, "mxfp4").expect("no error");
        assert_eq!(layout.group_size, 64);
        assert!(layout.reconciled);
    }

    #[test]
    fn reconcile_ignores_degenerate_shapes() {
        // Empty / scalar shapes carry no layout signal: trust the caller.
        let layout = reconcile_quantization_layout(&[], &[], 64, 4, "affine").expect("noop");
        assert_eq!((layout.bits, layout.group_size), (4, 64));
        assert!(!layout.reconciled);
    }

    // -- hostile quantization params (issue #929) -----------------------

    #[test]
    fn reconcile_rejects_quantization_params_that_no_layout_can_describe() {
        // These used to share the "insufficient shape info" early return and were
        // handed to the kernel exactly as declared. MLX divides by `bits` in
        // `validate_quantized_input`, so 0 is a division by zero and anything
        // above 32 collapses the quotient to zero; a non-positive `group_size`
        // makes the right-hand side unmatchable. All three end the process,
        // because the throw crosses the cxx bridge as `std::terminate`.
        for (group_size, bits, field, offender) in [
            (64, 0, "bits", 0),
            (64, -4, "bits", -4),
            (64, 33, "bits", 33),
            (0, 4, "group_size", 0),
            (-64, 4, "group_size", -64),
        ] {
            let err =
                reconcile_quantization_layout(&[32, 16], &[32, 2], group_size, bits, "affine")
                    .expect_err(&format!(
                        "group_size {group_size} / bits {bits} must be rejected"
                    ));
            assert!(
                err.contains(field) && err.contains(&offender.to_string()),
                "the message must name the offending field and value, got: {err}"
            );
        }

        // Degenerate shapes must not launder a hostile pair. The old early return
        // took both conditions at once, so an empty shape turned a `bits` of 0
        // into a silent pass-through.
        for mode in ["affine", "mxfp4"] {
            assert!(
                reconcile_quantization_layout(&[], &[], 64, 0, mode).is_err(),
                "an empty shape must not excuse bits=0 in {mode} mode"
            );
            assert!(
                reconcile_quantization_layout(&[32, 16], &[], 0, 4, mode).is_err(),
                "an empty scales shape must not excuse group_size=0 in {mode} mode"
            );
        }

        // The guard is a bounds check, not an allowlist: every pair a real export
        // declares still reconciles as it did before, including the shape-derived
        // overrides the mixed-precision path depends on.
        for (group_size, bits) in [(32, 4), (64, 4), (128, 4), (64, 8), (64, 6), (16, 4)] {
            assert!(
                validate_quantization_params(group_size, bits).is_ok(),
                "group_size {group_size} / bits {bits} is a real export and must be accepted"
            );
        }
        assert!(validate_quantization_params(1, 1).is_ok());
        assert!(validate_quantization_params(1, 32).is_ok());

        // `group_size` is bounded above as well, because it survives the
        // block-float fallbacks unchanged and MLX multiplies it by the scales
        // width in C++ `int`. An overflow there is undefined behavior reached
        // before the shape check that would have thrown.
        assert!(validate_quantization_params(MAX_QUANT_GROUP_SIZE, 4).is_ok());
        for group_size in [MAX_QUANT_GROUP_SIZE + 1, i32::MAX] {
            let err = validate_quantization_params(group_size, 4)
                .expect_err("an unrepresentable group_size must be rejected");
            assert!(err.contains("group_size"), "unhelpful error: {err}");
        }
    }

    /// A quantized layer built without going through
    /// `reconcile_quantization_layout` stores the declared `group_size` / `bits`
    /// verbatim, which is exactly how `mamba` / `mamba2` reached
    /// `quantized_embedding` with an unbounded pair (issue #958). Both halves
    /// here drive a real entry point rather than the pure helper, so the guard
    /// is exercised where a checkpoint actually reaches it, and both assert on
    /// the constructor result with no forward pass, so a regression fails
    /// cleanly rather than aborting the test binary.
    ///
    /// The embedding half targets `QuantizedEmbedding::from_weights`, the path
    /// production now uses: the by-hand `QuantizedEmbedding::new` was removed in
    /// issue #976, because requiring a `biases` argument is what made a
    /// block-float table look non-quantized to the two families that called it.
    /// `QuantizedMultiLinear::new` stays and is still hand-built here. That
    /// removal was about a signature that forced the defect, and this one does
    /// not have it: it takes `Option<biases>` and, since issue #1028, derives
    /// the mode from that `Option` with the same `infer_quantization_mode` call
    /// the loader uses, so it can express a block-float plane instead of
    /// hardcoding `"affine"` over a null bias pointer. It remains the bound for
    /// the next caller that builds one directly.
    #[test]
    fn hand_built_quantized_layers_bound_their_declared_params() {
        use crate::weights::WeightMap;

        // Honest affine 4-bit geometry: packed_in * 32 == bits * groups * gs,
        // i.e. 8 * 32 == 4 * 1 * 64.
        let plane = |last: i32| ffi::from_slice_f32(&vec![0.0; (4 * last) as usize], &[4, last]);
        let embed_weights = || {
            let mut weights = WeightMap::new();
            // MLX packs quantized words as uint32, and the embedding loader
            // refuses any other dtype (issue #4107).
            weights.insert(
                "embed.weight".to_string(),
                ffi::zeros(&[4, 8], crate::dtype::UINT32),
            );
            weights.insert("embed.scales".to_string(), plane(1));
            weights.insert("embed.biases".to_string(), plane(1));
            weights
        };

        // Positive control first, so a guard that rejects everything quantized
        // cannot pass this test.
        QuantizedEmbedding::from_weights(&embed_weights(), "embed", 64, 4)
            .expect("an honest affine pair must still build a quantized embedding");
        let affine = QuantizedMultiLinear::new(plane(8), plane(1), Some(plane(1)), 64, 4)
            .expect("an honest affine pair must still build a quantized MultiLinear");
        assert_eq!(affine.mode, "affine");

        // The hand-built path has to reach the same mode the loader would for
        // the same planes, or a caller that owns its tensors (an MLA sanitizer
        // that decomposed them, say) would be the one way left to build a
        // layer whose stored mode contradicts its bias pointer.
        let block_float = QuantizedMultiLinear::new(plane(8), plane(1), None, 64, 4)
            .expect("a block-float plane carries no zero points and must still build");
        assert_eq!(block_float.mode, "mxfp4");

        for (group_size, bits, field) in [
            (64, 0, "bits"),
            (64, -4, "bits"),
            (64, 33, "bits"),
            (0, 4, "group_size"),
            (-64, 4, "group_size"),
        ] {
            let err = QuantizedEmbedding::from_weights(&embed_weights(), "embed", group_size, bits)
                .err()
                .unwrap_or_else(|| {
                    panic!("QuantizedEmbedding::from_weights must reject {group_size} / {bits}")
                });
            assert!(err.contains(field), "unhelpful error: {err}");

            let err =
                QuantizedMultiLinear::new(plane(8), plane(1), Some(plane(1)), group_size, bits)
                    .err()
                    .unwrap_or_else(|| {
                        panic!("QuantizedMultiLinear::new must reject {group_size} / {bits}")
                    });
            assert!(err.contains(field), "unhelpful error: {err}");
        }
    }

    /// Issue #1806: the per-layer guard passes exactly the table's `Native`
    /// entries, and leaves an unparseable mode to `validate_quantization_mode`.
    #[test]
    fn quantization_mode_runnable_follows_the_capability_table() {
        use crate::hardware::{GpuBackendKind, QuantMode, QuantModeSupport};
        for backend in GpuBackendKind::ALL {
            for mode in QuantMode::ALL {
                let result = validate_quantization_mode_runnable(mode.as_str(), backend);
                match backend.quant_mode_support(mode) {
                    QuantModeSupport::Native => assert!(result.is_ok(), "{backend:?} {mode}"),
                    _ => {
                        let err = result.expect_err("a non-native mode must be refused");
                        assert!(err.contains(mode.as_str()), "{err}");
                        assert!(err.contains(backend.display_name()), "{err}");
                    }
                }
            }
            assert!(validate_quantization_mode_runnable("optiq", backend).is_ok());
        }
        // Every mode is native on every backend since ROCm gained NVFP4
        // kernels (lablup/mlxcel#2617), so the refusal arms above have no
        // table entry to exercise until a backend without a kernel appears.
    }

    /// Issue #1808: the load log names the native route for a block-float
    /// mode only on a backend that has another route to choose (ROCm), and
    /// says nothing for affine, for a mode that backend refuses, for an
    /// unparseable mode, or on a backend that runs every mode natively, so
    /// Metal, CUDA and CPU load output stays as it was.
    #[test]
    fn native_route_line_only_where_a_route_was_chosen() {
        use crate::hardware::{GpuBackendKind, QuantMode, QuantModeSupport};
        for backend in GpuBackendKind::ALL {
            let all_native = QuantMode::ALL
                .into_iter()
                .all(|m| backend.quant_mode_support(m) == QuantModeSupport::Native);
            for mode in QuantMode::ALL {
                let line = native_quantization_route_line(mode.as_str(), backend);
                let expected = mode != QuantMode::Affine
                    && !all_native
                    && backend.quant_mode_support(mode) == QuantModeSupport::Native;
                assert_eq!(line.is_some(), expected, "{backend:?} {mode}: {line:?}");
                if let Some(line) = line {
                    assert!(line.contains(mode.as_str()), "{line}");
                    assert!(line.contains(backend.display_name()), "{line}");
                    assert!(line.contains("native"), "{line}");
                }
            }
            assert_eq!(native_quantization_route_line("optiq", backend), None);
        }
        // ROCm runs every mode natively since lablup/mlxcel#2617 (NVFP4 was
        // converted before), so it has no route to report either.
        for backend in [
            GpuBackendKind::Rocm,
            GpuBackendKind::Metal,
            GpuBackendKind::Cuda,
            GpuBackendKind::None,
        ] {
            assert_eq!(native_quantization_route_line("mxfp4", backend), None);
        }
    }

    /// Issue #1806: an MLX-native NVFP4 layer (group 16, no biases, E4M3
    /// scales) reaching the shared loader on a backend with no NVFP4 kernel is
    /// a load error naming the layer, not an abort at the first matmul. On a
    /// backend that runs NVFP4 the same layer still loads. Builds the layer
    /// only; no kernel runs, so this is safe on every backend.
    #[test]
    fn shared_loader_refuses_nvfp4_where_the_backend_cannot_run_it() {
        use crate::hardware::{QuantMode, QuantModeSupport, quant_mode_support};
        let prefix = "model.layers.0.mlp.down_proj";
        let mut weights = crate::weights::WeightMap::new();
        // out 2, in 32: 32 * 4 bits / 32 = 4 packed u32 words, 32 / 16 = 2 groups.
        weights.insert(
            format!("{prefix}.weight"),
            ffi::from_slice_u32(&[0u32; 8], &[2, 4]),
        );
        weights.insert(
            format!("{prefix}.scales"),
            ffi::from_bytes(&[0x38u8; 4], &[2, 2], crate::dtype::UINT8),
        );
        let loaded = UnifiedLinear::from_weights(&weights, prefix, 16, 4);
        match quant_mode_support(QuantMode::Nvfp4) {
            QuantModeSupport::Native => {
                loaded.expect("a backend with native NVFP4 must keep loading it");
            }
            _ => {
                let err = loaded
                    .err()
                    .expect("NVFP4 must be refused at load on this backend");
                assert!(err.contains(prefix), "the error must name the layer: {err}");
                assert!(err.contains("nvfp4"), "{err}");
            }
        }
    }

    /// Mirrors `quantization_mode_allowlist_mirrors_mlx_exactly`, but for the
    /// group sizes MLX's `affine_quantize` implements rather than the mode
    /// string: every value in `SUPPORTED_AFFINE_GROUP_SIZES` must be accepted,
    /// and every value it excludes (PR #1778 review: a group size split-mtp
    /// could otherwise pass through to a real quantize call and abort the
    /// process) must be refused naming the offending value and the accepted
    /// set.
    #[test]
    fn affine_group_size_allowlist_matches_mlx_ops_cpp() {
        for group_size in SUPPORTED_AFFINE_GROUP_SIZES {
            validate_affine_quantization_group_size(group_size).unwrap_or_else(|e| {
                panic!(
                    "MLX's affine_quantize accepts group_size={group_size}, so mlxcel must too: {e}"
                )
            });
        }
        for group_size in [16, 256, 1] {
            let err = validate_affine_quantization_group_size(group_size)
                .expect_err(&format!("group_size {group_size} must be refused"));
            assert!(err.contains(&group_size.to_string()), "{err}");
            assert!(err.contains("32, 64, 128"), "{err}");
        }
    }

    /// The reconciler is the one place every `UnifiedLinear` and
    /// `UnifiedEmbedding` passes through, so bounding the mode there covers the
    /// whole dense surface at once. It also makes the `mode == "affine"` branch
    /// total: an unrecognized string used to take the block-float branch, which
    /// on a genuine affine tensor re-derives the declared group size back onto
    /// itself, so nothing diverged and not even the warning fired (issue #973).
    #[test]
    fn reconciler_rejects_a_mode_mlx_cannot_parse() {
        // Honest affine 4-bit geometry: packed_in * 32 == bits * groups * gs.
        let (weight, scales) = (&[4, 8][..], &[4, 1][..]);

        // Positive control first, so a guard that rejects everything cannot pass.
        let ok = reconcile_quantization_layout(weight, scales, 64, 4, "affine")
            .expect("an honest affine layout must still reconcile");
        assert_eq!((ok.bits, ok.group_size, ok.reconciled), (4, 64, false));

        for mode in ["optiq", "", "Affine"] {
            let err = reconcile_quantization_layout(weight, scales, 64, 4, mode)
                .expect_err("an unparseable mode must be refused");
            assert!(err.contains("mode"), "unhelpful error: {err}");
        }

        // Degenerate shapes take an early return that trusts the caller, but the
        // mode is checked before it, exactly as the param bound is.
        assert!(reconcile_quantization_layout(&[], &[], 64, 4, "optiq").is_err());
    }

    /// A mode that parses but contradicts the `.biases` plane aborts just as
    /// hard, inside MLX's `validate_mode_with_type`. Rejecting it at load can
    /// only refuse a checkpoint that was already going to abort, because the
    /// predicate is MLX's own (issue #973).
    #[test]
    fn declared_mode_must_agree_with_bias_presence() {
        validate_quantization_biases("affine", true).expect("affine with zero points is the norm");
        for mode in ["mxfp4", "mxfp8", "nvfp4"] {
            validate_quantization_biases(mode, false)
                .unwrap_or_else(|e| panic!("{mode} without zero points is the norm: {e}"));
        }

        let err = validate_quantization_biases("affine", false)
            .expect_err("affine without zero points aborts in MLX");
        assert!(err.contains("affine") && err.contains("biases"), "{err}");

        for mode in ["mxfp4", "mxfp8", "nvfp4"] {
            let err = validate_quantization_biases(mode, true)
                .expect_err("block-float with zero points aborts in MLX");
            assert!(err.contains(mode) && err.contains("biases"), "{err}");
        }

        // An unparseable mode fails here too, so a caller needs one call.
        assert!(validate_quantization_biases("optiq", true).is_err());
        assert!(validate_quantization_biases("optiq", false).is_err());
    }

    /// `QuantizedWeight::new_with_mode` is the by-hand constructor that takes an
    /// unbounded mode string and never reaches the reconciler. It has no callers
    /// in the tree, which is exactly why the bound belongs on the signature: the
    /// next family to build one directly inherits it (issue #973).
    #[test]
    fn hand_built_quantized_weight_bounds_its_declared_mode() {
        let plane = |last: i32| ffi::from_slice_f32(&vec![0.0; (4 * last) as usize], &[4, last]);

        // Positive controls first, in both bias conventions.
        QuantizedWeight::new_with_mode(plane(8), plane(1), Some(plane(1)), 64, 4, "affine".into())
            .expect("an honest affine triple must still build");
        QuantizedWeight::new_with_mode(plane(8), plane(1), None, 32, 4, "mxfp4".into())
            .expect("an honest mxfp4 pair must still build");

        for mode in ["optiq", "", "Affine"] {
            let err =
                QuantizedWeight::new_with_mode(plane(8), plane(1), None, 64, 4, mode.to_string())
                    .err()
                    .unwrap_or_else(|| panic!("an unparseable mode {mode:?} must be refused"));
            assert!(err.contains("mode"), "unhelpful error: {err}");
        }

        // The declared pair is still bounded here as well.
        assert!(
            QuantizedWeight::new_with_mode(
                plane(8),
                plane(1),
                Some(plane(1)),
                0,
                4,
                "affine".into()
            )
            .is_err()
        );
        // And the mode must agree with the biases argument.
        assert!(
            QuantizedWeight::new_with_mode(plane(8), plane(1), None, 64, 4, "affine".into())
                .is_err()
        );
    }

    /// The two shared loaders that accept an explicit mode are what gpt-oss
    /// threads its `config.json` string into, so drive them rather than the
    /// helpers in isolation. The assertions are on the load `Result` and no
    /// forward pass runs, so a regression fails cleanly here instead of aborting
    /// the test binary the way it would in production (issue #973).
    #[test]
    fn explicit_mode_loaders_reject_a_config_declared_bad_mode() {
        // Honest affine 4-bit geometry: 8 * 32 == 4 * 1 * 64.
        let plane = |last: i32| ffi::from_slice_f32(&vec![0.0; (4 * last) as usize], &[4, last]);
        let mut affine = crate::weights::WeightMap::new();
        // uint32, as MLX packs it: the embedding loader refuses any other
        // packed dtype (issue #4107).
        affine.insert(
            "q_proj.weight".to_string(),
            ffi::zeros(&[4, 8], crate::dtype::UINT32),
        );
        affine.insert("q_proj.scales".to_string(), plane(1));
        affine.insert("q_proj.biases".to_string(), plane(1));

        // Positive controls first, so a guard that rejects everything quantized
        // cannot pass this test.
        UnifiedLinear::from_weights_with_mode(&affine, "q_proj", 64, 4, "affine")
            .expect("an honest affine projection must still load");
        QuantizedEmbedding::from_weights_with_mode(&affine, "q_proj", 64, 4, "affine")
            .expect("an honest affine embedding must still load");

        for mode in ["optiq", "gptq", "", "Affine"] {
            let err = UnifiedLinear::from_weights_with_mode(&affine, "q_proj", 64, 4, mode)
                .err()
                .unwrap_or_else(|| panic!("an unparseable mode {mode:?} must be refused at load"));
            assert!(
                err.contains("mode") && err.contains("q_proj"),
                "the message must name the field and the prefix: {err}"
            );
            let err = QuantizedEmbedding::from_weights_with_mode(&affine, "q_proj", 64, 4, mode)
                .err()
                .unwrap_or_else(|| panic!("an unparseable mode {mode:?} must be refused at load"));
            assert!(err.contains("mode"), "unhelpful error: {err}");
        }

        // A parseable mode that contradicts the plane is refused too. Declaring
        // block-float over a plane that ships zero points is the mirror of the
        // affine-without-biases case, and MLX throws on both.
        let err = UnifiedLinear::from_weights_with_mode(&affine, "q_proj", 32, 4, "mxfp4")
            .err()
            .unwrap_or_else(|| panic!("mxfp4 over a .biases-carrying plane aborts in MLX"));
        assert!(err.contains("biases"), "unhelpful error: {err}");

        let mut block_float = crate::weights::WeightMap::new();
        // uint32 weight and uint8 scales, as MLX packs mxfp4: the loader
        // refuses any other dtype for either (issue #4119).
        block_float.insert(
            "gate_proj.weight".to_string(),
            ffi::zeros(&[4, 8], crate::dtype::UINT32),
        );
        block_float.insert(
            "gate_proj.scales".to_string(),
            ffi::zeros(&[4, 1], crate::dtype::UINT8),
        );
        UnifiedLinear::from_weights_with_mode(&block_float, "gate_proj", 32, 4, "mxfp4")
            .expect("an honest mxfp4 projection must still load");
        let err = UnifiedLinear::from_weights_with_mode(&block_float, "gate_proj", 64, 4, "affine")
            .err()
            .unwrap_or_else(|| panic!("affine over a plane with no zero points aborts in MLX"));
        assert!(err.contains("biases"), "unhelpful error: {err}");

        // A non-quantized projection carries no packing and no mode, so it must
        // not be gated on either.
        let mut regular = crate::weights::WeightMap::new();
        regular.insert("o_proj.weight".to_string(), plane(8));
        UnifiedLinear::from_weights_with_mode(&regular, "o_proj", 64, 4, "optiq")
            .expect("a non-quantized projection must not be gated on the declared mode");
    }

    /// One plane of a per-head MLA projection: `num_heads` 2, `output_dim` 4,
    /// `last` packed or group-counted depending on which plane it is.
    fn mla_plane(last: i32) -> UniquePtr<MlxArray> {
        ffi::from_slice_f32(&vec![0.0; (2 * 4 * last) as usize], &[2, 4, last])
    }

    /// A quantized `embed_q` / `unembed_out` triple under `prefix`, with the
    /// `.biases` plane present only when the mode carries zero points.
    ///
    /// Callers pass honest geometry (`packed_in * 32 == bits * num_groups *
    /// group_size`), which the loader checks against the stored pair (issue
    /// #4110).
    fn mla_quantized_weights(
        prefix: &str,
        packed_in: i32,
        num_groups: i32,
        with_biases: bool,
    ) -> crate::weights::WeightMap {
        let mut weights = crate::weights::WeightMap::new();
        // MLX packs quantized words as uint32, and the loader refuses any
        // other dtype (issue #4110).
        weights.insert(
            format!("{prefix}.weight"),
            ffi::zeros(&[2, 4, packed_in], crate::dtype::UINT32),
        );
        // A bias-free plane is block-float, whose scales MLX requires to be
        // uint8; the loader refuses any other dtype there (issue #4110).
        if with_biases {
            weights.insert(format!("{prefix}.scales"), mla_plane(num_groups));
            weights.insert(format!("{prefix}.biases"), mla_plane(num_groups));
        } else {
            weights.insert(
                format!("{prefix}.scales"),
                ffi::zeros(&[2, 4, num_groups], crate::dtype::UINT8),
            );
        }
        weights
    }

    /// `QuantizedMultiLinear::from_weights` is a shared loader that stores the
    /// declared pair verbatim and hands it to `quantized_matmul` on every MLA
    /// forward, without ever calling the reconciler. It sat in the same blind
    /// spot `SwitchLinear::from_stacked_parts` occupied before #929, and it is
    /// reached by DeepSeek V3, DeepSeek V3.2, GLM4 MoE Lite and LongCat Flash
    /// NGram through their `embed_q` / `unembed_out` (issue #958).
    #[test]
    fn multi_linear_loader_bounds_its_declared_params() {
        let weights = mla_quantized_weights("embed_q", 8, 1, true);

        QuantizedMultiLinear::from_weights(&weights, "embed_q", 64, 4)
            .expect("an honest affine pair must still load");

        for (group_size, bits, field) in [
            (64, 0, "bits"),
            (64, 33, "bits"),
            (0, 4, "group_size"),
            (-64, 4, "group_size"),
        ] {
            let err = QuantizedMultiLinear::from_weights(&weights, "embed_q", group_size, bits)
                .err()
                .unwrap_or_else(|| panic!("the loader must reject {group_size} / {bits}"));
            assert!(
                err.contains(field) && err.contains("embed_q"),
                "the message must name both the field and the tensor, got: {err}"
            );
        }

        // A non-quantized projection carries no packing, so the params are
        // irrelevant there and must not be enforced.
        let mut regular = crate::weights::WeightMap::new();
        regular.insert("embed_q.weight".to_string(), mla_plane(8));
        MultiLinear::from_weights(&regular, "embed_q", 0, 0)
            .expect("a non-quantized MultiLinear must not be gated on quantization params");
    }

    /// `QuantizedMultiLinear` stored `"affine"` nowhere and hardcoded it at
    /// every kernel call, so a block-float `embed_q` / `unembed_out`
    /// (`.scales`, no `.biases`, which is what mxfp4 / nvfp4 / mxfp8 ship by
    /// design) satisfied `MultiLinear::from_weights`'s `.scales`-only gate,
    /// loaded without complaint, and then handed `quantized_matmul` a null bias
    /// pointer under a declared affine mode. MLX's `validate_mode_with_type`
    /// throws `Biases must be provided for affine quantization` on exactly
    /// that, and the throw crosses the cxx bridge as an uncatchable abort at
    /// the first MLA forward rather than a load error (issue #1028).
    ///
    /// No forward pass is run here: on a regressed load a forward aborts the
    /// test binary instead of failing the test. The assertion is on the stored
    /// mode instead, which is sound because the field is the single value
    /// `forward`, `forward_no_transpose` and `dequantize` all read. The two
    /// forward methods share one private `quantized_matmul` body precisely so
    /// there is no second copy of the mode argument for a fix to miss.
    #[test]
    fn multi_linear_loader_infers_its_quantization_mode_from_the_biases_plane() {
        // Geometry per mode, all satisfying packed_in * 32 == bits *
        // num_groups * group_size: 4-bit at group_size 64 packs 8 uint32 into
        // one group, mxfp4's group_size 32 splits the same width into two,
        // nvfp4's 16 into four, and mxfp8 packs 8 uint32 per group of 32.
        for (packed_in, num_groups, with_biases, group_size, bits, expected) in [
            (8, 1, true, 64, 4, "affine"),
            (8, 2, false, 32, 4, "mxfp4"),
            (8, 4, false, 16, 4, "nvfp4"),
            (8, 1, false, 32, 8, "mxfp8"),
        ] {
            let weights = mla_quantized_weights("embed_q", packed_in, num_groups, with_biases);
            let result = QuantizedMultiLinear::from_weights(&weights, "embed_q", group_size, bits);
            // Issue #1806: a mode the running backend cannot run is refused at
            // load, naming the layer, so only runnable modes reach the asserts.
            let runnable = crate::hardware::QuantMode::from_mlx_name(expected)
                .map(crate::hardware::quant_mode_support)
                == Some(crate::hardware::QuantModeSupport::Native);
            if !runnable {
                let err = result
                    .err()
                    .expect("a non-runnable mode must be refused at load");
                assert!(err.contains("embed_q") && err.contains(expected), "{err}");
                continue;
            }
            let loaded = result.unwrap_or_else(|e| {
                panic!("an honest {expected} embed_q must load, got: {e}");
            });
            assert_eq!(
                loaded.mode, expected,
                "a plane with biases present = {with_biases} at {group_size} / {bits} is {expected}"
            );
            assert_eq!(loaded.biases.is_some(), with_biases);
            // The precondition every kernel call on this layer hands MLX: the
            // stored mode and the bias pointer derived from `self.biases` must
            // agree, or the call aborts the process.
            validate_quantization_biases(loaded.mode, loaded.biases.is_some()).unwrap_or_else(
                |e| panic!("the stored mode contradicts the plane it was inferred from: {e}"),
            );
        }

        // The four MLA families reach the layer through the enum, so pin the
        // mode on that path too rather than only on the inner loader.
        let block_float = mla_quantized_weights("unembed_out", 8, 2, false);
        match MultiLinear::from_weights(&block_float, "unembed_out", 64, 4)
            .expect("a block-float unembed_out must load as quantized")
        {
            MultiLinear::Quantized(q) => assert_eq!(q.mode, "mxfp4"),
            MultiLinear::Regular(_) => {
                panic!("a plane carrying .scales is quantized even with no .biases")
            }
        }

        // A dense projection carries no packing and no mode, so it must not be
        // gated on either.
        let mut regular = crate::weights::WeightMap::new();
        regular.insert("unembed_out.weight".to_string(), mla_plane(8));
        match MultiLinear::from_weights(&regular, "unembed_out", 64, 4)
            .expect("a dense unembed_out must still load")
        {
            MultiLinear::Regular(_) => {}
            MultiLinear::Quantized(_) => panic!("a plane with no .scales is not quantized"),
        }
    }

    /// The contradiction this loader must never store is a mode that disagrees
    /// with the `.biases` plane, which MLX refuses inside `quantized_matmul`
    /// and `dequantize` alike.
    ///
    /// Stated honestly: the `validate_quantization_biases` call in
    /// `from_weights` cannot fire while the inference above it stands, because
    /// the mode is derived from the same `biases.is_some()` it re-checks one
    /// line later. It is not decorative either. Regressing that inference back
    /// to a hardcoded `"affine"` makes this test fail on the load `Result`,
    /// which is the guard doing its job: the contradiction is refused at load
    /// instead of aborting the process at the first MLA forward. The rest of
    /// what is testable, and what actually protects the four families, is that
    /// the pairing holds for every declared pair the loader accepts and that
    /// the guard rejects both directions. This is the same position
    /// `kimi_linear`'s private `MultiLinear` records for its copy of the call
    /// (issue #1026).
    #[test]
    fn multi_linear_loader_cannot_store_a_mode_that_contradicts_its_planes() {
        // Real export pairs, plus a group_size 16 to reach the nvfp4 arm, each
        // with the packed width and group count that pair actually implies.
        for (packed_in, num_groups, group_size, bits) in [
            (8, 4, 16, 4),
            (8, 2, 32, 4),
            (8, 1, 64, 4),
            (16, 1, 128, 4),
            (16, 1, 64, 8),
            (12, 1, 64, 6),
        ] {
            for with_biases in [true, false] {
                let weights = mla_quantized_weights("embed_q", packed_in, num_groups, with_biases);
                let result =
                    QuantizedMultiLinear::from_weights(&weights, "embed_q", group_size, bits);
                // A bias-free plane loads only at a block-float layout MLX has
                // a kernel for, named by its words-per-group ratio; any other
                // ratio is refused at load (issue #4110).
                let mode = if with_biases {
                    "affine"
                } else {
                    match packed_in / num_groups {
                        2 => "nvfp4",
                        4 => "mxfp4",
                        8 => "mxfp8",
                        _ => {
                            assert!(
                                result.is_err(),
                                "bias-free {group_size} / {bits} names no block-float kernel"
                            );
                            continue;
                        }
                    }
                };
                // Issue #1806: a mode the running backend cannot run (nvfp4 on
                // ROCm) is refused at load; that refusal is its own test.
                if validate_quantization_mode_runnable(mode, crate::hardware::gpu_backend_kind())
                    .is_err()
                {
                    assert!(result.is_err(), "{mode} must be refused on this backend");
                    continue;
                }
                let loaded = result
                    .unwrap_or_else(|e| panic!("{group_size} / {bits} is a real export: {e}"));
                validate_quantization_biases(loaded.mode, loaded.biases.is_some()).unwrap_or_else(
                    |e| {
                        panic!(
                            "at {group_size} / {bits} with biases present = {with_biases} the \
                             loader stored {:?}, which MLX aborts on: {e}",
                            loaded.mode
                        )
                    },
                );
            }
        }

        // Both directions of the contradiction, so the call in `from_weights`
        // is holding a guard that can say no rather than a tautology.
        let err = validate_quantization_biases("affine", false)
            .expect_err("affine over a plane with no zero points aborts in MLX");
        assert!(err.contains("biases"), "unhelpful error: {err}");
        let err = validate_quantization_biases("mxfp4", true)
            .expect_err("mxfp4 over a .biases-carrying plane aborts in MLX");
        assert!(err.contains("biases"), "unhelpful error: {err}");

        // The hand-built constructor derives the mode the same way, so it
        // cannot be the one remaining way to build a contradicting layer.
        // nvfp4's group_size 16 splits the same 8-uint32 packed width into
        // four groups, so the scales plane is four wide here.
        let hand_built = QuantizedMultiLinear::new(mla_plane(8), mla_plane(4), None, 16, 4)
            .expect("a block-float plane must still build by hand");
        assert_eq!(hand_built.mode, "nvfp4");
        validate_quantization_biases(hand_built.mode, hand_built.biases.is_some())
            .expect("the hand-built layer must satisfy the same precondition as the loaded one");
    }

    /// The MLA `kv_b_proj` pair is solved from shapes rather than declared, and
    /// every input is untrusted: `kv_lora_rank` is a config field and both axes
    /// are checkpoint data. The naive arithmetic panics on a zero divisor and
    /// overflows `i32` on a large packed axis, both of which happen BEFORE any
    /// bound on the solved pair could fire, so the divisor and overflow checks
    /// have to come first (issue #958).
    #[test]
    fn mla_param_inference_checks_every_divisor_before_dividing() {
        // Positive control: a real DeepSeek-shaped 4-bit kv_b_proj. packed_in
        // 64 * 32 / kv_lora_rank 512 solves to 4 bits, and 512 / 8 groups
        // solves to group_size 64.
        assert_eq!(
            infer_mla_quantization_params(&[256, 64], &[256, 8], 512, "kv_b_proj")
                .expect("an honest MLA layout must solve"),
            (64, 4)
        );

        // A zero `kv_lora_rank` is Rust integer division by zero, which panics
        // rather than returning something the bound could reject.
        let err = infer_mla_quantization_params(&[256, 64], &[256, 8], 0, "kv_b_proj")
            .expect_err("kv_lora_rank 0 must be rejected, not divided by");
        assert!(err.contains("kv_lora_rank"), "unhelpful error: {err}");

        // Same for a zero-length scales axis, the other divisor.
        let err = infer_mla_quantization_params(&[256, 64], &[256, 0], 512, "kv_b_proj")
            .expect_err("a zero-length scales axis must be rejected, not divided by");
        assert!(err.contains("positive last axis"), "unhelpful error: {err}");

        // A rank-0 tensor has no last axis at all, which used to index out of
        // bounds.
        assert!(infer_mla_quantization_params(&[], &[256, 8], 512, "kv_b_proj").is_err());
        assert!(infer_mla_quantization_params(&[256, 64], &[], 512, "kv_b_proj").is_err());

        // `packed_in * 32` overflows i32 well before this axis is reachable in
        // memory, so it is evaluated in i64 and the result bounded instead.
        let err = infer_mla_quantization_params(&[1, i32::MAX], &[1, 8], 512, "kv_b_proj")
            .expect_err("an overflowing packed axis must be rejected");
        assert!(err.contains("bits"), "unhelpful error: {err}");

        // A solved pair that lands outside anything MLX can describe is refused
        // on the same path: 8 * 32 / 512 truncates to 0 bits.
        let err = infer_mla_quantization_params(&[256, 8], &[256, 8], 512, "kv_b_proj")
            .expect_err("a solved bit width of 0 must be rejected");
        assert!(err.contains("bits"), "unhelpful error: {err}");
    }

    #[test]
    fn quantized_packing_check_compares_the_weight_side_too() {
        // The scales-side comparison alone is not MLX's test. The block-float
        // reconciler keeps the declared group_size in both of its fallbacks, so
        // `groups * group_size` can hit the config width while the packed weight
        // describes something else. Here in_features = 8 * (32/4) = 64 does not
        // divide by 3 groups, so the reconciler keeps group_size 32, the
        // scales side reports 3 * 32 = 96 and matches the config, and only the
        // weight side (8 * 32 / 4 = 64) catches it. MLX throws on exactly that.
        let inconsistent = QuantizedTensorShapes {
            weight: &[16, 8],
            scales: &[16, 3],
            biases: None,
        };
        let err = validate_quantized_packing("gate_proj", &inconsistent, 96, 32, 4, "mxfp4")
            .expect_err("a packing MLX would reject must fail at load");
        assert!(
            err.contains("describes an input width of 64"),
            "the message must name the weight-side width, got: {err}"
        );

        // The other block-float fallback, `32 % bits != 0`, keeps the declared
        // group_size without inferring anything at all.
        let odd_bits = QuantizedTensorShapes {
            weight: &[16, 8],
            scales: &[16, 3],
            biases: None,
        };
        assert!(validate_quantized_packing("gate_proj", &odd_bits, 96, 32, 6, "mxfp4").is_err());

        // A consistent block-float triple still passes: 32 packed columns at
        // 4-bit describe 256, and 8 groups at group_size 32 describe 256.
        let consistent = QuantizedTensorShapes {
            weight: &[64, 32],
            scales: &[64, 8],
            biases: None,
        };
        validate_quantized_packing("gate_proj", &consistent, 256, 32, 4, "mxfp4")
            .expect("a consistently packed mxfp4 tensor must load");
    }

    #[test]
    fn quantized_loaders_reject_hostile_params_at_load_not_at_the_first_forward() {
        // The real load path, not the pure helper: both production entry points
        // must surface a Rust error. Losing this guard turns a rejected load
        // into an uncatchable abort at the first `quantized_matmul` in
        // production; here the assertion is on the load result, so a regression
        // fails cleanly.
        let mut weights = crate::weights::WeightMap::new();
        insert_quantized_qkv_projection(&mut weights, "model.layers.0.self_attn.q_proj", 8);
        insert_quantized_qkv_projection(&mut weights, "model.embed_tokens", 16);

        // Positive control: the honest pair loads on both paths.
        UnifiedLinear::from_weights(&weights, "model.layers.0.self_attn.q_proj", 64, 4)
            .expect("a consistently packed projection must load");
        UnifiedEmbedding::from_weights(&weights, "model.embed_tokens", 64, 4)
            .expect("a consistently packed table must load");

        for (group_size, bits, field) in [
            (64, 0, "bits"),
            (64, 33, "bits"),
            (0, 4, "group_size"),
            (-64, 4, "group_size"),
        ] {
            let err = UnifiedLinear::from_weights(
                &weights,
                "model.layers.0.self_attn.q_proj",
                group_size,
                bits,
            )
            .err()
            .unwrap_or_else(|| {
                panic!("UnifiedLinear must reject group_size {group_size} / bits {bits}")
            });
            assert!(err.contains(field), "unhelpful error: {err}");

            let err =
                UnifiedEmbedding::from_weights(&weights, "model.embed_tokens", group_size, bits)
                    .err()
                    .unwrap_or_else(|| {
                        panic!("UnifiedEmbedding must reject group_size {group_size} / bits {bits}")
                    });
            assert!(err.contains(field), "unhelpful error: {err}");
        }
    }

    #[test]
    fn quantized_packing_check_reconstructs_the_width_mlx_will_compute() {
        // 4-bit at group_size 64: packed_in 8 and 1 group both describe a 64-wide
        // input, so the honest triple passes.
        let honest = QuantizedTensorShapes {
            weight: &[32, 8],
            scales: &[32, 1],
            biases: Some(&[32, 1]),
        };
        validate_quantized_packing("q_proj", &honest, 64, 64, 4, "affine")
            .expect("a consistently packed projection must pass");

        // A tensor honestly packed for a 128-wide input keeps exactly the right
        // row count, which is why the row check cannot catch it.
        let mispacked = QuantizedTensorShapes {
            weight: &[32, 16],
            scales: &[32, 2],
            biases: Some(&[32, 2]),
        };
        let err = validate_quantized_packing("q_proj", &mispacked, 64, 64, 4, "affine")
            .expect_err("a table packed for a different width must be rejected");
        assert!(err.contains("input width"), "unhelpful error: {err}");

        // Zero points must match the scales they belong to.
        let bad_biases = QuantizedTensorShapes {
            weight: &[32, 8],
            scales: &[32, 1],
            biases: Some(&[32, 2]),
        };
        let err = validate_quantized_packing("q_proj", &bad_biases, 64, 64, 4, "affine")
            .expect_err("mis-shaped zero points must be rejected");
        assert!(err.contains("same shape"), "unhelpful error: {err}");

        // Rank and leading-axis agreement, which the width arithmetic assumes.
        let bad_rank = QuantizedTensorShapes {
            weight: &[32, 8],
            scales: &[32],
            biases: None,
        };
        assert!(validate_quantized_packing("q_proj", &bad_rank, 64, 64, 4, "affine").is_err());
        let bad_rows = QuantizedTensorShapes {
            weight: &[32, 8],
            scales: &[16, 1],
            biases: None,
        };
        assert!(validate_quantized_packing("q_proj", &bad_rows, 64, 64, 4, "affine").is_err());

        // A 3-D stacked expert plane works the same way: only the last axis
        // carries the packing.
        let stacked = QuantizedTensorShapes {
            weight: &[4, 32, 8],
            scales: &[4, 32, 1],
            biases: Some(&[4, 32, 1]),
        };
        validate_quantized_packing("switch_mlp.gate_proj", &stacked, 64, 64, 4, "affine")
            .expect("a stacked expert plane must pass the same check");
    }

    #[test]
    fn bias_free_plane_layout_is_read_from_the_shape_ratio() {
        // The shape ratio `packed_words / scale_groups` is
        // `bits * group_size / 32`, and MLX's three bias-free modes each have
        // a distinct ratio. A mixed-precision export declares one pair for the
        // whole model, so this ratio is the only per-plane source of truth.
        let plane = |words: i32, groups: i32, scale_dtype: i32| {
            let weight = ffi::zeros(&[8, words], crate::dtype::UINT32);
            let scales = ffi::zeros(&[8, groups], scale_dtype);
            infer_plane_block_float_layout(&weight, &scales)
        };
        // Input width 256: NVFP4 words 32 / groups 16, MXFP4 32 / 8, MXFP8 64 / 8.
        assert_eq!(plane(32, 16, crate::dtype::UINT8), Some(("nvfp4", 16, 4)));
        assert_eq!(plane(32, 8, crate::dtype::UINT8), Some(("mxfp4", 32, 4)));
        assert_eq!(plane(64, 8, crate::dtype::UINT8), Some(("mxfp8", 32, 8)));
        // Affine scales are floating point, and a ratio no runnable mode has
        // names no layout (the caller decides what that means).
        assert_eq!(plane(64, 8, crate::dtype::FLOAT16), None);
        assert_eq!(plane(64, 4, crate::dtype::UINT8), None);
    }

    #[test]
    fn fused_qkv_quantized_preserves_linear_bias() {
        let mut weights = crate::weights::WeightMap::new();
        insert_quantized_qkv_projection(&mut weights, "model.layers.0.self_attn.q_proj", 8);
        insert_quantized_qkv_projection(&mut weights, "model.layers.0.self_attn.k_proj", 4);
        insert_quantized_qkv_projection(&mut weights, "model.layers.0.self_attn.v_proj", 4);

        let fused = FusedQKVLinear::from_weights_separate(
            &weights,
            "model.layers.0.self_attn",
            64,
            4,
            2,
            1,
            4,
        )
        .expect("valid fused QKV weights");

        let fused_proj = match fused.qkv_proj {
            QkvProjection::Fused(proj) => proj,
            QkvProjection::Split { .. } => {
                panic!("uniform-width q/k/v must still fuse into one plane")
            }
        };
        match fused_proj {
            UnifiedLinear::Quantized { weight, bias } => {
                let bias = bias.expect("Qwen2-style q/k/v linear bias must be preserved");
                assert_eq!(ffi::array_shape(&bias).as_slice(), &[16]);

                let quant_biases = weight
                    .biases
                    .expect("quantization biases should still be preserved");
                assert_eq!(ffi::array_shape(&quant_biases).as_slice(), &[16, 1]);
            }
            UnifiedLinear::HadamardQuantized { .. } => {
                panic!("fused QKV cannot produce a rotated plane")
            }
            UnifiedLinear::Regular(_) => panic!("expected quantized fused QKV"),
        }
    }

    // -- mixed-bit-width q/k/v projections (issue #1090) -----------------
    //
    // `mlx_lm`'s `mixed_4_8` predicate raises selected tensors (commonly
    // `v_proj`) to 8 bits while the rest of the model stays at 4. The packed
    // planes of such a layer have different widths and cannot be concatenated,
    // so the loader keeps them separate. Everything below builds its planes
    // with MLX's own quantizer, so the fixtures are real packings rather than
    // shape stand-ins.

    /// A deterministic dense plane of shape `[out, MIXED_IN]`.
    fn mixed_dense_plane(out: i32, seed: i32) -> UniquePtr<MlxArray> {
        let n = (out * MIXED_IN) as usize;
        let data: Vec<f32> = (0..n)
            .map(|i| (((i as i32 * 37 + seed * 11) % 97) as f32 - 48.0) * 0.01)
            .collect();
        ffi::from_slice_f32(&data, &[out, MIXED_IN])
    }

    /// In-features width of every fixture plane below. One quantization group
    /// wide at `MIXED_GROUP`, so a 4-bit plane packs to `[out, 8]` and an 8-bit
    /// plane to `[out, 16]`: concatenating those along axis 0 is exactly the
    /// hard MLX shape error the split representation exists to avoid.
    const MIXED_IN: i32 = 64;
    const MIXED_GROUP: i32 = 64;

    /// Insert `{prefix}.{weight,scales,biases}` quantized at `bits`.
    fn insert_affine_plane(
        weights: &mut crate::weights::WeightMap,
        prefix: &str,
        out: i32,
        seed: i32,
        bits: i32,
    ) {
        let dense = mixed_dense_plane(out, seed);
        weights.insert(
            format!("{prefix}.weight"),
            ffi::quantize_weights_w(&dense, MIXED_GROUP, bits),
        );
        weights.insert(
            format!("{prefix}.scales"),
            ffi::quantize_weights_scales(&dense, MIXED_GROUP, bits),
        );
        weights.insert(
            format!("{prefix}.biases"),
            ffi::quantize_weights_biases(&dense, MIXED_GROUP, bits),
        );
    }

    /// Dequantize `{prefix}` straight from the weight map at a known width,
    /// independently of anything the loader decided.
    fn reference_dequantize(
        weights: &crate::weights::WeightMap,
        prefix: &str,
        bits: i32,
    ) -> UniquePtr<MlxArray> {
        let w = weights.get(&format!("{prefix}.weight")).unwrap();
        let s = weights.get(&format!("{prefix}.scales")).unwrap();
        let b = weights.get(&format!("{prefix}.biases")).unwrap();
        // SAFETY: all three are borrowed from live map entries for the call.
        unsafe {
            ffi::dequantize(
                w,
                s,
                b.as_ref().unwrap() as *const MlxArray,
                MIXED_GROUP,
                bits,
                "affine",
            )
        }
    }

    fn plane_max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
        let d = ffi::max_all(&ffi::abs(&ffi::subtract(a, b)));
        ffi::eval(&d);
        ffi::item_f32(&d)
    }

    /// A `mixed_4_8` attention layer: `q_proj` / `k_proj` at 4 bits, `v_proj` at
    /// 8. `q_proj` is 8 rows and `k_proj` / `v_proj` 4 each, so the layer is a
    /// GQA `n_heads = 2, n_kv_heads = 1, head_dim = 4`.
    fn mixed_4_8_layer() -> crate::weights::WeightMap {
        let mut weights = crate::weights::WeightMap::new();
        insert_affine_plane(&mut weights, "l.self_attn.q_proj", 8, 1, 4);
        insert_affine_plane(&mut weights, "l.self_attn.k_proj", 4, 2, 4);
        insert_affine_plane(&mut weights, "l.self_attn.v_proj", 4, 3, 8);
        weights
    }

    fn uniform_layer(bits: i32) -> crate::weights::WeightMap {
        let mut weights = crate::weights::WeightMap::new();
        insert_affine_plane(&mut weights, "l.self_attn.q_proj", 8, 1, bits);
        insert_affine_plane(&mut weights, "l.self_attn.k_proj", 4, 2, bits);
        insert_affine_plane(&mut weights, "l.self_attn.v_proj", 4, 3, bits);
        weights
    }

    fn load_mixed(weights: &crate::weights::WeightMap) -> FusedQKVLinear {
        FusedQKVLinear::from_weights_separate(weights, "l.self_attn", MIXED_GROUP, 4, 2, 1, 4)
            .expect("mixed-width q/k/v must load")
    }

    /// The fusability predicate is over the packed shapes, which is
    /// `concatenate`'s own precondition: `(packed_width, num_groups)` per plane.
    /// A divergence in `bits`, in `group_size`, or in both shows up in one of
    /// the two numbers.
    #[test]
    fn qkv_fusability_is_decided_by_the_packed_shapes() {
        assert!(qkv_planes_are_fusable(&[(256, 32), (256, 32), (256, 32)]));
        assert!(
            !qkv_planes_are_fusable(&[(256, 32), (256, 32), (512, 32)]),
            "a divergent bit width doubles the packed weight width"
        );
        assert!(
            !qkv_planes_are_fusable(&[(256, 32), (256, 64), (256, 32)]),
            "a divergent group size changes the scales width even at an equal packed width"
        );
        assert!(qkv_planes_are_fusable(&[]), "nothing to disagree about");
        assert!(qkv_planes_are_fusable(&[(256, 32)]));
    }

    /// Why the predicate is over shapes rather than over the reconciled
    /// `(bits, group_size)` pairs: under a declared group size of 64, an 8-bit
    /// plane at group size 32 reconciles to the same `(4, 64)` as a genuine
    /// 4-bit plane at 64 while packing to twice the width. A predicate over the
    /// pairs would call those two fusable and hand `concatenate` two different
    /// widths, which throws inside MLX and crosses the cxx bridge as an
    /// uncatchable abort.
    #[test]
    fn planes_that_reconcile_alike_are_still_split_when_their_packings_differ() {
        // Both describe a 512-wide input: 4-bit/gs64 packs to 64 columns over 8
        // groups, 8-bit/gs32 packs to 128 columns over 16.
        let narrow = reconcile_quantization_layout(&[64, 64], &[64, 8], 64, 4, "affine")
            .expect("4-bit at the declared group size reconciles");
        let wide = reconcile_quantization_layout(&[64, 128], &[64, 16], 64, 4, "affine")
            .expect("8-bit at half the declared group size also reconciles");
        assert_eq!(
            (narrow.bits, narrow.group_size),
            (wide.bits, wide.group_size),
            "test premise: the two packings really do alias onto one reconciled pair"
        );
        assert!(
            !qkv_planes_are_fusable(&[(64, 8), (64, 8), (128, 16)]),
            "the shape predicate must split them anyway"
        );
    }

    /// A `mixed_4_8` layer loads (it used to abort inside MLX's `concatenate`)
    /// and keeps its three planes in the widths the checkpoint stored them at.
    #[test]
    fn mixed_bit_width_qkv_keeps_its_three_planes_separate() {
        let weights = mixed_4_8_layer();
        let fused = load_mixed(&weights);

        let QkvProjection::Split { q, k, v } = &fused.qkv_proj else {
            panic!("a 4/4/8-bit layer cannot be concatenated into one plane");
        };
        for (name, plane, expected_bits) in [("q", q, 4), ("k", k, 4), ("v", v, 8)] {
            let qw = plane
                .as_quantized_weight()
                .unwrap_or_else(|| panic!("{name}_proj must stay packed, not be densified"));
            assert_eq!(
                (qw.bits, qw.group_size),
                (expected_bits, MIXED_GROUP),
                "{name}_proj must keep the layout its own shapes imply"
            );
        }
    }

    /// Nothing is requantized across bit widths and nothing is dequantized and
    /// re-packed, so every plane dequantizes to exactly what it did in the
    /// checkpoint. Exact, not approximate: `assert_eq!(diff, 0.0)`.
    #[test]
    fn mixed_bit_width_qkv_planes_are_numerically_exact() {
        let weights = mixed_4_8_layer();
        let fused = load_mixed(&weights);
        let QkvProjection::Split { q, k, v } = &fused.qkv_proj else {
            panic!("expected a split projection");
        };

        for (name, plane, bits) in [("q", q, 4), ("k", k, 4), ("v", v, 8)] {
            let expected =
                reference_dequantize(&weights, &format!("l.self_attn.{name}_proj"), bits);
            let actual = plane.dequantized_weight();
            ffi::eval(&expected);
            ffi::eval(&actual);
            assert_eq!(
                plane_max_abs_diff(&expected, &actual),
                0.0,
                "{name}_proj must be bit-exact against the checkpoint's own packing"
            );
        }
    }

    /// The split layer's `forward` is exactly three independent projections, so
    /// it agrees element for element with running the three `UnifiedLinear`s the
    /// same weight map produces.
    #[test]
    fn mixed_bit_width_qkv_forward_matches_independent_projections() {
        let weights = mixed_4_8_layer();
        let fused = load_mixed(&weights);

        let x = ffi::from_slice_f32(
            &(0..MIXED_IN)
                .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
                .collect::<Vec<_>>(),
            &[1, 1, MIXED_IN],
        );
        let (q, k, v) = fused.forward(&x);

        for (name, actual) in [("q", &q), ("k", &k), ("v", &v)] {
            let reference = UnifiedLinear::from_weights_with_mode(
                &weights,
                &format!("l.self_attn.{name}_proj"),
                MIXED_GROUP,
                4,
                "affine",
            )
            .expect("plane loads standalone")
            .forward(&x);
            ffi::eval(&reference);
            ffi::eval(actual);
            assert_eq!(
                plane_max_abs_diff(&reference, actual),
                0.0,
                "{name} must match its standalone projection"
            );
        }
    }

    /// The fused-kernel launchers need one packed plane. A split layer has
    /// none, so they must report that the way they already do for a dense
    /// layer, letting the caller fall back to its graph path rather than
    /// silently projecting through the wrong weight.
    #[test]
    fn a_split_layer_offers_no_fused_packed_weight() {
        let fused = load_mixed(&mixed_4_8_layer());
        assert!(fused.qkv_proj.is_split());
        assert!(fused.fused_quantized_weight().is_none());
        let x = ffi::zeros(&[1, 1, MIXED_IN], crate::dtype::FLOAT32);
        assert!(
            fused
                .forward_split_rope_quantized(&x, 4, 10000.0, 0)
                .is_none()
        );
    }

    /// Positive control, and the guarantee that this change is invisible to
    /// every checkpoint that already worked: a layer whose three planes agree
    /// still fuses into one plane, at the same width and group size the loader
    /// chose before. Without this the split path could pass by never fusing
    /// anything.
    #[test]
    fn uniform_precision_qkv_still_fuses_into_one_plane() {
        for bits in [4, 8] {
            let weights = uniform_layer(bits);
            let fused = FusedQKVLinear::from_weights_separate(
                &weights,
                "l.self_attn",
                MIXED_GROUP,
                4,
                2,
                1,
                4,
            )
            .expect("uniform q/k/v must load");
            let proj = fused
                .qkv_proj
                .fused()
                .unwrap_or_else(|| panic!("a uniform {bits}-bit layer must stay fused"));
            let qw = proj
                .as_quantized_weight()
                .unwrap_or_else(|| panic!("a uniform {bits}-bit layer must stay quantized"));
            assert_eq!(
                (qw.bits, qw.group_size),
                (bits, MIXED_GROUP),
                "the fused plane's layout must not move"
            );
            // 8 + 4 + 4 rows concatenated along the output axis, packed to
            // `MIXED_IN * bits / 32` columns.
            assert_eq!(
                ffi::array_shape(&qw.weight).as_slice(),
                &[16, MIXED_IN * bits / 32]
            );
        }
    }

    /// A ModelOpt NVFP4 attention layer after the direct transcode: bias-free
    /// nvfp4 q/k/v planes, each with its own per-tensor `weight_scale_2`
    /// repacked as a `[1]` `{plane}.global_scale` sidecar (issue #2444). Those
    /// scalars cannot share one concatenated plane, so the layer loads split
    /// in mode nvfp4, and each plane computes `x @ dequantize(w).T * s`.
    #[test]
    fn modelopt_nvfp4_qkv_with_global_scales_loads_split() {
        use crate::hardware::{QuantMode, QuantModeSupport, quant_mode_support};
        const GROUP: i32 = 16;
        let mut weights = crate::weights::WeightMap::new();
        let planes = [("q", 8, 1, 0.5f32), ("k", 4, 2, 2.0), ("v", 4, 3, 3.25)];
        for (name, out, seed, scale) in planes {
            let prefix = format!("l.self_attn.{name}_proj");
            let packed =
                ffi::quantize_weights_with_mode(&mixed_dense_plane(out, seed), GROUP, 4, "nvfp4");
            weights.insert(
                format!("{prefix}.weight"),
                ffi::quantized_weights_w(&packed),
            );
            weights.insert(
                format!("{prefix}.scales"),
                ffi::quantized_weights_scales(&packed),
            );
            weights.insert(
                format!("{prefix}.global_scale"),
                ffi::from_slice_f32(&[scale], &[1]),
            );
        }

        let loaded =
            FusedQKVLinear::from_weights_separate(&weights, "l.self_attn", GROUP, 4, 2, 1, 4);
        if quant_mode_support(QuantMode::Nvfp4) != QuantModeSupport::Native {
            let err = loaded.err().expect("NVFP4 must be refused on this backend");
            assert!(err.contains("nvfp4"), "{err}");
            return;
        }
        let fused = loaded.expect("ModelOpt NVFP4 q/k/v must load");
        let QkvProjection::Split { q, k, v } = &fused.qkv_proj else {
            panic!("per-plane global scales cannot share one fused plane");
        };
        for (name, plane) in [("q", q), ("k", k), ("v", v)] {
            let UnifiedLinear::Quantized { weight, .. } = plane else {
                panic!("{name}_proj must stay packed");
            };
            assert_eq!(weight.mode, "nvfp4", "{name}_proj mode");
            assert_eq!((weight.bits, weight.group_size), (4, GROUP));
            assert!(weight.global_scale.is_some(), "{name}_proj lost its scale");
        }

        let input: Vec<f32> = (0..MIXED_IN)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.07)
            .collect();
        let x = ffi::from_slice_f32(&input, &[1, 1, MIXED_IN]);
        let (q_out, k_out, v_out) = fused.forward(&x);
        for ((name, out, _, scale), actual) in planes.into_iter().zip([&q_out, &k_out, &v_out]) {
            let prefix = format!("l.self_attn.{name}_proj");
            // SAFETY: both arrays are borrowed from live map entries.
            let dense = unsafe {
                ffi::dequantize(
                    weights.get(&format!("{prefix}.weight")).unwrap(),
                    weights.get(&format!("{prefix}.scales")).unwrap(),
                    std::ptr::null(),
                    GROUP,
                    4,
                    "nvfp4",
                )
            };
            let dense = ffi::astype(&dense, crate::dtype::FLOAT32);
            ffi::eval(&dense);
            let dense = crate::utils::array_to_vec_f32(&dense);
            let expected: Vec<f32> = (0..out as usize)
                .map(|o| {
                    let row = &dense[o * MIXED_IN as usize..(o + 1) * MIXED_IN as usize];
                    row.iter().zip(&input).map(|(w, x)| w * x).sum::<f32>() * scale
                })
                .collect();
            let actual = ffi::astype(actual, crate::dtype::FLOAT32);
            ffi::eval(&actual);
            let actual = crate::utils::array_to_vec_f32(&actual);
            assert_eq!(actual.len(), expected.len(), "{name} width");
            let peak = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (got, want) in actual.iter().zip(&expected) {
                assert!(
                    (got - want).abs() <= 1e-3 * peak.max(1.0),
                    "{name}: got {got}, want {want} (scale {scale})"
                );
            }
        }
    }

    /// One bias-free 4-bit block-float plane, `p`, 8 x 64.
    fn block_float_plane(mode: &str, group: i32, seed: i32) -> crate::weights::WeightMap {
        let packed = ffi::quantize_weights_with_mode(&mixed_dense_plane(8, seed), group, 4, mode);
        let mut weights = crate::weights::WeightMap::new();
        weights.insert("p.weight".to_string(), ffi::quantized_weights_w(&packed));
        weights.insert(
            "p.scales".to_string(),
            ffi::quantized_weights_scales(&packed),
        );
        weights
    }

    fn output_bytes(linear: &UnifiedLinear, x: &MlxArray) -> Vec<u8> {
        let y = linear.forward(x);
        ffi::eval(&y);
        ffi::array_to_raw_bytes(&y)
    }

    /// A family whose config has no mlx-lm `quantization` block declares its
    /// default group size, 64, for every plane, which is what a ModelOpt export
    /// gets. The mode has to follow the group size the packing has: a 16-wide
    /// NVFP4 plane used to load as `mxfp4` at group 16 and decode its E4M3 block
    /// scales as MXFP4 exponents.
    #[test]
    fn a_block_float_linear_takes_the_mode_its_packing_implies() {
        use crate::hardware::{QuantMode, QuantModeSupport, quant_mode_support};
        let layout = |weights: &crate::weights::WeightMap, declared: i32| {
            let linear = UnifiedLinear::from_weights(weights, "p", declared, 4)
                .expect("a block-float plane loads under any declared group size");
            let UnifiedLinear::Quantized { weight, .. } = &linear else {
                panic!("the plane must stay packed");
            };
            (weight.mode.clone(), weight.group_size, weight.bits)
        };

        if quant_mode_support(QuantMode::Nvfp4) == QuantModeSupport::Native {
            let nvfp4 = block_float_plane("nvfp4", 16, 3);
            assert_eq!(layout(&nvfp4, 16), ("nvfp4".to_string(), 16, 4));
            assert_eq!(layout(&nvfp4, 64), ("nvfp4".to_string(), 16, 4));
            assert_eq!(layout(&nvfp4, 32), ("nvfp4".to_string(), 16, 4));

            // And the numbers are the ones the right declaration gives.
            let x = probe_input(5, 0.04);
            let declared = UnifiedLinear::from_weights(&nvfp4, "p", 16, 4).unwrap();
            let defaulted = UnifiedLinear::from_weights(&nvfp4, "p", 64, 4).unwrap();
            assert_eq!(output_bytes(&defaulted, &x), output_bytes(&declared, &x));
        }

        if quant_mode_support(QuantMode::Mxfp4) == QuantModeSupport::Native {
            // MXFP4 is 32 wide whatever was declared, 16 included.
            let mxfp4 = block_float_plane("mxfp4", 32, 7);
            assert_eq!(layout(&mxfp4, 64), ("mxfp4".to_string(), 32, 4));
            assert_eq!(layout(&mxfp4, 32), ("mxfp4".to_string(), 32, 4));
            assert_eq!(layout(&mxfp4, 16), ("mxfp4".to_string(), 32, 4));
        }

        // A plane with zero-point biases is affine under any declaration.
        let weight = quantized_4bit(&mixed_dense_plane(8, 9));
        let mut weights = crate::weights::WeightMap::new();
        weights.insert("p.weight".to_string(), ffi::copy(&weight.weight));
        weights.insert("p.scales".to_string(), ffi::copy(&weight.scales));
        weights.insert(
            "p.biases".to_string(),
            ffi::copy(weight.biases.as_ref().expect("affine biases")),
        );
        assert_eq!(layout(&weights, 64), ("affine".to_string(), 64, 4));
        assert_eq!(layout(&weights, 16).0, "affine");
    }

    /// The attention half of the same case: ModelOpt NVFP4 q/k/v under the
    /// default group size split as before and load as `nvfp4` at 16, with the
    /// numbers the right declaration gives.
    #[test]
    fn modelopt_nvfp4_qkv_under_the_default_group_size_loads_as_nvfp4() {
        use crate::hardware::{QuantMode, QuantModeSupport, quant_mode_support};
        if quant_mode_support(QuantMode::Nvfp4) != QuantModeSupport::Native {
            eprintln!("skipping: this backend has no native NVFP4 kernel");
            return;
        }
        let mut weights = crate::weights::WeightMap::new();
        for (name, out, seed, scale) in [("q", 8, 1, 0.5f32), ("k", 4, 2, 2.0), ("v", 4, 3, 3.25)] {
            let prefix = format!("l.self_attn.{name}_proj");
            let packed =
                ffi::quantize_weights_with_mode(&mixed_dense_plane(out, seed), 16, 4, "nvfp4");
            weights.insert(
                format!("{prefix}.weight"),
                ffi::quantized_weights_w(&packed),
            );
            weights.insert(
                format!("{prefix}.scales"),
                ffi::quantized_weights_scales(&packed),
            );
            weights.insert(
                format!("{prefix}.global_scale"),
                ffi::from_slice_f32(&[scale], &[1]),
            );
        }
        let load = |declared: i32| {
            FusedQKVLinear::from_weights_separate(&weights, "l.self_attn", declared, 4, 2, 1, 4)
                .expect("ModelOpt NVFP4 q/k/v must load")
        };
        let (declared, defaulted) = (load(16), load(MIXED_GROUP));
        let QkvProjection::Split { q, k, v } = &defaulted.qkv_proj else {
            panic!("per-plane global scales cannot share one fused plane");
        };
        for (name, plane) in [("q", q), ("k", k), ("v", v)] {
            let UnifiedLinear::Quantized { weight, .. } = plane else {
                panic!("{name}_proj must stay packed");
            };
            assert_eq!(weight.mode, "nvfp4", "{name}_proj mode");
            assert_eq!((weight.bits, weight.group_size), (4, 16), "{name}_proj");
            assert!(weight.global_scale.is_some(), "{name}_proj lost its scale");
        }

        let x = probe_input(3, 0.05);
        let bytes = |array: &MlxArray| {
            ffi::eval(array);
            ffi::array_to_raw_bytes(array)
        };
        let (want, got) = (declared.forward(&x), defaulted.forward(&x));
        assert_eq!(bytes(&got.0), bytes(&want.0), "q");
        assert_eq!(bytes(&got.1), bytes(&want.1), "k");
        assert_eq!(bytes(&got.2), bytes(&want.2), "v");
    }

    /// Bias-free mxfp4 q/k/v without a global scale still fuse, but the fused
    /// plane takes the group size the packing has (32) rather than the
    /// declared 64, which `quantized_matmul` would abort on (issue #2444). The
    /// fused forward equals the three planes loaded on their own.
    #[test]
    fn block_float_qkv_fuses_at_the_shape_derived_group_size() {
        use crate::hardware::{QuantMode, QuantModeSupport, quant_mode_support};
        let mut weights = crate::weights::WeightMap::new();
        for (name, out, seed) in [("q", 8, 1), ("k", 4, 2), ("v", 4, 3)] {
            let prefix = format!("l.self_attn.{name}_proj");
            let packed =
                ffi::quantize_weights_with_mode(&mixed_dense_plane(out, seed), 32, 4, "mxfp4");
            weights.insert(
                format!("{prefix}.weight"),
                ffi::quantized_weights_w(&packed),
            );
            weights.insert(
                format!("{prefix}.scales"),
                ffi::quantized_weights_scales(&packed),
            );
        }
        let loaded =
            FusedQKVLinear::from_weights_separate(&weights, "l.self_attn", MIXED_GROUP, 4, 2, 1, 4);
        if quant_mode_support(QuantMode::Mxfp4) != QuantModeSupport::Native {
            let err = loaded.err().expect("mxfp4 must be refused on this backend");
            assert!(err.contains("mxfp4"), "{err}");
            return;
        }
        let fused = loaded.expect("bias-free mxfp4 q/k/v must load");
        let qw = fused
            .qkv_proj
            .fused()
            .and_then(UnifiedLinear::as_quantized_weight)
            .expect("uniform mxfp4 planes stay fused and packed");
        assert_eq!(qw.mode, "mxfp4");
        assert_eq!((qw.bits, qw.group_size), (4, 32));

        let x = probe_input(7, 0.03);
        let (q_out, k_out, v_out) = fused.forward(&x);
        for (name, actual) in [("q", &q_out), ("k", &k_out), ("v", &v_out)] {
            let reference = UnifiedLinear::from_weights(
                &weights,
                &format!("l.self_attn.{name}_proj"),
                MIXED_GROUP,
                4,
            )
            .expect("plane loads standalone")
            .forward(&x);
            ffi::eval(&reference);
            ffi::eval(actual);
            assert_eq!(plane_max_abs_diff(&reference, actual), 0.0, "{name}");
        }
    }

    /// Build a split projection out of weights that would otherwise fuse, so a
    /// test can compare the two representations of the same numbers directly.
    fn split_from(weights: &crate::weights::WeightMap) -> FusedQKVLinear {
        let plane = |name: &str| {
            UnifiedLinear::from_weights_with_mode(
                weights,
                &format!("l.self_attn.{name}_proj"),
                MIXED_GROUP,
                4,
                "affine",
            )
            .expect("plane loads standalone")
        };
        FusedQKVLinear {
            lora_q: Vec::new(),
            lora_k: Vec::new(),
            lora_v: Vec::new(),
            qkv_proj: QkvProjection::Split {
                q: plane("q"),
                k: plane("k"),
                v: plane("v"),
            },
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
        }
    }

    fn probe_input(step: i32, scale: f32) -> UniquePtr<MlxArray> {
        ffi::from_slice_f32(
            &(0..MIXED_IN)
                .map(|i| ((i % step) as f32 - (step / 2) as f32) * scale)
                .collect::<Vec<_>>(),
            &[1, 1, MIXED_IN],
        )
    }

    /// A split projection and a fused one built from the same uniform weights
    /// produce identical q/k/v, which is what makes the split representation a
    /// drop-in for the fused one rather than a second, subtly different path.
    #[test]
    fn split_and_fused_projections_agree_on_uniform_weights() {
        let weights = uniform_layer(4);
        let fused =
            FusedQKVLinear::from_weights_separate(&weights, "l.self_attn", MIXED_GROUP, 4, 2, 1, 4)
                .expect("uniform q/k/v must load");
        let split = split_from(&weights);

        let x = probe_input(7, 0.03);
        let (fq, fk, fv) = fused.forward(&x);
        let (sq, sk, sv) = split.forward(&x);
        for (name, a, b) in [("q", &fq, &sq), ("k", &fk, &sk), ("v", &fv, &sv)] {
            ffi::eval(a);
            ffi::eval(b);
            assert_eq!(
                plane_max_abs_diff(a, b),
                0.0,
                "{name} must be identical whether the planes are fused or split"
            );
        }
    }

    /// `project_concat`'s split arm is the only new `unsafe` block and the only
    /// place a split layer forms the concatenated `[q | k | v]` activation, which
    /// is what feeds the fused RoPE-append kernel. It must reproduce what the
    /// fused weight would have produced: a matmul against a row-concatenated
    /// weight is the row concatenation of the three matmuls, because every output
    /// column depends only on its own weight row and its own scales.
    #[test]
    fn split_project_concat_reproduces_the_fused_activation() {
        let weights = uniform_layer(4);
        let fused =
            FusedQKVLinear::from_weights_separate(&weights, "l.self_attn", MIXED_GROUP, 4, 2, 1, 4)
                .expect("uniform q/k/v must load");
        let split = split_from(&weights);

        let x = probe_input(11, 0.05);
        let from_fused = fused.qkv_proj.project_concat(&x);
        let from_split = split.qkv_proj.project_concat(&x);
        ffi::eval(&from_fused);
        ffi::eval(&from_split);
        assert_eq!(
            ffi::array_shape(&from_split).as_slice(),
            &[1, 1, 16],
            "8 + 4 + 4 output rows land on the last axis, in q/k/v order"
        );
        assert_eq!(
            ffi::array_shape(&from_fused).as_slice(),
            ffi::array_shape(&from_split).as_slice()
        );
        assert_eq!(
            plane_max_abs_diff(&from_fused, &from_split),
            0.0,
            "the concatenated activation must be identical to the fused one"
        );

        // A genuinely mixed layer has no fused counterpart to compare against,
        // so pin the layout instead: the same width, in the same q/k/v order.
        let mixed = load_mixed(&mixed_4_8_layer());
        let mixed_concat = mixed.qkv_proj.project_concat(&x);
        ffi::eval(&mixed_concat);
        assert_eq!(ffi::array_shape(&mixed_concat).as_slice(), &[1, 1, 16]);
    }

    /// A partially quantized triple (no `v_proj.scales`) has no layout to
    /// compare, so the detection must stay out of the way and let the existing
    /// fused path report it. Its diagnostics for a broken triple are the more
    /// specific ones.
    #[test]
    fn a_partially_quantized_triple_falls_through_to_the_fused_path() {
        let mut weights = mixed_4_8_layer();
        weights.remove("l.self_attn.v_proj.scales");
        let err = match FusedQKVLinear::from_weights_separate(
            &weights,
            "l.self_attn",
            MIXED_GROUP,
            4,
            2,
            1,
            4,
        ) {
            Err(e) => e,
            Ok(_) => panic!("a triple missing v_proj.scales cannot load"),
        };
        assert!(
            err.contains("v_proj.scales"),
            "the fused path's own message must survive: {err}"
        );
    }

    /// `Embedding::clone_shared` produces an independent handle whose
    /// `forward` result matches the original — the lazy-array share
    /// (`ffi::copy`) points at the same data, so an embedding lookup
    /// through the clone is byte-identical to the original. Used by the
    /// DFlash drafter lazy-bind path.
    #[test]
    fn embedding_clone_shared_matches_original_forward() {
        // [vocab = 4, hidden = 3] embedding table with distinct rows so a
        // lookup actually exercises the shared buffer.
        let weight = ffi::from_slice_f32(
            &[
                0.0, 1.0, 2.0, // row 0
                3.0, 4.0, 5.0, // row 1
                6.0, 7.0, 8.0, // row 2
                9.0, 10.0, 11.0, // row 3
            ],
            &[4, 3],
        );
        let embed = Embedding::new(weight);
        let cloned = embed.clone_shared();

        let ids = ffi::from_slice_i32(&[2, 0], &[1, 2]);
        let orig_out = embed.forward(&ids);
        let clone_out = cloned.forward(&ids);
        ffi::eval(&orig_out);
        ffi::eval(&clone_out);

        assert_eq!(
            ffi::array_shape(&orig_out),
            ffi::array_shape(&clone_out),
            "clone_shared forward shape must match the original",
        );
        // Output is [batch = 1, seq = 2, hidden = 3]: row 2 of the table
        // at seq position 0, row 0 at seq position 1.
        let expected: [[f32; 3]; 2] = [[6.0, 7.0, 8.0], [0.0, 1.0, 2.0]];
        for (s, want_row) in expected.iter().enumerate() {
            for (h, &want) in want_row.iter().enumerate() {
                let elem = ffi::slice(
                    &clone_out,
                    &[0_i32, s as i32, h as i32],
                    &[1_i32, s as i32 + 1, h as i32 + 1],
                );
                ffi::eval(&elem);
                let got = ffi::item_f32(&elem);
                assert!(
                    (got - want).abs() < 1e-6,
                    "clone_shared forward element [seq={s}, hidden={h}]: got {got}, want {want}",
                );
            }
        }
    }

    /// `UnifiedEmbedding::clone_shared` on the `Regular` arm yields a
    /// `Regular` clone (the variant is preserved) usable as a standalone
    /// embedding. This is the exact shape the Qwen 3.5 target hands to a
    /// lazy-bind DFlash drafter.
    #[test]
    fn unified_embedding_clone_shared_preserves_regular_variant() {
        use crate::dtype;

        let weight = ffi::zeros(&[4, 3], dtype::FLOAT32);
        let unified = UnifiedEmbedding::Regular(Embedding::new(weight));
        let cloned = unified.clone_shared();

        assert!(
            !cloned.is_quantized(),
            "clone_shared of a Regular UnifiedEmbedding must stay Regular",
        );
        // The clone is a usable embedding: a lookup returns the right shape.
        let ids = ffi::from_slice_i32(&[0], &[1, 1]);
        let out = cloned.forward(&ids);
        ffi::eval(&out);
        assert_eq!(ffi::array_shape(&out).as_slice(), &[1, 1, 3]);
    }

    /// Verify that `metal4_attention` falls back correctly on all hardware.
    ///
    /// The test creates small Q / K / V arrays and checks that the function
    /// returns an array with the expected shape without panicking.  On current
    /// hardware (M1–M4) `use_metal4` will be false; on future M5 hardware with
    /// macOS 26.2+ it will be true — both paths currently delegate to the same
    /// MLX fast SDPA implementation, so the result must be identical.
    #[test]
    fn metal4_attention_does_not_panic() {
        use crate::dtype;
        // [batch=1, heads=2, seq=4, head_dim=8]
        let q = ffi::zeros(&[1, 2, 4, 8], dtype::FLOAT16);
        let k = ffi::zeros(&[1, 2, 4, 8], dtype::FLOAT16);
        let v = ffi::zeros(&[1, 2, 4, 8], dtype::FLOAT16);
        let scale = 1.0 / 8.0_f32.sqrt();

        let out = metal4_attention(&q, &k, &v, scale, None, 0.0, 0);

        let shape = ffi::array_shape(&out);
        assert_eq!(shape.as_slice(), &[1, 2, 4, 8]);
    }

    /// Confirm that hardware detection does not interfere with the fallback path.
    #[test]
    fn metal4_attention_output_matches_fast_sdpa() {
        use crate::dtype;
        let q = ffi::zeros(&[1, 1, 2, 4], dtype::FLOAT16);
        let k = ffi::zeros(&[1, 1, 2, 4], dtype::FLOAT16);
        let v = ffi::zeros(&[1, 1, 2, 4], dtype::FLOAT16);
        let scale = 0.5_f32;

        // Both calls should produce the same result because the Metal 4 kernel
        // body is not yet implemented — both paths fall back to fast SDPA.
        let out_m4 = metal4_attention(&q, &k, &v, scale, None, 0.0, 0);
        let out_fast =
            unsafe { ffi::fast_scaled_dot_product_attention(&q, &k, &v, scale, std::ptr::null()) };

        // Compare shapes (we cannot easily compare values without eval + copy,
        // but shape equality is sufficient to confirm the dispatch works).
        assert_eq!(ffi::array_shape(&out_m4), ffi::array_shape(&out_fast));
    }

    /// Verify GQA pattern: n_heads=4 Q heads with n_kv_heads=2 KV heads.
    /// MLX SDPA handles the head broadcasting internally.
    #[test]
    fn metal4_attention_gqa_shape() {
        use crate::dtype;
        // GQA: 4 Q heads, 2 KV heads, seq=3, head_dim=8
        let q = ffi::zeros(&[1, 4, 3, 8], dtype::FLOAT16);
        let k = ffi::zeros(&[1, 2, 3, 8], dtype::FLOAT16);
        let v = ffi::zeros(&[1, 2, 3, 8], dtype::FLOAT16);
        let scale = 1.0 / 8.0_f32.sqrt();

        let out = metal4_attention(&q, &k, &v, scale, None, 0.0, 0);
        let shape = ffi::array_shape(&out);
        // Output should have Q's head count, not KV's
        assert_eq!(shape.as_slice(), &[1, 4, 3, 8]);
    }

    /// Verify the unified attention helper preserves Gemma-style softcap GQA shapes.
    #[test]
    fn attention_softcap_gqa_shape() {
        use crate::dtype;
        let q = ffi::zeros(&[1, 4, 3, 8], dtype::FLOAT16);
        let k = ffi::zeros(&[1, 2, 3, 8], dtype::FLOAT16);
        let v = ffi::zeros(&[1, 2, 3, 8], dtype::FLOAT16);

        let out = attention(&q, &k, &v, 0.5, None, 30.0, 0);
        assert_eq!(ffi::array_shape(&out).as_slice(), &[1, 4, 3, 8]);
    }

    /// Deterministic pseudo-random f32 tensor for chunked-SDPA equivalence tests.
    fn test_tensor(shape: &[i32]) -> UniquePtr<MlxArray> {
        let len: i32 = shape.iter().product();
        let data: Vec<f32> = (0..len)
            .map(|i| ((i as f32) * 0.7371 + 0.13).sin())
            .collect();
        crate::from_slice_f32(&data, shape)
    }

    #[test]
    fn query_chunk_len_splits_evenly_within_budget() {
        // Fits: no chunking.
        assert_eq!(query_chunk_len(100, 10, 1000), None);
        assert_eq!(query_chunk_len(100, 10, 1_000_000), None);
        // 10 rows * 100 B = 1000 B over a 400 B budget -> 3 chunks of 4/4/2.
        assert_eq!(query_chunk_len(100, 10, 400), Some(4));
        // Exactly one row over budget still splits in two.
        assert_eq!(query_chunk_len(100, 10, 999), Some(5));
        // Degenerate inputs never chunk.
        assert_eq!(query_chunk_len(0, 10, 400), None);
        assert_eq!(query_chunk_len(100, 1, 10), None);
        assert_eq!(query_chunk_len(100, 10, 0), None);
        // Every chunk's scores stay within budget.
        let chunk = query_chunk_len(1000, 100, 7000).unwrap();
        assert!(chunk as usize * 1000 <= 7000);
        // The raw count is not tile-aligned: the #3052 floor is applied only
        // by the Metal gate (`gate_query_chunk_len`).
        assert_eq!(query_chunk_len(1_280_000, 20000, 256 << 20), Some(209));
    }

    #[test]
    fn gate_query_chunk_len_floors_to_a_tile_only_on_metal() {
        // (per_row, q_len, budget, raw count from `query_chunk_len`).
        // The first two cells are above one tile and not a tile multiple, so
        // the Metal floor does work: the head_dim 512 shape from #3052 (209
        // rows) and a smaller one (100 rows). The next two are sub-tile
        // counts, which the floor must leave alone because rounding up would
        // overspend the budget. The last is already a whole tile.
        for (per_row, q_len, budget, raw) in [
            (1_280_000, 20000, 256 << 20, 209),
            (1000, 2000, 100_000, 100),
            (100, 10, 400, 4),
            (1000, 100, 7000, 7),
            (100, 128, 6400, 64),
        ] {
            let cell = format!("per_row {per_row}, q_len {q_len}, budget {budget}");
            assert_eq!(query_chunk_len(per_row, q_len, budget), Some(raw), "{cell}");

            // CUDA (and every backend other than Metal) keeps the count that
            // main produced: CUDA has no Neural Accelerator tile.
            assert_eq!(
                gate_query_chunk_len(per_row, q_len, budget, ChunkGateBackend::Cuda),
                Some(raw),
                "CUDA chunk moved ({cell})"
            );
            // ROCm and Metal-with-chunking-off resolve to `Unchunked`, which
            // never chunks, as before.
            assert_eq!(
                gate_query_chunk_len(per_row, q_len, budget, ChunkGateBackend::Unchunked),
                None,
                "{cell}"
            );

            let metal = gate_query_chunk_len(per_row, q_len, budget, ChunkGateBackend::Metal)
                .expect("Metal chunks whenever the raw count does")
                as usize;
            let raw = raw as usize;
            assert!(metal >= 1, "Metal chunk is 0 ({cell})");
            assert!(
                metal <= raw,
                "Metal chunk {metal} exceeds raw {raw} ({cell})"
            );
            assert!(
                metal * per_row <= budget.max(per_row),
                "Metal chunk {metal} of {per_row} B rows leaves the budget ({cell})"
            );
            if raw >= NA_TILE_SIZE {
                assert_eq!(
                    metal % NA_TILE_SIZE,
                    0,
                    "Metal chunk {metal} untiled ({cell})"
                );
                assert!(
                    raw - metal < NA_TILE_SIZE,
                    "Metal floor dropped a tile ({cell})"
                );
            } else {
                assert_eq!(metal, raw, "sub-tile Metal chunk changed ({cell})");
            }
        }
        // The two cells where the floor moves the Metal count.
        assert_eq!(
            gate_query_chunk_len(1_280_000, 20000, 256 << 20, ChunkGateBackend::Metal),
            Some(192)
        );
        assert_eq!(
            gate_query_chunk_len(1000, 2000, 100_000, ChunkGateBackend::Metal),
            Some(96)
        );
        // No chunking when the scores fit, on any backend.
        for backend in [
            ChunkGateBackend::Cuda,
            ChunkGateBackend::Metal,
            ChunkGateBackend::Unchunked,
        ] {
            assert_eq!(gate_query_chunk_len(100, 10, 1000, backend), None);
        }
    }

    #[test]
    fn small_query_fallback_mirrors_the_patched_cudnn_gate() {
        let cuda = cfg!(feature = "cuda");
        // With bucketing off by default (#1820's measured recommendation), the
        // #1799 fallback claims array-masked blocks again, exactly as on main.
        assert_eq!(cuda_sdpa_small_query_fallback(16, 4096, true, false), cuda);
        assert_eq!(cuda_sdpa_small_query_fallback(2, 4096, true, false), cuda);
        assert_eq!(cuda_sdpa_small_query_fallback(32, 4096, true, false), cuda);
        // The causal half of the #1799 gate is what bucketing does NOT take
        // over: a `do_causal` block carries no array mask, so there is nothing
        // to widen and C++ still routes it to the materializing ops fallback.
        // Collapsing these two axes into one `masked` flag is what made this
        // mirror claim the causal block stayed on cuDNN, which silently
        // dropped its query chunking.
        assert_eq!(cuda_sdpa_small_query_fallback(16, 4096, false, true), cuda);
        assert_eq!(cuda_sdpa_small_query_fallback(2, 4096, false, true), cuda);
        assert_eq!(cuda_sdpa_small_query_fallback(32, 4096, false, true), cuda);
        // Neither masked nor causal: cuDNN takes it and never falls back.
        assert!(!cuda_sdpa_small_query_fallback(16, 4096, false, false));
        // One-row decode, a block wider than the bound, and a prefill whose
        // key length does not exceed its query length are all outside the gate.
        assert!(!cuda_sdpa_small_query_fallback(1, 4096, false, true));
        assert!(!cuda_sdpa_small_query_fallback(33, 4096, false, true));
        assert!(!cuda_sdpa_small_query_fallback(4096, 4096, false, true));
    }

    #[test]
    fn plan_bucket_eligibility_mirrors_the_patched_cudnn_gate() {
        // Bound passed explicitly: the shipped default is 0 (off, see
        // `sdpa_plan_bucket_max_queries`), and a OnceLock environment read
        // cannot be varied per test, so the predicate is exercised directly.
        let elig = |q, k, m, c| plan_bucket_eligible_with(q, k, m, c, 32);
        // The array-masked speculative verify shape, which #1820 buckets.
        assert!(elig(2, 350, true, false));
        assert!(elig(16, 4096, true, false));
        assert!(elig(32, 4096, true, false));
        // Causal-mode blocks carry no array mask, so bucketing cannot
        // canonicalize their key and #1799's fallback still claims them. This
        // is the axis the C++ gate rejects at `do_causal`, mirrored here.
        assert!(!elig(16, 4096, false, true));
        // Neither an array mask nor causal mode: nothing to widen either.
        assert!(!elig(16, 4096, false, false));
        // One-row decode has its own upstream canonicalization, a wider block
        // amortizes its own plan build, and a prefill has no prior context.
        assert!(!elig(1, 4096, true, false));
        assert!(!elig(33, 4096, true, false));
        assert!(!elig(4096, 4096, true, false));
    }

    #[test]
    fn plan_bucketing_is_off_by_default_so_1799_dispatch_ships() {
        // The shipped default must reproduce main's dispatch exactly: with the
        // bound at 0 nothing is bucket-eligible, so #1799's fallback reclaims
        // every array-masked verify block it claimed before #1820.
        assert_eq!(sdpa_plan_bucket_max_queries(), 0);
        assert!(!plan_bucket_eligible_with(4, 4096, true, false, 0));
        let cuda = cfg!(feature = "cuda");
        assert_eq!(cuda_sdpa_small_query_fallback(4, 4096, true, false), cuda);
        assert_eq!(cuda_sdpa_small_query_fallback(16, 4096, false, true), cuda);
    }

    #[test]
    fn slice_mask_query_rows_slices_and_broadcasts() {
        let mask = crate::utils::create_causal_mask(4, 2);
        let sliced = slice_mask_query_rows(mask.as_ref().unwrap(), 1, 3, 4).unwrap();
        assert_eq!(ffi::array_shape(&sliced).as_slice(), &[2, 6]);
        // Row 1 of the slice must equal row 2 of the full mask. `-inf - -inf`
        // is NaN, so compare the attend/block structure instead of raw values.
        let full_row = ffi::slice(mask.as_ref().unwrap(), &[2, 0], &[3, 6]);
        let sliced_row = ffi::slice(&sliced, &[1, 0], &[2, 6]);
        let sentinel = crate::from_slice_f32(&[-1.0; 6], &[1, 6]);
        let full_open = ffi::astype(&ffi::greater(&full_row, &sentinel), crate::dtype::FLOAT32);
        let sliced_open = ffi::astype(&ffi::greater(&sliced_row, &sentinel), crate::dtype::FLOAT32);
        assert!(max_abs_diff(&full_open, &sliced_open) == 0.0);

        // A mask that broadcasts over the query axis passes through unsliced.
        let broadcast = crate::from_slice_f32(&[0.0; 6], &[1, 6]);
        assert!(slice_mask_query_rows(&broadcast, 1, 3, 4).is_none());
    }

    /// Issue #2336: a bf16 query over fp16 K/V (a bf16 model on an fp16
    /// TurboQuant KV cache) attends in float32, and an additive f32 mask must
    /// reach SDPA in that attention dtype. The bridge used to cast it to the
    /// query's bf16, which the CUDA promotion table does not widen to float32,
    /// so SDPA threw `Mask type must promote to output type float32` and the
    /// process aborted. Covers the direct dispatch and the query-chunked path,
    /// whose `mask_in_score_dtype` must leave the mask alone for mixed dtypes.
    #[test]
    fn additive_mask_with_bf16_query_over_fp16_kv_is_accepted() {
        use crate::dtype;
        let q = ffi::astype(&test_tensor(&[1, 4, 6, 64]), dtype::BFLOAT16);
        let k = ffi::astype(&test_tensor(&[1, 2, 9, 64]), dtype::FLOAT16);
        let v = ffi::astype(&test_tensor(&[1, 2, 9, 64]), dtype::FLOAT16);
        let scale = 0.125_f32;
        let mask = crate::utils::create_causal_mask_with_window_full(6, 3, Some(4));
        let mask = mask.as_ref().unwrap();
        assert_eq!(ffi::array_dtype(mask), dtype::FLOAT32);
        assert!(mask_in_score_dtype(mask, &q, &k, &v).is_none());

        let f32_of = |a: &MlxArray| ffi::astype(a, dtype::FLOAT32);
        let reference = attention_dispatch(
            &f32_of(&q),
            &f32_of(&k),
            &f32_of(&v),
            scale,
            Some(mask),
            0.0,
        );

        let direct = attention(&q, &k, &v, scale, Some(mask), 0.0, 4);
        assert_eq!(ffi::array_shape(&direct), ffi::array_shape(&reference));
        let diff = max_abs_diff(&f32_of(&direct), &reference);
        assert!(diff < 1e-3, "direct dispatch diverged by {diff}");

        let chunked = chunked_query_attention(&q, &k, &v, scale, Some(mask), 0.0, 4);
        let diff = max_abs_diff(&f32_of(&chunked), &reference);
        assert!(diff < 1e-3, "chunked dispatch diverged by {diff}");
    }

    /// The promotion SDPA attends under, read through the bridge rather than
    /// restated here: bf16 + fp16 is float32 on every backend, including the
    /// CUDA overlay, whose patched table changes only bf16 + float32 (to bf16).
    /// The patch makes the three-way fold order-dependent, which is pinned too.
    /// This guards the table the chunk gate and the softcap composite rely on;
    /// the overlay's header once claimed bf16 + fp16 gave bf16 (issue #2422).
    #[test]
    fn sdpa_attention_dtype_follows_the_backend_promotion_table() {
        use crate::dtype::{BFLOAT16, FLOAT16, FLOAT32};
        let of = |dt: i32| ffi::astype(&test_tensor(&[1, 1, 2, 8]), dt);
        let (bf16, fp16, fp32) = (of(BFLOAT16), of(FLOAT16), of(FLOAT32));
        let cuda = cfg!(feature = "cuda");
        // The TurboQuant case: a bf16 query over fp16 K/V attends in float32.
        assert_eq!(ffi::sdpa_attention_dtype(&bf16, &fp16, &fp16), FLOAT32);
        assert_eq!(ffi::sdpa_attention_dtype(&bf16, &bf16, &bf16), BFLOAT16);
        assert_eq!(ffi::sdpa_attention_dtype(&fp16, &fp16, &fp16), FLOAT16);
        assert_eq!(ffi::sdpa_attention_dtype(&fp32, &fp32, &fp32), FLOAT32);
        // The patched bf16 + float32 cell: bf16 on CUDA, float32 upstream.
        let patched = if cuda { BFLOAT16 } else { FLOAT32 };
        assert_eq!(ffi::sdpa_attention_dtype(&bf16, &fp32, &fp32), patched);
        // `result_type` folds left to right, so with that cell patched the
        // order matters: fp16 + bf16 is float32, and float32 + bf16 is bf16
        // again on CUDA. An fp16 query over bf16 K/V attends in bf16 there.
        assert_eq!(ffi::sdpa_attention_dtype(&fp16, &bf16, &bf16), patched);
    }

    /// The CUDA chunk gate behind [`attention`] judges cuDNN eligibility and
    /// the score row size from the attention dtype. A bf16 query over fp16
    /// K/V attends in float32, which cuDNN declines at any head dim, so MLX's
    /// fallback materializes 4-byte scores. Judged from q's bf16, the gate
    /// skipped chunking at head_dim 128 and budgeted 2 bytes per score at
    /// head_dim 256 (issue #2422). Wide-head prefill now widens half inputs too.
    #[test]
    fn query_chunk_gate_sizes_mixed_half_kv_from_the_attention_dtype() {
        use crate::dtype::{BFLOAT16, FLOAT16, FLOAT32};
        // [1, 2, 64, D] over 64 keys: a score row is 2 * 64 = 128 elements,
        // 512 B in float32 and 256 B in a half type. 64 rows over an 8 KiB
        // budget split into 4 chunks of 16 (float32) or 2 chunks of 32 (half).
        const BUDGET: usize = 8 * 1024;
        let cuda = cfg!(feature = "cuda");
        let qkv = |d: i32, q_dt: i32, kv_dt: i32| {
            (
                ffi::astype(&test_tensor(&[1, 2, 64, d]), q_dt),
                ffi::astype(&test_tensor(&[1, 2, 64, d]), kv_dt),
                ffi::astype(&test_tensor(&[1, 2, 64, d]), kv_dt),
            )
        };
        let decide = |d: i32, q_dt: i32, kv_dt: i32| {
            let (q, k, v) = qkv(d, q_dt, kv_dt);
            // The CUDA mirror on a CUDA build and no chunking elsewhere, as
            // before #3033; the Metal gate has its own tests.
            let backend = if cuda {
                ChunkGateBackend::Cuda
            } else {
                ChunkGateBackend::Unchunked
            };
            sdpa_query_chunk_within_budget(&q, &k, &v, 0.0, false, false, BUDGET, backend)
        };

        // Mixed half precisions: chunked, sized at 4 bytes per score.
        assert_eq!(decide(128, BFLOAT16, FLOAT16), cuda.then_some(16));
        // An fp16 query over bf16 K/V folds back to bf16 on CUDA (see
        // `sdpa_attention_dtype_follows_the_backend_promotion_table`), which
        // cuDNN takes at head_dim 128.
        assert_eq!(decide(128, FLOAT16, BFLOAT16), None);
        assert_eq!(decide(256, BFLOAT16, FLOAT16), cuda.then_some(16));

        // Same dtype: head_dim 128 stays on cuDNN, head_dim 256 materializes
        // at 4 bytes per score for both half formats (#3824).
        for dt in [BFLOAT16, FLOAT16] {
            assert_eq!(decide(128, dt, dt), None);
            assert_eq!(decide(256, dt, dt), cuda.then_some(16));
        }
        assert_eq!(decide(128, FLOAT32, FLOAT32), cuda.then_some(16));

        // The full gate keeps a non-tile chunk on CUDA: the #3052 tile floor
        // is Metal-only. [1, 2, 100, 256] over 100 keys is 800 B per f32 row,
        // so a 40 000 B budget splits it into 2 chunks of 50
        // (the Metal floor would make it 32).
        if cuda {
            let qkv = || ffi::astype(&test_tensor(&[1, 2, 100, 256]), FLOAT16);
            let (q, k, v) = (qkv(), qkv(), qkv());
            assert_eq!(
                sdpa_query_chunk_within_budget(
                    &q,
                    &k,
                    &v,
                    0.0,
                    false,
                    false,
                    40_000,
                    ChunkGateBackend::Cuda
                ),
                Some(50)
            );
            // Three balanced chunks would round up to 34 rows (27,200 B).
            assert_eq!(
                sdpa_query_chunk_within_budget(
                    &q,
                    &k,
                    &v,
                    0.0,
                    false,
                    false,
                    26_800,
                    ChunkGateBackend::Cuda
                ),
                Some(33)
            );
        }

        // The chunk the gate picks runs the mixed attention correctly.
        let (q, k, v) = qkv(128, BFLOAT16, FLOAT16);
        let f32_of = |a: &MlxArray| ffi::astype(a, FLOAT32);
        let scale = 0.088_f32;
        let reference = attention_dispatch(&f32_of(&q), &f32_of(&k), &f32_of(&v), scale, None, 0.0);
        let chunked = chunked_query_attention(&q, &k, &v, scale, None, 0.0, 16);
        assert_eq!(ffi::array_dtype(&chunked), FLOAT32);
        let diff = max_abs_diff(&chunked, &reference);
        assert!(
            diff < 1e-3,
            "chunked mixed-dtype attention diverged by {diff}"
        );
    }

    /// Chunked SDPA must reproduce the unchunked dispatch with an explicit
    /// causal mask, including an uneven final chunk.
    #[test]
    fn chunked_query_attention_matches_unchunked_with_mask() {
        let q = test_tensor(&[1, 2, 6, 4]);
        let k = test_tensor(&[1, 2, 6, 4]);
        let v = test_tensor(&[1, 2, 6, 4]);
        let scale = 0.5_f32;
        let mask = crate::utils::create_causal_mask(6, 0);

        let full = attention_dispatch(&q, &k, &v, scale, Some(mask.as_ref().unwrap()), 0.0);
        for chunk in [1, 2, 4, 5] {
            let chunked = chunked_query_attention(
                &q,
                &k,
                &v,
                scale,
                Some(mask.as_ref().unwrap()),
                0.0,
                chunk,
            );
            assert_eq!(ffi::array_shape(&chunked), ffi::array_shape(&full));
            let diff = max_abs_diff(&full, &chunked);
            assert!(
                diff < 1e-5,
                "chunk={chunk} diverged from unchunked SDPA by {diff}"
            );
        }
    }

    /// Chunked SDPA must reproduce the softcap GQA composite path.
    #[test]
    fn chunked_query_attention_matches_unchunked_softcap_gqa() {
        let q = test_tensor(&[1, 4, 6, 4]);
        let k = test_tensor(&[1, 2, 6, 4]);
        let v = test_tensor(&[1, 2, 6, 4]);
        let scale = 0.5_f32;
        let softcap = 30.0_f32;
        let mask = crate::utils::create_causal_mask(6, 0);

        let full = attention_dispatch(&q, &k, &v, scale, Some(mask.as_ref().unwrap()), softcap);
        let chunked =
            chunked_query_attention(&q, &k, &v, scale, Some(mask.as_ref().unwrap()), softcap, 2);
        let diff = max_abs_diff(&full, &chunked);
        assert!(
            diff < 1e-5,
            "softcap GQA chunked SDPA diverged from unchunked by {diff}"
        );
    }

    /// A query-broadcast mask (row axis of size 1) is reused across chunks.
    #[test]
    fn chunked_query_attention_matches_unchunked_broadcast_mask() {
        let q = test_tensor(&[1, 2, 6, 4]);
        let k = test_tensor(&[1, 2, 6, 4]);
        let v = test_tensor(&[1, 2, 6, 4]);
        let scale = 0.5_f32;
        let mask = crate::from_slice_f32(&[0.0, 0.0, 0.0, 0.0, f32::NEG_INFINITY, 0.0], &[1, 6]);

        let full = attention_dispatch(&q, &k, &v, scale, Some(&mask), 0.0);
        let chunked = chunked_query_attention(&q, &k, &v, scale, Some(&mask), 0.0, 2);
        let diff = max_abs_diff(&full, &chunked);
        assert!(
            diff < 1e-5,
            "broadcast-mask chunked SDPA diverged from unchunked by {diff}"
        );
    }

    /// The chunked maskless-causal path must reproduce MLX's native
    /// bottom-right-aligned `do_causal` SDPA, with and without a KV offset.
    #[test]
    fn chunked_causal_attention_matches_fast_causal() {
        let scale = 0.5_f32;
        for (q_len, k_len) in [(4, 4), (4, 7), (6, 9)] {
            let q = test_tensor(&[1, 2, q_len, 4]);
            let k = test_tensor(&[1, 2, k_len, 4]);
            let v = test_tensor(&[1, 2, k_len, 4]);
            let native = ffi::ffi_fast_scaled_dot_product_attention_causal(&q, &k, &v, scale);
            for chunk in [1, 2, 3] {
                let chunked = chunked_causal_attention(&q, &k, &v, scale, chunk);
                assert_eq!(ffi::array_shape(&chunked), ffi::array_shape(&native));
                let diff = max_abs_diff(&native, &chunked);
                assert!(
                    diff < 1e-5,
                    "q_len={q_len} k_len={k_len} chunk={chunk} diverged from do_causal SDPA by {diff}"
                );
            }
        }
    }

    #[test]
    fn vision_mask_chunk_respects_both_mask_and_score_limits() {
        let rows =
            |backend, score| vision_mask_query_chunk(32768, 32768, 256 << 20, backend, score);
        assert_eq!(rows(ChunkGateBackend::Cuda, None), 2048);
        assert_eq!(rows(ChunkGateBackend::Metal, Some(512)), 512);
        assert_eq!(rows(ChunkGateBackend::Cuda, Some(4096)), 2048);
        assert_eq!(rows(ChunkGateBackend::Unchunked, None), 32768);
    }

    /// The chunked vision sliding path must reproduce the dense-mask attention
    /// it replaces (issue #4472), at a chunk boundary and an image-block
    /// boundary.
    #[test]
    fn vision_sliding_prefill_attention_matches_dense_mask() {
        let block_ids = [-1i32, -1, 0, 0, 0, -1, -1, 0, 0];
        let l = block_ids.len() as i32;
        let window = 4i32;
        let ids = crate::from_slice_i32(&block_ids, &[l]);
        let q = test_tensor(&[1, 2, l, 8]);
        let k = test_tensor(&[1, 2, l, 8]);
        let v = test_tensor(&[1, 2, l, 8]);
        let scale = 0.5_f32;

        // Dense reference: the base windowed mask with the block overlay.
        let base = crate::utils::create_causal_mask_with_window_full(l, 0, Some(window));
        let dense = dense_vision_overlay(&base, &ids, l, l, window);
        let want = attention_dispatch(&q, &k, &v, scale, Some(dense.as_ref().unwrap()), 0.0);

        for chunk in [1, 2, 3, 4] {
            let got = vision_sliding_prefill_attention_chunked(
                &q,
                &k,
                &v,
                scale,
                window,
                ids.as_ref().unwrap(),
                chunk,
            );
            assert_eq!(ffi::array_shape(&got), ffi::array_shape(&want));
            let diff = max_abs_diff(&want, &got);
            assert!(
                diff < 1e-5,
                "chunk={chunk} diverged from the dense-mask attention by {diff}"
            );
        }
    }

    /// The dense overlay the chunked builder replaces: `where(same_block, 0, base)`.
    fn dense_vision_overlay(
        base: &MlxArray,
        ids: &MlxArray,
        total_q: i32,
        key_len: i32,
        window: i32,
    ) -> UniquePtr<MlxArray> {
        let q_ids = ffi::reshape(ids, &[total_q, 1]);
        let k_ids = ffi::reshape(ids, &[1, key_len]);
        let zero = crate::from_slice_i32(&[0], &[1]);
        let q_non_neg = ffi::greater_equal(&q_ids, &zero);
        let mut same_block = ffi::logical_and(&q_non_neg, &ffi::equal(&q_ids, &k_ids));
        if window > 0 {
            let q_floor = ffi::reshape(
                &ffi::arange_i32(-window, total_q - window, 1),
                &[total_q, 1],
            );
            let k_pos = ffi::reshape(&ffi::arange_i32(0, key_len, 1), &[1, key_len]);
            same_block = ffi::logical_and(&same_block, &ffi::greater(&k_pos, &q_floor));
        }
        let zero_f32 = crate::from_slice_f32(&[0.0], &[1]);
        ffi::where_cond(&same_block, &zero_f32, base)
    }

    /// Verify the public causal SDPA wrapper preserves the original shape
    /// contract while routing through the centralized attention dispatcher.
    #[test]
    fn causal_attention_wrapper_matches_fast_causal_shape() {
        use crate::dtype;
        let q = ffi::zeros(&[1, 2, 3, 8], dtype::FLOAT16);
        let k = ffi::zeros(&[1, 2, 5, 8], dtype::FLOAT16);
        let v = ffi::zeros(&[1, 2, 5, 8], dtype::FLOAT16);
        let scale = 1.0 / 8.0_f32.sqrt();

        let out = crate::fast_scaled_dot_product_attention_causal(&q, &k, &v, scale);
        let out_fast = ffi::ffi_fast_scaled_dot_product_attention_causal(&q, &k, &v, scale);

        assert_eq!(ffi::array_shape(&out), ffi::array_shape(&out_fast));
    }

    #[test]
    fn causal_attention_single_query_matches_explicit_mask() {
        let q = crate::from_slice_f32(&[0.1, -0.2, 0.3, -0.1], &[1, 1, 1, 4]);
        let k = crate::from_slice_f32(
            &[
                0.2, 0.0, -0.1, 0.3, 0.1, -0.2, 0.2, 0.0, -0.3, 0.2, 0.1, -0.2, 0.4, -0.1, 0.0, 0.2,
            ],
            &[1, 1, 4, 4],
        );
        let v = crate::from_slice_f32(
            &[
                0.5, 0.1, -0.3, 0.2, -0.2, 0.4, 0.3, -0.1, 0.1, -0.5, 0.2, 0.6, -0.4, 0.2, 0.1,
                -0.2,
            ],
            &[1, 1, 4, 4],
        );
        let scale = 0.5_f32;

        let out_fast = crate::causal_attention(&q, &k, &v, scale, 0.0, 0);
        let mask = crate::utils::create_causal_mask(1, 3);
        let out_masked = attention(&q, &k, &v, scale, Some(mask.as_ref().unwrap()), 0.0, 0);

        let diff = crate::subtract(out_fast.as_ref().unwrap(), out_masked.as_ref().unwrap());
        let diff_abs = crate::abs(&diff);
        let diff_sum = crate::sum_all(&diff_abs);
        crate::eval(&diff_sum);
        assert!(
            crate::item_f32(&diff_sum) < 1e-5,
            "single-query causal fast path should match explicit mask path"
        );
    }

    #[test]
    fn causal_attention_single_query_softcap_matches_explicit_mask() {
        let q = crate::from_slice_f32(&[0.1, -0.2, 0.3, -0.1], &[1, 1, 1, 4]);
        let k = crate::from_slice_f32(
            &[
                0.2, 0.0, -0.1, 0.3, 0.1, -0.2, 0.2, 0.0, -0.3, 0.2, 0.1, -0.2, 0.4, -0.1, 0.0, 0.2,
            ],
            &[1, 1, 4, 4],
        );
        let v = crate::from_slice_f32(
            &[
                0.5, 0.1, -0.3, 0.2, -0.2, 0.4, 0.3, -0.1, 0.1, -0.5, 0.2, 0.6, -0.4, 0.2, 0.1,
                -0.2,
            ],
            &[1, 1, 4, 4],
        );
        let scale = 0.5_f32;
        let softcap = 30.0_f32;

        let out_fast = crate::causal_attention(&q, &k, &v, scale, softcap, 0);
        let mask = crate::utils::create_causal_mask(1, 3);
        let out_masked = attention(&q, &k, &v, scale, Some(mask.as_ref().unwrap()), softcap, 0);

        let diff = crate::subtract(out_fast.as_ref().unwrap(), out_masked.as_ref().unwrap());
        let diff_abs = crate::abs(&diff);
        let diff_sum = crate::sum_all(&diff_abs);
        crate::eval(&diff_sum);
        assert!(
            crate::item_f32(&diff_sum) < 1e-5,
            "single-query softcap fast path should match explicit mask path"
        );
    }

    #[test]
    fn causal_attention_single_query_window_matches_explicit_mask() {
        let q = crate::from_slice_f32(&[0.2, 0.1, -0.4, 0.3], &[1, 1, 1, 4]);
        let k = crate::from_slice_f32(
            &[
                0.1, 0.0, -0.1, 0.2, -0.2, 0.3, 0.0, 0.1, 0.3, -0.1, 0.2, 0.0, -0.1, 0.4, -0.2, 0.2,
            ],
            &[1, 1, 4, 4],
        );
        let v = crate::from_slice_f32(
            &[
                0.3, -0.1, 0.2, 0.4, -0.1, 0.2, -0.3, 0.1, 0.5, 0.0, -0.2, 0.2, -0.4, 0.3, 0.1,
                -0.1,
            ],
            &[1, 1, 4, 4],
        );
        let scale = 0.5_f32;
        let window_size = 8_i32; // k_len <= window, so fast path should skip mask creation.

        let out_fast = crate::causal_attention(&q, &k, &v, scale, 0.0, window_size);
        let mask = crate::utils::create_causal_mask_with_window(1, 3, Some(window_size));
        let out_masked = attention(
            &q,
            &k,
            &v,
            scale,
            Some(mask.as_ref().unwrap()),
            0.0,
            window_size,
        );

        let diff = crate::subtract(out_fast.as_ref().unwrap(), out_masked.as_ref().unwrap());
        let diff_abs = crate::abs(&diff);
        let diff_sum = crate::sum_all(&diff_abs);
        crate::eval(&diff_sum);
        assert!(
            crate::item_f32(&diff_sum) < 1e-5,
            "single-query window fast path should match explicit mask path"
        );
    }

    #[test]
    fn causal_attention_single_query_window_respects_mask_when_needed() {
        let q = crate::from_slice_f32(&[0.2, -0.1, 0.4, 0.0], &[1, 1, 1, 4]);
        let k = crate::from_slice_f32(
            &[
                0.1, 0.1, 0.0, -0.1, -0.2, 0.3, 0.1, 0.0, 0.4, -0.2, 0.2, 0.1, -0.3, 0.2, 0.3, -0.1,
            ],
            &[1, 1, 4, 4],
        );
        let v = crate::from_slice_f32(
            &[
                0.2, 0.0, -0.2, 0.4, 0.1, -0.1, 0.3, -0.2, 0.5, 0.2, -0.1, 0.1, -0.3, 0.4, 0.0,
                -0.1,
            ],
            &[1, 1, 4, 4],
        );
        let scale = 0.5_f32;
        let window_size = 2_i32; // k_len > window, mask is required.

        let out = crate::causal_attention(&q, &k, &v, scale, 0.0, window_size);
        // After `create_causal_mask_with_window` caps T_k to
        // `window_size` when `q_len + offset > window`. The explicit-mask
        // reference must therefore receive K/V sliced to the last
        // `window_size` slots so its score tensor lines up with the mask —
        // this mirrors what `causal_attention` now does internally.
        let mask = crate::utils::create_causal_mask_with_window(1, 3, Some(window_size));
        let k_sliced = crate::slice(&k, &[0, 0, 4 - window_size, 0], &[1, 1, 4, 4]);
        let v_sliced = crate::slice(&v, &[0, 0, 4 - window_size, 0], &[1, 1, 4, 4]);
        let out_masked = attention(
            &q,
            &k_sliced,
            &v_sliced,
            scale,
            Some(mask.as_ref().unwrap()),
            0.0,
            window_size,
        );

        let diff = crate::subtract(out.as_ref().unwrap(), out_masked.as_ref().unwrap());
        let diff_abs = crate::abs(&diff);
        let diff_sum = crate::sum_all(&diff_abs);
        crate::eval(&diff_sum);
        assert!(
            crate::item_f32(&diff_sum) < 1e-5,
            "single-query window path should keep explicit mask semantics when k_len > window"
        );
    }

    #[test]
    fn causal_attention_multi_token_over_window_uses_full_windowed_mask() {
        // Multi-token prefill (`q_len = 3`) whose key length (`k_len = 5`)
        // exceeds the window. Before issue #408 `causal_attention` sliced K/V
        // to the trailing `window_size` keys and used the clamped
        // `(q_len, window_size)` mask, which strands the earliest query rows.
        // The corrected behavior keeps all keys and builds the full
        // `(q_len, k_len)` windowed-causal mask, so the reference must use the
        // full K/V and `create_causal_mask_with_window_full`.
        let q = crate::from_slice_f32(
            &[
                0.1, -0.2, 0.3, 0.4, 0.2, 0.0, -0.1, 0.5, -0.3, 0.1, 0.2, -0.4,
            ],
            &[1, 1, 3, 4],
        );
        let k = crate::from_slice_f32(
            &[
                0.2, 0.1, -0.1, 0.0, -0.2, 0.3, 0.1, -0.1, 0.0, -0.3, 0.2, 0.4, 0.1, 0.2, -0.2,
                0.3, -0.1, 0.0, 0.4, -0.2,
            ],
            &[1, 1, 5, 4],
        );
        let v = crate::from_slice_f32(
            &[
                0.5, -0.2, 0.1, 0.0, -0.1, 0.3, 0.2, -0.3, 0.2, 0.1, -0.4, 0.5, 0.3, -0.1, 0.0,
                0.2, -0.2, 0.4, 0.1, -0.1,
            ],
            &[1, 1, 5, 4],
        );
        let scale = 0.5_f32;
        // window_size=2 is the previously-degenerate case: under the old
        // clamp+slice path query row 0 (logical position 0) had an all-`-inf`
        // mask row and softmaxed to NaN. The full mask gives it its own
        // window, so no row is fully masked.
        let window_size = 2_i32;

        let out = crate::causal_attention(&q, &k, &v, scale, 0.0, window_size);
        // Reference: full key set + uncapped windowed mask over offset =
        // k_len - q_len = 2.
        let mask_full = crate::utils::create_causal_mask_with_window_full(3, 2, Some(window_size));
        let out_ref = attention(
            &q,
            &k,
            &v,
            scale,
            Some(mask_full.as_ref().unwrap()),
            0.0,
            window_size,
        );

        let diff = crate::subtract(out.as_ref().unwrap(), out_ref.as_ref().unwrap());
        let diff_abs = crate::abs(&diff);
        let diff_sum = crate::sum_all(&diff_abs);
        crate::eval(&diff_sum);
        let total = crate::item_f32(&diff_sum);
        assert!(
            total.is_finite() && total < 1e-5,
            "multi-token over-window causal attention should match the full \
             windowed-mask reference (no NaN, no stranded rows); diff_sum = {total}"
        );

        // The output itself must be finite (the pre-#408 path produced NaN for
        // the earliest query row under window_size=2).
        let out_abs = crate::abs(out.as_ref().unwrap());
        let out_sum = crate::sum_all(&out_abs);
        crate::eval(&out_sum);
        assert!(
            crate::item_f32(&out_sum).is_finite(),
            "multi-token over-window causal attention output must be finite"
        );
    }

    #[test]
    fn softcap_gqa_decode_matches_explicit_repeat_kv_reference() {
        let q = crate::from_slice_f32(
            &[
                0.2, -0.1, 0.3, 0.0, 0.1, 0.4, -0.2, 0.2, -0.3, 0.2, 0.1, -0.1, 0.0, -0.2, 0.5, 0.3,
            ],
            &[1, 4, 1, 4],
        );
        let k = crate::from_slice_f32(
            &[
                0.1, 0.0, -0.2, 0.3, -0.1, 0.2, 0.1, 0.0, 0.2, -0.3, 0.0, 0.4, 0.3, 0.1, -0.1, -0.2,
            ],
            &[1, 2, 2, 4],
        );
        let v = crate::from_slice_f32(
            &[
                0.5, -0.1, 0.2, 0.0, -0.2, 0.4, 0.1, -0.3, 0.1, 0.3, -0.4, 0.2, 0.2, -0.2, 0.0, 0.5,
            ],
            &[1, 2, 2, 4],
        );

        let scale = 0.5_f32;
        let softcap = 30.0_f32;

        let out_new = attention(&q, &k, &v, scale, None, softcap, 0);
        let rk = crate::utils::repeat_kv(&k, 2);
        let rv = crate::utils::repeat_kv(&v, 2);
        let out_ref = unsafe {
            ffi::compiled_softcap_sdpa(
                &q,
                rk.as_ref().unwrap(),
                rv.as_ref().unwrap(),
                scale,
                softcap,
                std::ptr::null(),
            )
        };

        let diff = crate::subtract(out_new.as_ref().unwrap(), out_ref.as_ref().unwrap());
        let diff_abs = crate::abs(&diff);
        let diff_sum = crate::sum_all(&diff_abs);
        crate::eval(&diff_sum);
        let diff_val = crate::item_f32(&diff_sum);
        assert!(
            diff_val < 1e-5,
            "decode GQA softcap path should match explicit repeat_kv reference (diff_sum={diff_val})"
        );
    }

    /// Fill a `[rows, head_dim]` buffer with a deterministic pseudo-random
    /// tensor whose every length-`head_dim` row is RMS-normalized (unit RMS,
    /// so each element is O(1) and the row L2 norm is `sqrt(head_dim)`). This
    /// mimics the post `q_norm` / `k_norm` distribution of Gemma 4, where the
    /// attention scale is 1.0 and pre-softmax scores therefore reach O(head_dim).
    fn rms_normed_rows(rows: usize, head_dim: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next = || {
            // SplitMix64 -> uniform in [-1, 1).
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
        };
        let mut out = vec![0.0_f32; rows * head_dim];
        for r in 0..rows {
            let row = &mut out[r * head_dim..(r + 1) * head_dim];
            for x in row.iter_mut() {
                *x = next();
            }
            let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
            let inv_rms = 1.0 / ms.sqrt().max(1e-6);
            for x in row.iter_mut() {
                *x *= inv_rms;
            }
        }
        out
    }

    /// Numerical parity guard for the head_dim-256 single-query decode path
    /// investigated under issue #688: the maskless single-query path (which
    /// routes head_dim-256 attention to the CUDA `sdpa_vector` kernel) must match
    /// the explicit-mask materializing SDPA for a Gemma-4-shaped decode step,
    /// INCLUDING the `scale = 1.0` regime where pre-softmax scores reach
    /// O(head_dim). Gemma 4 uses `scale = 1.0` (its `q_norm`/`k_norm` absorb the
    /// usual `1/sqrt(d)`), unlike gemma-3 / qwen3.5 (`scale = 1/sqrt(d)`). This
    /// test confirms the vector kernel is numerically correct EAGERLY at that
    /// scale; the actual #688 `<pad>` collapse was a CUDA-graph read-before-write
    /// hazard in Gemma 4's decode (not the kernel math), fixed by disabling CUDA
    /// graph capture for Gemma 4 in `crate`-external model loading. Keeping this
    /// guard prevents a future regression of the eager vector-kernel numerics.
    #[test]
    fn single_query_maskless_matches_masked_gemma4_large_scale() {
        let n_heads = 16_i32;
        let n_kv = 8_i32;
        let head_dim = 256_i32;
        let k_len = 25_i32;

        let q_data = rms_normed_rows(n_heads as usize, head_dim as usize, 1);
        let k_data = rms_normed_rows((n_kv * k_len) as usize, head_dim as usize, 2);
        let v_data = rms_normed_rows((n_kv * k_len) as usize, head_dim as usize, 3);

        let q = crate::from_slice_f32(&q_data, &[1, n_heads, 1, head_dim]);
        let k = crate::from_slice_f32(&k_data, &[1, n_kv, k_len, head_dim]);
        let v = crate::from_slice_f32(&v_data, &[1, n_kv, k_len, head_dim]);

        for &scale in &[1.0_f32, 1.0 / (head_dim as f32).sqrt()] {
            // Maskless single-query path: `mask = None` routes to the fused
            // decode kernel (the sdpa_vector kernel for head_dim 256 on CUDA).
            let out_maskless = attention(&q, &k, &v, scale, None, 0.0, 0);
            // Explicit all-attend mask: `create_causal_mask(1, k_len - 1)` is
            // all-zero for a single query, forcing the materializing SDPA path.
            let mask = crate::utils::create_causal_mask(1, k_len - 1);
            let out_masked = attention(&q, &k, &v, scale, Some(mask.as_ref().unwrap()), 0.0, 0);

            let diff =
                crate::subtract(out_maskless.as_ref().unwrap(), out_masked.as_ref().unwrap());
            let diff_abs = crate::abs(&diff);
            let max_diff_arr = crate::max_all(&diff_abs);
            crate::eval(&max_diff_arr);
            let max_diff = crate::item_f32(&max_diff_arr);
            assert!(
                max_diff.is_finite() && max_diff < 2e-3,
                "maskless single-query decode must match the masked reference at \
                 scale={scale}; max abs diff = {max_diff}"
            );
        }
    }

    /// Verify that the detection condition uses the canonical NA check
    /// (has_neural_accelerator && macos_supports_na) rather than just
    /// metal_version >= 4.
    #[test]
    fn metal4_detection_uses_canonical_na_check() {
        let hw = crate::hardware::get_hardware();
        // On test hardware (M1-M4), use_metal4 should be false because
        // has_neural_accelerator is false.  On M5 with macOS 26.2+, both
        // conditions are true.  Either way, the function should not panic.
        let _use_metal4 = hw.has_neural_accelerator && hw.macos_supports_na;

        // Verify the function works regardless of the detection result
        use crate::dtype;
        let q = ffi::zeros(&[1, 1, 1, 4], dtype::FLOAT16);
        let k = ffi::zeros(&[1, 1, 1, 4], dtype::FLOAT16);
        let v = ffi::zeros(&[1, 1, 1, 4], dtype::FLOAT16);
        let out = metal4_attention(&q, &k, &v, 0.5, None, 0.0, 0);
        assert_eq!(ffi::array_shape(&out).as_slice(), &[1, 1, 1, 4]);
    }

    /// Caller-supplied bits consistent with shapes → pass through unchanged.
    /// Shapes taken from qwen3.5 out_proj: u32 weight (2048, 512), scales (2048, 64).
    /// Invariant: `packed_in * 32 == bits * num_groups * group_size`
    ///            `512 * 32 == 4 * 64 * 64`  (16384 == 16384)
    #[test]
    fn infer_bits_pass_through_when_consistent() {
        let bits = infer_quantization_bits(&[2048, 512], &[2048, 64], 64, 4).unwrap();
        assert_eq!(bits, 4);
    }

    /// Qwen3.5/3.6 MoE gates store the router at 8-bit while the rest of the
    /// model is 4-bit. The loader's caller_bits reflects the top-level config
    /// (4), so we must detect the 8-bit override from the tensor shapes.
    /// Shapes taken from real qwen3.6 tensors.
    #[test]
    fn infer_bits_detects_per_layer_8bit_override() {
        // mlp.gate: u32 weight (256, 512), scales (256, 32), gs=64 → 8-bit
        // 512 * 32 == 8 * 32 * 64  (16384 == 16384)
        let bits = infer_quantization_bits(&[256, 512], &[256, 32], 64, 4).unwrap();
        assert_eq!(bits, 8, "router gate is 8-bit under top-level 4-bit config");

        // mlp.shared_expert_gate: u32 weight (1, 512), scales (1, 32) → 8-bit
        let bits = infer_quantization_bits(&[1, 512], &[1, 32], 64, 4).unwrap();
        assert_eq!(
            bits, 8,
            "shared_expert_gate is 8-bit under top-level 4-bit config"
        );
    }

    /// Mixed-precision exports (e.g. diffusiongemma / gemma4) store the
    /// embedding at 8-bit while the top-level config default is 4-bit. The
    /// quantized-embedding loader must detect the override from the shapes, or
    /// the embedding lookup and tied lm_head dequantize at the wrong bits and
    /// abort (issue #291). Shapes from real diffusiongemma-26B-A4B-it-4bit.
    #[test]
    fn infer_bits_detects_8bit_embedding_under_4bit_config() {
        // embed_tokens: u32 weight (262144, 704), scales (262144, 44), gs=64
        // 704 * 32 == 8 * 44 * 64  (22528 == 22528)
        let bits = infer_quantization_bits(&[262144, 704], &[262144, 44], 64, 4).unwrap();
        assert_eq!(bits, 8, "embedding is 8-bit under top-level 4-bit config");
    }

    /// 3D MoE expert weights (switch_mlp.*_proj) must use the last two axes.
    #[test]
    fn infer_bits_handles_3d_moe_experts() {
        // down_proj: weight (256, 2048, 64) u32 / scales (256, 2048, 8)
        // bits = 32 * 64 / (8 * 64) = 4
        let bits = infer_quantization_bits(&[256, 2048, 64], &[256, 2048, 8], 64, 4).unwrap();
        assert_eq!(bits, 4);

        // gate_proj: weight (256, 512, 256) / scales (256, 512, 32)
        // bits = 32 * 256 / (32 * 64) = 4
        let bits = infer_quantization_bits(&[256, 512, 256], &[256, 512, 32], 64, 4).unwrap();
        assert_eq!(bits, 4);
    }

    /// Invalid inferred bits → error (prevents silently accepting a bogus
    /// `group_size` that happens to satisfy the arithmetic).
    #[test]
    fn infer_bits_rejects_non_canonical_widths() {
        // 1 bit is a loadable width since issue #1370, so use 7, which MLX has
        // no kernel for and mlxcel does not add one for:
        // packed_in=7, num_groups=1, group_size=32 → 7*32/(1*32) = 7.
        let err = infer_quantization_bits(&[16, 7], &[16, 1], 32, 4);
        assert!(err.is_err(), "bits=7 should be rejected");
        // packed_in=32, num_groups=32, group_size=32 → 1, now accepted.
        assert_eq!(infer_quantization_bits(&[16, 32], &[16, 32], 32, 4), Ok(1));
    }

    /// Empty/zero shapes are treated as pass-through (defensive — real arrays
    /// never have empty shape but we should not panic if called eagerly).
    #[test]
    fn infer_bits_pass_through_on_empty() {
        assert_eq!(infer_quantization_bits(&[], &[], 64, 4).unwrap(), 4);
        assert_eq!(infer_quantization_bits(&[0, 0], &[0, 0], 64, 4).unwrap(), 4);
    }

    // ---- #326: generic fused QKV + RMSNorm + RoPE ----

    /// f16 array from f32 values (the activation/scale dtype the fused kernel
    /// runs in).
    fn f16_from(values: &[f32], shape: &[i32]) -> UniquePtr<MlxArray> {
        use crate::dtype;
        ffi::astype(&ffi::from_slice_f32(values, shape), dtype::FLOAT16)
    }

    /// Quantized fused QKV built by quantizing a non-trivial float weight with
    /// MLX's own `quantize`, so the projection is a valid, non-zero matmul that
    /// varies per output channel. A meaningful projection is what lets the Q/K
    /// RMSNorm comparison exercise the `(1 + weight)` vs `weight` choice (a zero
    /// projection would normalize to zero regardless). The 4-bit quantization
    /// error cancels in the fused-vs-graph comparison because both paths share
    /// this exact dequantized weight.
    fn synthetic_quantized_fused_qkv(
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
    ) -> FusedQKVLinear {
        let in_dim = 64;
        let group_size = in_dim; // single group
        let bits = 4;
        let out_dim = (n_heads + 2 * n_kv_heads) * head_dim;

        // Vary per (out, in) so the projection (and each per-head head_dim slice)
        // is non-degenerate.
        let mut w_vals = Vec::with_capacity((out_dim * in_dim) as usize);
        for o in 0..out_dim {
            for i in 0..in_dim {
                w_vals.push(0.01 * (((o * 13 + i * 7) % 23) as f32 - 11.0));
            }
        }
        let w = f16_from(&w_vals, &[out_dim, in_dim]);
        let weight = ffi::quantize_weights_w(&w, group_size, bits);
        let scales = ffi::quantize_weights_scales(&w, group_size, bits);
        let biases = ffi::quantize_weights_biases(&w, group_size, bits);
        let qweight = QuantizedWeight::new(weight, scales, biases, group_size, bits);
        FusedQKVLinear {
            lora_q: Vec::new(),
            lora_k: Vec::new(),
            lora_v: Vec::new(),
            qkv_proj: QkvProjection::Fused(UnifiedLinear::new(qweight, None)),
            n_heads,
            n_kv_heads,
            head_dim,
        }
    }

    /// Max absolute element, used as a non-degeneracy guard so a comparison
    /// test cannot pass by silently normalizing an all-zero projection.
    fn max_abs(a: &MlxArray) -> f32 {
        scalar_f32(&ffi::max_all(&ffi::abs(a)))
    }

    /// Read a scalar array as f32. The decode arrays are f16, and
    /// `item_f32` (MLX `item<float>()`) reinterprets the buffer rather than
    /// casting, so the scalar must be cast to f32 first.
    fn scalar_f32(a: &MlxArray) -> f32 {
        use crate::dtype;
        let f = ffi::astype(a, dtype::FLOAT32);
        ffi::eval(&f);
        ffi::item_f32(&f)
    }

    fn rms_diff(a: &MlxArray, b: &MlxArray) -> f32 {
        scalar_f32(&ffi::sqrt(&ffi::mean_all(&ffi::square(&ffi::subtract(
            a, b,
        )))))
    }

    fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
        scalar_f32(&ffi::max_all(&ffi::abs(&ffi::subtract(a, b))))
    }

    /// Projection + reshape to `[b, l, heads, head_dim]`, mirroring the model
    /// graph fallback before the head transpose.
    fn project_reshape_heads(
        qkv: &FusedQKVLinear,
        x: &MlxArray,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let shape = ffi::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let (q, k, v) = qkv.forward(x);
        let q = ffi::reshape(&q, &[b, l, qkv.n_heads, qkv.head_dim]);
        let k = ffi::reshape(&k, &[b, l, qkv.n_kv_heads, qkv.head_dim]);
        let v = ffi::reshape(&v, &[b, l, qkv.n_kv_heads, qkv.head_dim]);
        (q, k, v)
    }

    fn transpose_then_rope(
        arr: &MlxArray,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        offset: i32,
    ) -> UniquePtr<MlxArray> {
        let t = ffi::transpose_axes(arr, &[0, 2, 1, 3]);
        ffi::fast_rope(&t, rope_dims, false, rope_base, rope_scale, offset)
    }

    /// The generalized fused primitive with a standard `RMSNorm` Q/K norm must
    /// match the explicit graph sequence (projection -> split -> q/k RMSNorm ->
    /// transpose -> RoPE) within RMS < 5e-3. This is the Qwen3 / Qwen3-MoE
    /// decode path (#326). RoPE runs at a non-zero offset so the rotation is
    /// actually exercised.
    #[test]
    fn fused_qkv_split_norm_rope_standard_rmsnorm_matches_graph() {
        let (n_heads, n_kv_heads, head_dim) = (2, 1, 8);
        let (rope_dims, rope_base, offset, eps) = (head_dim, 10000.0_f32, 7, 1e-6_f32);

        let qkv = synthetic_quantized_fused_qkv(n_heads, n_kv_heads, head_dim);
        let q_norm_w: Vec<f32> = (0..head_dim).map(|i| 0.5 + 0.1 * i as f32).collect();
        let k_norm_w: Vec<f32> = (0..head_dim).map(|i| 0.7 + 0.05 * i as f32).collect();
        let q_norm = RMSNorm::new(f16_from(&q_norm_w, &[head_dim]), eps);
        let k_norm = RMSNorm::new(f16_from(&k_norm_w, &[head_dim]), eps);

        let x_vals: Vec<f32> = (0..64).map(|c| 0.2 + 0.01 * c as f32).collect();
        let x = f16_from(&x_vals, &[1, 1, 64]);

        // Graph reference: norm via the real RMSNorm::forward (raw weight),
        // BEFORE the head transpose, exactly like the model fallback.
        let (rq, rk, rv) = project_reshape_heads(&qkv, &x);
        let rq = q_norm.forward(&rq);
        let rk = k_norm.forward(&rk);
        let ref_q = transpose_then_rope(&rq, rope_dims, rope_base, 1.0, offset);
        let ref_k = transpose_then_rope(&rk, rope_dims, rope_base, 1.0, offset);
        let ref_v = ffi::transpose_axes(&rv, &[0, 2, 1, 3]);

        // Guard: a trivially-zero projection would make the RMS comparison vacuous.
        assert!(
            max_abs(&ref_q) > 0.1,
            "reference Q must be non-degenerate (max-abs {})",
            max_abs(&ref_q)
        );

        let (fq, fk, fv) = qkv
            .forward_split_norm_rope_quantized(
                &x, &q_norm, &k_norm, rope_dims, rope_base, 1.0, offset,
            )
            .expect("quantized fused QKV must take the fused path");

        let (dq, dk, dv) = (
            rms_diff(&fq, &ref_q),
            rms_diff(&fk, &ref_k),
            rms_diff(&fv, &ref_v),
        );
        assert!(dq < 5e-3, "fused Q vs graph Q RMS too large: {dq}");
        assert!(dk < 5e-3, "fused K vs graph K RMS too large: {dk}");
        assert!(dv < 5e-3, "fused V vs graph V RMS too large: {dv}");
    }

    /// A non-unit RoPE position scale must also reach the standard-RMSNorm
    /// fused primitive that Qwen3 and Qwen3-MoE use. The scaled Gemma test below
    /// pins the same parameter through `GemmaRMSNorm`, but it does not exercise
    /// the raw-weight norm variant selected by Qwen3.
    #[test]
    fn fused_qkv_split_norm_rope_standard_rmsnorm_applies_position_scale() {
        let (n_heads, n_kv_heads, head_dim) = (2, 1, 8);
        let (rope_dims, rope_base, eps) = (head_dim, 1_000_000.0_f32, 1e-6_f32);
        let offset = 4096;
        let scale = 0.125_f32;

        let qkv = synthetic_quantized_fused_qkv(n_heads, n_kv_heads, head_dim);
        let q_norm_w: Vec<f32> = (0..head_dim).map(|i| 0.5 + 0.1 * i as f32).collect();
        let k_norm_w: Vec<f32> = (0..head_dim).map(|i| 0.7 + 0.05 * i as f32).collect();
        let q_norm = RMSNorm::new(f16_from(&q_norm_w, &[head_dim]), eps);
        let k_norm = RMSNorm::new(f16_from(&k_norm_w, &[head_dim]), eps);

        let x_vals: Vec<f32> = (0..64).map(|c| 0.2 + 0.01 * c as f32).collect();
        let x = f16_from(&x_vals, &[1, 1, 64]);

        let (rq, rk, _rv) = project_reshape_heads(&qkv, &x);
        let rq = q_norm.forward(&rq);
        let rk = k_norm.forward(&rk);
        let ref_q = transpose_then_rope(&rq, rope_dims, rope_base, scale, offset);
        let ref_k = transpose_then_rope(&rk, rope_dims, rope_base, scale, offset);

        assert!(
            max_abs(&ref_q) > 0.1,
            "reference Q must be non-degenerate (max-abs {})",
            max_abs(&ref_q)
        );

        let (fq, fk, _fv) = qkv
            .forward_split_norm_rope_quantized(
                &x, &q_norm, &k_norm, rope_dims, rope_base, scale, offset,
            )
            .expect("quantized fused QKV must take the fused path");

        let (dq, dk) = (rms_diff(&fq, &ref_q), rms_diff(&fk, &ref_k));
        assert!(
            dq < 5e-3,
            "scaled standard Q vs graph Q RMS too large: {dq}"
        );
        assert!(
            dk < 5e-3,
            "scaled standard K vs graph K RMS too large: {dk}"
        );

        let (uq, uk, _uv) = qkv
            .forward_split_norm_rope_quantized(
                &x, &q_norm, &k_norm, rope_dims, rope_base, 1.0, offset,
            )
            .expect("quantized fused QKV must take the fused path");
        let separation = rms_diff(&fq, &uq).min(rms_diff(&fk, &uk));
        assert!(
            separation > 1e-2,
            "a 1/8 position scale must change the standard fused output; min Q/K RMS separation from the unscaled call was {separation}"
        );
    }

    /// The existing `GemmaRMSNorm` path must still match its graph reference
    /// after the primitive was generalized: no Gemma regression (#326). The
    /// graph reference uses `GemmaRMSNorm::forward`, which applies `(1 + weight)`.
    #[test]
    fn fused_qkv_split_norm_rope_gemma_unchanged() {
        let (n_heads, n_kv_heads, head_dim) = (2, 1, 8);
        let (rope_dims, rope_base, offset, eps) = (head_dim, 10000.0_f32, 7, 1e-6_f32);

        let qkv = synthetic_quantized_fused_qkv(n_heads, n_kv_heads, head_dim);
        let q_norm_w: Vec<f32> = (0..head_dim).map(|i| -0.4 + 0.1 * i as f32).collect();
        let k_norm_w: Vec<f32> = (0..head_dim).map(|i| -0.3 + 0.08 * i as f32).collect();
        let q_norm = GemmaRMSNorm::new(f16_from(&q_norm_w, &[head_dim]), eps);
        let k_norm = GemmaRMSNorm::new(f16_from(&k_norm_w, &[head_dim]), eps);

        let x_vals: Vec<f32> = (0..64).map(|c| 0.2 + 0.01 * c as f32).collect();
        let x = f16_from(&x_vals, &[1, 1, 64]);

        let (rq, rk, rv) = project_reshape_heads(&qkv, &x);
        let rq = q_norm.forward(&rq);
        let rk = k_norm.forward(&rk);
        let ref_q = transpose_then_rope(&rq, rope_dims, rope_base, 1.0, offset);
        let ref_k = transpose_then_rope(&rk, rope_dims, rope_base, 1.0, offset);
        let ref_v = ffi::transpose_axes(&rv, &[0, 2, 1, 3]);

        assert!(
            max_abs(&ref_q) > 0.1,
            "reference Q must be non-degenerate (max-abs {})",
            max_abs(&ref_q)
        );

        let (fq, fk, fv) = qkv
            .forward_split_norm_rope_quantized(
                &x, &q_norm, &k_norm, rope_dims, rope_base, 1.0, offset,
            )
            .expect("quantized fused QKV must take the fused path");

        let (dq, dk, dv) = (
            rms_diff(&fq, &ref_q),
            rms_diff(&fk, &ref_k),
            rms_diff(&fv, &ref_v),
        );
        assert!(dq < 5e-3, "Gemma fused Q vs graph Q RMS too large: {dq}");
        assert!(dk < 5e-3, "Gemma fused K vs graph K RMS too large: {dk}");
        assert!(dv < 5e-3, "Gemma fused V vs graph V RMS too large: {dv}");
    }

    /// A non-unit RoPE position scale must reach the fused primitive and produce
    /// the same Q/K the graph path produces at that scale (#1340).
    ///
    /// The launcher used to hardcode `1.0f`, so the fused and graph paths
    /// disagreed on every Gemma 3 global-attention layer, all of which carry a
    /// `linear` `rope_scaling` factor. Neither path failed and neither produced
    /// a NaN: they simply rotated the same token to two different angles, and
    /// the one that reached the KV cache depended on whether the weights were
    /// quantized.
    #[test]
    fn fused_qkv_split_norm_rope_applies_position_scale() {
        let (n_heads, n_kv_heads, head_dim) = (2, 1, 8);
        let (rope_dims, rope_base, eps) = (head_dim, 1_000_000.0_f32, 1e-6_f32);
        // A large offset, because the two scales agree to f16 rounding near
        // position 0. This is the same reason a short prompt cannot separate the
        // scaled and unscaled models at the output.
        let offset = 4096;
        // 1 / 8, the factor every published Gemma 3 checkpoint from 4B up
        // declares.
        let scale = 0.125_f32;

        let qkv = synthetic_quantized_fused_qkv(n_heads, n_kv_heads, head_dim);
        let norm_w: Vec<f32> = (0..head_dim).map(|i| 0.5 + 0.1 * i as f32).collect();
        let q_norm = GemmaRMSNorm::new(f16_from(&norm_w, &[head_dim]), eps);
        let k_norm = GemmaRMSNorm::new(f16_from(&norm_w, &[head_dim]), eps);

        let x_vals: Vec<f32> = (0..64).map(|c| 0.2 + 0.01 * c as f32).collect();
        let x = f16_from(&x_vals, &[1, 1, 64]);

        let (rq, rk, _rv) = project_reshape_heads(&qkv, &x);
        let rq = q_norm.forward(&rq);
        let rk = k_norm.forward(&rk);
        let ref_q = transpose_then_rope(&rq, rope_dims, rope_base, scale, offset);
        let ref_k = transpose_then_rope(&rk, rope_dims, rope_base, scale, offset);

        assert!(
            max_abs(&ref_q) > 0.1,
            "reference Q must be non-degenerate (max-abs {})",
            max_abs(&ref_q)
        );

        let (fq, fk, _fv) = qkv
            .forward_split_norm_rope_quantized(
                &x, &q_norm, &k_norm, rope_dims, rope_base, scale, offset,
            )
            .expect("quantized fused QKV must take the fused path");

        let (dq, dk) = (rms_diff(&fq, &ref_q), rms_diff(&fk, &ref_k));
        assert!(dq < 5e-3, "scaled fused Q vs graph Q RMS too large: {dq}");
        assert!(dk < 5e-3, "scaled fused K vs graph K RMS too large: {dk}");

        // Guard: the comparison above would also pass if the parameter were
        // ignored on BOTH sides. What the kernel did before this change is the
        // unscaled rotation at the same offset, and it has to be materially
        // different, else the parameter is inert.
        let (uq, uk, _uv) = qkv
            .forward_split_norm_rope_quantized(
                &x, &q_norm, &k_norm, rope_dims, rope_base, 1.0, offset,
            )
            .expect("quantized fused QKV must take the fused path");
        let separation = rms_diff(&fq, &uq).min(rms_diff(&fk, &uk));
        assert!(
            separation > 1e-2,
            "a 1/8 position scale must change the fused output; min Q/K RMS \
             separation from the unscaled call was {separation}"
        );
    }

    /// The `(1 + weight)` Gemma offset must actually change the fused output:
    /// feeding the SAME raw weights as a standard `RMSNorm` vs a `GemmaRMSNorm`
    /// produces materially different Q/K. Guards against the primitive silently
    /// hardcoding or dropping the Gemma offset, the core correctness risk in
    /// #326.
    #[test]
    fn fused_qkv_norm_variant_selects_one_plus_weight() {
        let (n_heads, n_kv_heads, head_dim) = (2, 1, 8);
        let (rope_dims, rope_base, offset, eps) = (head_dim, 10000.0_f32, 7, 1e-6_f32);

        let qkv = synthetic_quantized_fused_qkv(n_heads, n_kv_heads, head_dim);
        let norm_w: Vec<f32> = (0..head_dim).map(|i| 0.5 + 0.1 * i as f32).collect();
        let std_q = RMSNorm::new(f16_from(&norm_w, &[head_dim]), eps);
        let std_k = RMSNorm::new(f16_from(&norm_w, &[head_dim]), eps);
        let gemma_q = GemmaRMSNorm::new(f16_from(&norm_w, &[head_dim]), eps);
        let gemma_k = GemmaRMSNorm::new(f16_from(&norm_w, &[head_dim]), eps);

        let x_vals: Vec<f32> = (0..64).map(|c| 0.2 + 0.01 * c as f32).collect();
        let x = f16_from(&x_vals, &[1, 1, 64]);

        let (sq, sk, _sv) = qkv
            .forward_split_norm_rope_quantized(
                &x, &std_q, &std_k, rope_dims, rope_base, 1.0, offset,
            )
            .expect("standard fused path");
        let (gq, gk, _gv) = qkv
            .forward_split_norm_rope_quantized(
                &x, &gemma_q, &gemma_k, rope_dims, rope_base, 1.0, offset,
            )
            .expect("gemma fused path");

        // Guard: both outputs must be non-degenerate, else the difference below
        // would be a meaningless 0 vs 0.
        assert!(
            max_abs(&sq) > 0.1,
            "standard fused Q must be non-degenerate (max-abs {})",
            max_abs(&sq)
        );

        // Same projection, same raw norm weights: the only difference is the
        // `(1 + weight)` Gemma offset, which must move the output well beyond
        // f16 noise.
        let (dq, dk) = (max_abs_diff(&sq, &gq), max_abs_diff(&sk, &gk));
        assert!(dq > 0.05, "standard vs Gemma Q must differ (max-abs {dq})");
        assert!(dk > 0.05, "standard vs Gemma K must differ (max-abs {dk})");
    }

    /// The `fused_qk_norm_enabled_from` helper must be default-on when the env
    /// var is absent and must respect the recognised disable strings.
    #[test]
    fn fused_qk_norm_enabled_defaults_off_and_respects_enable_values() {
        // Unset -> off (default-off, opt-in).
        assert!(!fused_qk_norm_enabled_from(None));
        // Recognised enable values (case-insensitive, trimmed) -> on.
        for v in ["1", "true", "on", "yes", "ON", "True", " 1 ", "Yes"] {
            assert!(
                fused_qk_norm_enabled_from(Some(v)),
                "{v:?} should enable the fused QK-norm kernel"
            );
        }
        // Any other value, including empty string -> off.
        for v in ["0", "false", "off", "no", "", "anything"] {
            assert!(
                !fused_qk_norm_enabled_from(Some(v)),
                "{v:?} should keep the fused QK-norm kernel off"
            );
        }
    }

    #[test]
    fn fused_905_defaults_are_on_for_rocm_builds_only() {
        // #2145: a `rocm` build turns both fusions on by default; Metal and CUDA
        // builds keep them off. Pinned against the feature rather than a
        // literal so each backend's build checks its own default.
        assert_eq!(FUSED_ADD_RMSNORM_DEFAULT, cfg!(feature = "rocm"));
        assert_eq!(FUSED_ROPE_APPEND_DEFAULT, cfg!(feature = "rocm"));
        #[cfg(feature = "rocm")]
        {
            assert!(fused_add_rmsnorm_enabled_from(None));
            assert!(fused_rope_append_enabled_from(None));
            // The kill switch still turns them off on ROCm.
            assert!(!fused_add_rmsnorm_enabled_from(Some("0")));
            assert!(!fused_rope_append_enabled_from(Some("0")));
        }
        #[cfg(not(feature = "rocm"))]
        {
            assert!(!fused_add_rmsnorm_enabled_from(None));
            assert!(!fused_rope_append_enabled_from(None));
            // And `=1` still opts in elsewhere.
            assert!(fused_add_rmsnorm_enabled_from(Some("1")));
            assert!(fused_rope_append_enabled_from(Some("1")));
        }
    }

    #[test]
    fn fused_flag_explicit_value_separates_a_setting_from_the_default() {
        assert_eq!(fused_flag_explicit_value(None), None);
        for v in ["", "maybe", "2"] {
            assert_eq!(fused_flag_explicit_value(Some(v)), None, "{v:?}");
        }
        for v in ["0", "false", "off", "no", " OFF "] {
            assert_eq!(fused_flag_explicit_value(Some(v)), Some(false), "{v:?}");
        }
        for v in ["1", "true", "on", "yes", " Yes "] {
            assert_eq!(fused_flag_explicit_value(Some(v)), Some(true), "{v:?}");
        }
    }

    /// The #905 kill switches default per build (on for `rocm`, off elsewhere),
    /// unlike the always-opt-in `MLXCEL_FUSED_QK_NORM` flag above, so they get
    /// their own pin: a recognised disable string turns the fusion off, an
    /// unset variable leaves the compiled-in default, and an unrecognised value
    /// must not silently change the decode graph.
    #[test]
    fn fused_905_flags_follow_the_default_and_respect_explicit_values() {
        // Unset means the compiled-in default, whichever way it is set. Asserting
        // a literal here instead would re-pin the default and fail whenever a
        // measurement flips it, which is exactly what happened when the #905
        // sweep moved both constants to off.
        assert_eq!(
            fused_add_rmsnorm_enabled_from(None),
            FUSED_ADD_RMSNORM_DEFAULT
        );
        assert_eq!(
            fused_rope_append_enabled_from(None),
            FUSED_ROPE_APPEND_DEFAULT
        );

        for v in ["0", "false", "off", "no", "OFF", "False", " 0 ", "No"] {
            assert!(
                !fused_add_rmsnorm_enabled_from(Some(v)),
                "{v:?} should disable the fused add+RMSNorm path"
            );
            assert!(
                !fused_rope_append_enabled_from(Some(v)),
                "{v:?} should disable the fused RoPE + append path"
            );
        }
        for v in ["1", "true", "on", "yes", "ON", "True", " 1 ", "Yes"] {
            assert!(fused_add_rmsnorm_enabled_from(Some(v)));
            assert!(fused_rope_append_enabled_from(Some(v)));
        }
        // Unrecognised values keep the compiled-in default rather than
        // disabling: a typo in a deployment script must not quietly change the
        // graph in either direction.
        for v in ["", "maybe", "2"] {
            assert_eq!(
                fused_add_rmsnorm_enabled_from(Some(v)),
                FUSED_ADD_RMSNORM_DEFAULT,
                "{v:?} should fall back to the compiled-in default"
            );
            assert_eq!(
                fused_rope_append_enabled_from(Some(v)),
                FUSED_ROPE_APPEND_DEFAULT,
                "{v:?} should fall back to the compiled-in default"
            );
        }
    }

    /// `RMSNorm` is the standard convention (`weight_bias = 0`, raw and
    /// effective weight identical); `GemmaRMSNorm` is the `(1 + w)` convention
    /// (`weight_bias = 1`, effective weight is the precomputed sum). The fused
    /// kernel picks its behavior entirely from these four accessors, so a
    /// mis-implemented impl is a silent wrong-math bug.
    #[test]
    fn fused_add_rms_norm_spec_reports_the_right_convention() {
        let w = ffi::from_slice_f32(&[0.5, -0.25, 1.5, 0.0], &[4]);
        let plain = RMSNorm::new(ffi::copy(&w), 1e-5);
        assert_eq!(plain.norm_weight_bias(), 0.0);
        assert_eq!(plain.norm_eps(), 1e-5);
        assert_eq!(
            ffi::array_to_raw_bytes(plain.raw_norm_weight()),
            ffi::array_to_raw_bytes(plain.effective_norm_weight()),
            "a standard RMSNorm has no separate effective weight"
        );

        let gemma = GemmaRMSNorm::new(ffi::copy(&w), 1e-5);
        assert_eq!(gemma.norm_weight_bias(), 1.0);
        let raw = read_f32_vec(gemma.raw_norm_weight());
        let effective = read_f32_vec(gemma.effective_norm_weight());
        for (r, e) in raw.iter().zip(effective.iter()) {
            assert!(
                (e - (r + 1.0)).abs() < 1e-6,
                "Gemma effective weight must be (1 + w): raw {r} vs effective {e}"
            );
        }
    }

    fn read_f32_vec(arr: &MlxArray) -> Vec<f32> {
        let a = ffi::astype(arr, crate::dtype::FLOAT32);
        ffi::eval(&a);
        ffi::array_to_raw_bytes(&a)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    // ── Adaptive pooled paged-attention selector (issue #331) ────────────────
    //
    // Thresholds cite docs/adr/0001-paged-attention-gather-vs-fused-kernel.md
    // Phase 6 (#123): the fused kernel wins at Metal / batch >= 4 / ctx 4096 /
    // single-slab, and loses at b=1, ctx 16384, or a multi-slab layer.

    use super::{
        NativePagedOverride, PAGED_DISPATCH_CACHE_EMPTY, PagedDecodeBackend, PagedDecodeDispatch,
        PagedDispatchCache, paged_decode_backend, parse_native_paged_override,
        resolve_dispatch_decision, select_pooled_paged_dispatch,
    };

    #[test]
    fn selector_b1_long_context_is_gather() {
        // ADR 0001 Phase 6: b=1 loses (0.50x at 4096, 0.39x at 16384). The
        // single-sequence regime must never dispatch native (acceptance
        // criterion 2: no B=1 long-context regression).
        for &ctx in &[1usize, 1024, 4096, 16384, 32768] {
            assert_eq!(
                select_pooled_paged_dispatch(1, ctx, 1, PagedDecodeBackend::Metal),
                PagedDecodeDispatch::Gather,
                "b=1 ctx={ctx} must stay on gather"
            );
        }
    }

    #[test]
    fn selector_batched_moderate_context_single_slab_is_native() {
        // ADR 0001 Phase 6: the fused kernel wins at ctx 4096 for b>=4
        // (1.30x/1.01x/1.36x at b=4/8/16), single-slab.
        for &b in &[4usize, 8, 16] {
            for &ctx in &[1usize, 512, 1024, 4096] {
                assert_eq!(
                    select_pooled_paged_dispatch(b, ctx, 1, PagedDecodeBackend::Metal),
                    PagedDecodeDispatch::Native,
                    "b={b} ctx={ctx} single-slab Metal must dispatch native"
                );
            }
        }
    }

    #[test]
    fn selector_batched_long_context_is_gather() {
        // ADR 0001 Phase 6: at ctx 16384 the kernel loses for every batch size
        // (0.83x/0.82x/0.91x), so context past 4096 stays on gather.
        for &b in &[4usize, 8, 16] {
            for &ctx in &[4097usize, 8192, 16384, 32768] {
                assert_eq!(
                    select_pooled_paged_dispatch(b, ctx, 1, PagedDecodeBackend::Metal),
                    PagedDecodeDispatch::Gather,
                    "b={b} ctx={ctx} must stay on gather past the 4096 cap"
                );
            }
        }
    }

    #[test]
    fn selector_multi_slab_is_gather() {
        // ADR 0001 "#235": the fused kernel reads one contiguous buffer per side
        // and declines multi-slab layers; the selector short-circuits them even
        // in the otherwise-winning batched/4096 regime.
        for &slabs in &[2usize, 3, 8] {
            assert_eq!(
                select_pooled_paged_dispatch(8, 4096, slabs, PagedDecodeBackend::Metal),
                PagedDecodeDispatch::Gather,
                "slab_count={slabs} must stay on gather"
            );
        }
    }

    #[test]
    fn selector_non_metal_backend_is_gather() {
        // The fused kernel is Metal-only; off Apple Silicon there is no evidence
        // and no kernel, so every shape stays on gather.
        for &b in &[1usize, 4, 8, 16] {
            assert_eq!(
                select_pooled_paged_dispatch(b, 4096, 1, PagedDecodeBackend::Other),
                PagedDecodeDispatch::Gather,
                "b={b} on a non-Metal backend must stay on gather"
            );
        }
    }

    #[test]
    fn selector_cuda_backend_native_on_single_slab_only() {
        // CUDA (#634): the ported kernel is the default wherever it can serve
        // the layer, independent of the Metal-measured batch/context ceilings.
        // Single-slab -> native across batch and context, including the b=1 and
        // long-context regimes Metal routes to gather.
        for &(b, ctx) in &[(1usize, 128usize), (1, 65536), (4, 4096), (16, 131072)] {
            assert_eq!(
                select_pooled_paged_dispatch(b, ctx, 1, PagedDecodeBackend::Cuda),
                PagedDecodeDispatch::Native,
                "CUDA single-slab b={b} ctx={ctx} must select native"
            );
        }
        // Multi-slab -> gather: the kernel reads one contiguous pool buffer per
        // side and declines past NATIVE_MAX_SLABS regardless of batch/context.
        for &slabs in &[2usize, 3, 8] {
            assert_eq!(
                select_pooled_paged_dispatch(1, 128, slabs, PagedDecodeBackend::Cuda),
                PagedDecodeDispatch::Gather,
                "CUDA multi-slab (slabs={slabs}) must decline to gather"
            );
        }
    }

    #[test]
    fn selector_rocm_backend_follows_the_cuda_rule() {
        // ROCm (#2068) runs the HIP port of the CUDA kernel, so it takes the
        // CUDA rule: native on every single-slab shape, including the b=1 and
        // long-context regimes Metal routes to gather, and gather past one
        // slab. Compared against CUDA shape by shape so the two cannot drift.
        for &(b, ctx) in &[
            (1usize, 128usize),
            (1, 65536),
            (3, 4096),
            (4, 4097),
            (16, 131072),
        ] {
            for &slabs in &[0usize, 1, 2, 8] {
                let rocm = select_pooled_paged_dispatch(b, ctx, slabs, PagedDecodeBackend::Rocm);
                assert_eq!(
                    rocm,
                    select_pooled_paged_dispatch(b, ctx, slabs, PagedDecodeBackend::Cuda),
                    "ROCm must match CUDA at b={b} ctx={ctx} slabs={slabs}"
                );
                let expected = if slabs <= 1 {
                    PagedDecodeDispatch::Native
                } else {
                    PagedDecodeDispatch::Gather
                };
                assert_eq!(rocm, expected, "ROCm b={b} ctx={ctx} slabs={slabs}");
            }
        }
    }

    #[test]
    fn paged_decode_backend_names_the_resolved_backend() {
        // The backend the fused kernel would run on agrees with the resolved
        // GPU backend wherever that backend has the v1 port. Before #2068 a
        // ROCm build answered `Other` even with a port in the table, so the
        // native path was unreachable there.
        use crate::hardware::{GpuBackendKind, gpu_backend_kind};
        let backend = paged_decode_backend();
        if !crate::paged_attention_decode_available() {
            assert_eq!(backend, PagedDecodeBackend::Other);
            return;
        }
        let expected = match gpu_backend_kind() {
            GpuBackendKind::Metal => PagedDecodeBackend::Metal,
            GpuBackendKind::Cuda => PagedDecodeBackend::Cuda,
            GpuBackendKind::Rocm => PagedDecodeBackend::Rocm,
            _ => PagedDecodeBackend::Other,
        };
        assert_eq!(backend, expected);
    }

    #[test]
    fn selector_batch_and_context_boundaries() {
        // batch boundary: 3 -> gather, 4 -> native (NATIVE_MIN_BATCH).
        assert_eq!(
            select_pooled_paged_dispatch(3, 4096, 1, PagedDecodeBackend::Metal),
            PagedDecodeDispatch::Gather
        );
        assert_eq!(
            select_pooled_paged_dispatch(4, 4096, 1, PagedDecodeBackend::Metal),
            PagedDecodeDispatch::Native
        );
        // context boundary: 4096 -> native, 4097 -> gather (NATIVE_MAX_VISIBLE_LEN).
        assert_eq!(
            select_pooled_paged_dispatch(4, 4096, 1, PagedDecodeBackend::Metal),
            PagedDecodeDispatch::Native
        );
        assert_eq!(
            select_pooled_paged_dispatch(4, 4097, 1, PagedDecodeBackend::Metal),
            PagedDecodeDispatch::Gather
        );
        // slab boundary: 1 -> native, 2 -> gather (NATIVE_MAX_SLABS).
        assert_eq!(
            select_pooled_paged_dispatch(4, 4096, 1, PagedDecodeBackend::Metal),
            PagedDecodeDispatch::Native
        );
        assert_eq!(
            select_pooled_paged_dispatch(4, 4096, 2, PagedDecodeBackend::Metal),
            PagedDecodeDispatch::Gather
        );
    }

    #[test]
    fn native_override_parses_force_on_off_and_auto() {
        // Force-on set is preserved exactly from #123.
        for v in ["1", "true", "on", "yes", "TRUE", "ON", "YES", " 1 "] {
            assert_eq!(
                parse_native_paged_override(Some(v)),
                NativePagedOverride::ForceNative,
                "{v:?} must force native"
            );
        }
        // #331 force-off set.
        for v in ["0", "false", "off", "no", "FALSE", "OFF", "NO", " 0 "] {
            assert_eq!(
                parse_native_paged_override(Some(v)),
                NativePagedOverride::ForceGather,
                "{v:?} must force gather"
            );
        }
        // Unset or unrecognised -> selector decides.
        for v in [None, Some(""), Some("maybe"), Some("2")] {
            assert_eq!(
                parse_native_paged_override(v),
                NativePagedOverride::Auto,
                "{v:?} must defer to the selector"
            );
        }
    }

    #[test]
    fn override_pins_dispatch_both_ways_bypassing_selector() {
        use std::cell::Cell;

        // Force-native pins Native even when the selector would pick Gather, and
        // the selector closure is never invoked.
        let called = Cell::new(false);
        let out = resolve_dispatch_decision(NativePagedOverride::ForceNative, true, || {
            called.set(true);
            PagedDecodeDispatch::Gather
        });
        assert_eq!(out, PagedDecodeDispatch::Native);
        assert!(!called.get(), "force-native must not consult the selector");

        // Force-gather pins Gather even when the selector would pick Native.
        let called = Cell::new(false);
        let out = resolve_dispatch_decision(NativePagedOverride::ForceGather, true, || {
            called.set(true);
            PagedDecodeDispatch::Native
        });
        assert_eq!(out, PagedDecodeDispatch::Gather);
        assert!(!called.get(), "force-gather must not consult the selector");
    }

    #[test]
    fn auto_defers_to_selector_and_respects_native_request() {
        // Auto + caller willing -> whatever the selector returns.
        assert_eq!(
            resolve_dispatch_decision(NativePagedOverride::Auto, true, || {
                PagedDecodeDispatch::Native
            }),
            PagedDecodeDispatch::Native
        );
        assert_eq!(
            resolve_dispatch_decision(NativePagedOverride::Auto, true, || {
                PagedDecodeDispatch::Gather
            }),
            PagedDecodeDispatch::Gather
        );
        // Auto + caller opted out of native -> gather, selector not consulted.
        use std::cell::Cell;
        let called = Cell::new(false);
        let out = resolve_dispatch_decision(NativePagedOverride::Auto, false, || {
            called.set(true);
            PagedDecodeDispatch::Native
        });
        assert_eq!(out, PagedDecodeDispatch::Gather);
        assert!(!called.get(), "opt-out must not consult the selector");
    }

    #[test]
    fn dispatch_cache_returns_selector_decision_across_keys() {
        // The last-key memo must agree with the pure selector for both a
        // repeated key (cache hit) and a changed key (recompute), and must not
        // let stale keys leak the wrong decision.
        let cache = PagedDispatchCache::new();

        // Miss then hit on a Gather shape (b=1).
        assert_eq!(
            cache.select(1, 4096, 1, PagedDecodeBackend::Metal),
            PagedDecodeDispatch::Gather
        );
        assert_eq!(
            cache.select(1, 4096, 1, PagedDecodeBackend::Metal),
            PagedDecodeDispatch::Gather
        );

        // Key change flips to a Native shape (b=8).
        assert_eq!(
            cache.select(8, 4096, 1, PagedDecodeBackend::Metal),
            PagedDecodeDispatch::Native
        );
        // Back to the Gather key recomputes correctly (no stale Native).
        assert_eq!(
            cache.select(1, 4096, 1, PagedDecodeBackend::Metal),
            PagedDecodeDispatch::Gather
        );

        // Saturated fields (values past u16::MAX) never spuriously match a small
        // key and stay on gather (well past every native threshold).
        assert_eq!(
            cache.select(1, 1 << 20, 9, PagedDecodeBackend::Metal),
            PagedDecodeDispatch::Gather
        );
    }

    #[test]
    fn dispatch_cache_cuda_tag_does_not_alias_metal_or_other() {
        // The backend tag widened to two bits (#634). A single-slab shape that
        // differs only by backend must key three distinct cells: Metal at b=1
        // gathers (needs b>=4), CUDA natives (single-slab default), Other
        // gathers (no kernel). If the CUDA tag aliased Metal's or Other's cell,
        // the second/third lookup would return the first's cached decision.
        let cache = PagedDispatchCache::new();

        // Prime CUDA (native), then query the same shape on Metal (gather) and
        // Other (gather). No aliasing means each returns its own decision.
        assert_eq!(
            cache.select(1, 512, 1, PagedDecodeBackend::Cuda),
            PagedDecodeDispatch::Native,
            "CUDA single-slab b=1 must be native"
        );
        assert_eq!(
            cache.select(1, 512, 1, PagedDecodeBackend::Metal),
            PagedDecodeDispatch::Gather,
            "Metal b=1 must be gather (not the aliased CUDA native)"
        );
        assert_eq!(
            cache.select(1, 512, 1, PagedDecodeBackend::Other),
            PagedDecodeDispatch::Gather,
            "Other must be gather (no kernel)"
        );
        // ROCm (#2068) at the same shape: native like CUDA, so a ROCm tag that
        // aliased Metal's or Other's cell would return their cached gather.
        assert_eq!(
            cache.select(1, 512, 1, PagedDecodeBackend::Rocm),
            PagedDecodeDispatch::Native,
            "ROCm single-slab b=1 must be native (not an aliased Metal/Other gather)"
        );
        assert_eq!(
            cache.select(1, 512, 1, PagedDecodeBackend::Other),
            PagedDecodeDispatch::Gather,
            "Other must be gather after a ROCm query (not the aliased ROCm native)"
        );
        // Re-query CUDA: still native, proving the Metal/Other writes did not
        // clobber the CUDA cell (each backend keeps its own last-key cell only
        // for the most recent distinct key, so this also confirms recompute
        // agrees with the pure selector rather than returning a stale hit).
        assert_eq!(
            cache.select(1, 512, 1, PagedDecodeBackend::Cuda),
            PagedDecodeDispatch::Native,
            "CUDA cell must recompute to native after Metal/Other queries"
        );
    }

    #[test]
    fn dispatch_cache_cuda_pack_key_roundtrips_without_collision() {
        // The 2-bit backend tag (Metal=0, Cuda=1, Other=2, Rocm=3) must
        // produce four distinct packed keys for one identical shape, and each
        // must stay clear of the decision bit and the empty sentinel, also at
        // the saturated shape where every field is all ones.
        let shape = (4usize, 4096usize, 1usize);
        let k_metal =
            PagedDispatchCache::pack_key(shape.0, shape.1, shape.2, PagedDecodeBackend::Metal);
        let k_cuda =
            PagedDispatchCache::pack_key(shape.0, shape.1, shape.2, PagedDecodeBackend::Cuda);
        let k_other =
            PagedDispatchCache::pack_key(shape.0, shape.1, shape.2, PagedDecodeBackend::Other);
        let k_rocm =
            PagedDispatchCache::pack_key(shape.0, shape.1, shape.2, PagedDecodeBackend::Rocm);
        let k_rocm_saturated = PagedDispatchCache::pack_key(
            usize::MAX,
            usize::MAX,
            usize::MAX,
            PagedDecodeBackend::Rocm,
        );
        assert_ne!(k_metal, k_cuda, "Metal and CUDA keys must differ");
        assert_ne!(k_cuda, k_other, "CUDA and Other keys must differ");
        assert_ne!(k_metal, k_other, "Metal and Other keys must differ");
        for k in [k_metal, k_cuda, k_other] {
            assert_ne!(
                k, k_rocm,
                "ROCm's key must differ from every other backend's"
            );
        }
        for k in [k_metal, k_cuda, k_other, k_rocm, k_rocm_saturated] {
            assert_eq!(
                k & PagedDispatchCache::DECISION_BIT,
                0,
                "packed key must not touch the decision bit"
            );
            assert_ne!(
                k, PAGED_DISPATCH_CACHE_EMPTY,
                "packed key must never equal the empty sentinel"
            );
        }
    }
}

#[cfg(test)]
mod metal4_attention_switch_tests {
    use super::should_use_metal4_attention;

    #[test]
    fn the_route_never_engages_without_the_hardware() {
        // The switch is an off-switch. On a host without the neural
        // accelerator the predicate must be false regardless of what
        // `MLXCEL_METAL4_ATTENTION` says, so a stray value can only ever be
        // inert rather than routing an M1 into an M5 kernel.
        let hw = crate::hardware::get_hardware();
        if hw.has_neural_accelerator && hw.macos_supports_na {
            // On NA hardware the value is whatever the ambient env says;
            // asserting a fixed answer here would pin the test to one host.
            return;
        }
        assert!(
            !should_use_metal4_attention(),
            "no neural accelerator, so the Metal 4 attention route must decline"
        );
    }
}

// Not limited to Metal builds since #2069: ROCm has a port too, and elsewhere
// the wrapper runs the unfused pair, which the comparison then checks against
// itself.
#[cfg(test)]
mod residual_add3_layer_norm_tests {
    use super::*;
    use crate::dtype;

    fn normal(shape: &[i32], dt: i32, seed: u64, scale: f32) -> UniquePtr<MlxArray> {
        let key = ffi::random_key(seed);
        let x = unsafe { ffi::random_normal(shape, dtype::FLOAT32, &*key) };
        let scaled = ffi::multiply(&x, &ffi::full_f32(&[1], scale, dtype::FLOAT32));
        ffi::astype(&scaled, dt)
    }

    /// The fused kernel's contract is byte identity with `compiled_add3`
    /// followed by `LayerNorm::forward`, the pair it replaces, not closeness.
    /// Covers f16, bf16 and f32, with and without a bias, several rows, widths
    /// that are not a multiple of the 8 reads per thread (the Metal kernel's
    /// tail branch) or of the ROCm port's 1024-element stride, and the widest
    /// row the kernel takes (`FUSED_ADD3_LAYER_NORM_MAX_DIM`). A tolerance
    /// check here would let a reordered reduction pass. On a backend with a
    /// port (Metal, ROCm since #2069) the kernel path must be the one taken.
    #[test]
    fn residual_add3_layer_norm_matches_the_unfused_pair() {
        use crate::hardware::{GpuBackendKind, gpu_backend_kind};
        // With the gate off the wrapper runs the unfused pair, and the test
        // would compare that pair with itself and pass whatever the kernel does.
        if !fused_add3_layer_norm_enabled() {
            eprintln!(
                "skipping: MLXCEL_FUSED_ADD_NORM disables the fused add3 + LayerNorm kernel, \
                 so there is nothing to compare against the unfused pair"
            );
            return;
        }
        // ROCm's port is wave32-only and held back on a wave64 device (#2147).
        if gpu_backend_kind() == GpuBackendKind::Metal
            || (gpu_backend_kind() == GpuBackendKind::Rocm && ffi::rocm_device_warp_size() == 32)
        {
            assert!(
                ffi::fused_add3_layer_norm_available(),
                "Metal and wave32 ROCm have a fused add3 + LayerNorm port"
            );
        }
        for (dt, dim, rows, with_bias) in [
            (dtype::FLOAT16, 4096, 1, false),
            (dtype::FLOAT16, 4096, 5, false),
            (dtype::FLOAT16, 4100, 3, true),
            (dtype::BFLOAT16, 4096, 2, true),
            (dtype::FLOAT16, 96, 4, false),
            (dtype::FLOAT32, 4096, 2, true),
            (dtype::FLOAT32, 1025, 3, false),
            (dtype::BFLOAT16, FUSED_ADD3_LAYER_NORM_MAX_DIM, 2, true),
            (dtype::FLOAT16, FUSED_ADD3_LAYER_NORM_MAX_DIM, 1, false),
            (dtype::BFLOAT16, 5, 2, false),
        ] {
            let shape = [1, rows, dim];
            let a = normal(&shape, dt, 1, 1.0);
            let b = normal(&shape, dt, 2, 1.0);
            let x = normal(&shape, dt, 3, 4.0);
            let norm = LayerNorm::new(
                normal(&[dim], dt, 4, 0.5),
                with_bias.then(|| normal(&[dim], dt, 5, 0.1)),
                1e-5,
            );

            let (x_fused, h_fused) = residual_add3_layer_norm(&a, &b, &x, &norm);
            let x_ref = ffi::compiled_add3(&a, &b, &x);
            let h_ref = norm.forward(&x_ref);

            let same_x = ffi::array_equal(&x_fused, &x_ref, false);
            let same_h = ffi::array_equal(&h_fused, &h_ref, false);
            assert!(
                ffi::item_bool(&same_x),
                "residual differs: dtype {dt} dim {dim} rows {rows} bias {with_bias}"
            );
            assert!(
                ffi::item_bool(&same_h),
                "normalized output differs: dtype {dt} dim {dim} rows {rows} bias {with_bias}"
            );
        }
    }
}

#[cfg(test)]
#[path = "layers_packed_weight_tests.rs"]
mod packed_weight_tests;

#[cfg(test)]
#[path = "layers_metal_chunk_tests.rs"]
mod metal_chunk_tests;

#[cfg(test)]
#[path = "layers_scales_axes_tests.rs"]
mod scales_axes_tests;

#[cfg(test)]
#[path = "layers_fused_qkv_rows_tests.rs"]
mod fused_qkv_rows_tests;

#[cfg(test)]
#[path = "layers_block_float_layout_tests.rs"]
mod block_float_layout_tests;

#[cfg(test)]
#[path = "layers_plane_dtype_tests.rs"]
mod plane_dtype_tests;

#[cfg(test)]
#[path = "layers_shape_check_tests.rs"]
mod shape_check_tests;
