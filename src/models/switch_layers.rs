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

//! Shared SwitchLinear / SwitchGLU for MoE models
//!
//! Used by: KimiLinear, KimiK3, Raon1Mini, LongcatFlashNgram, DeepSeekV3, DeepSeekV32,
//!          GLM4Moe, GLM4MoeLite, ExaOneMoe, Jamba, Mixtral, Qwen2Moe, Qwen3Moe,
//!          Qwen3VLMoe, PhiMoE, OLMoE, Inkling, etc.
//!
//! SwitchLinear: per-expert 3D matmul (quantized via gather_qmm, regular via gather_mm)
//! SwitchGLU: gated MLP routing through SwitchLinear (SwiGLU by default, SiTU
//!            for Kimi K3 through [`SwitchGluActivation`])
//! group_mask_scores: group-based expert masking for MoE gates with n_group > 1

use std::sync::atomic::{AtomicBool, Ordering};

use mlxcel_core::utils::slice_axis;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

#[path = "switch_layers_materialize.rs"]
mod materialize;
pub(crate) use materialize::{
    build_with_stacked_experts, eval_stacked_planes, expert_key_layer, finish_stack_cache,
    materialize_stacked_plane, stack_experts_in_range, will_stack_experts, with_model_stack_cache,
    with_owned_stack_cache, with_stack_cache,
};

/// Whether the fused single-token decode-MoE kernel (#268) is enabled.
///
/// Default-on as of #282: across the validated MoE set the kernel stays within
/// the documented f16 jitter class, never regresses decode, and gives a
/// measured speedup on both M1 Ultra and M5 (Neural Accelerator) hardware. Set
/// `MLXCEL_FUSED_MOE=0` (also `false`/`off`/`no`, case-insensitive) to force
/// the `gather_qmm` / `SwitchGLU` path; any other value, or leaving it unset,
/// keeps the kernel on.
///
/// **Byte-identical greedy output is NOT a general property, and never was**
/// (#1045). On `qwen3-30b-a3b` it held for the prompt #1045 re-checked (64
/// greedy tokens agreed exactly with the kernel on and off), but not for every
/// prompt: on GB10 (CUDA) at `b8d10fb1` the chat-templated prompt `Explain how
/// a hash map handles collisions.` agrees for 39 generated tokens and then
/// diverges, deterministically on both paths (#1884). It does not hold on
/// Klear, where the two paths pick different but equally coherent
/// continuations. That is checkpoint- and prompt-dependent, not a kernel
/// defect. The
/// `MLXCEL_FUSED_MOE_PARITY_CHECK=1` probe measured 96 decode MoE calls on each
/// checkpoint against an all-f32 dequantize-and-matmul ground truth, and the
/// fused kernel was CLOSER to that truth than `gather_qmm` in 96 of 96 calls on
/// both:
///
/// | checkpoint | fused vs truth | gather_qmm vs truth | fused closer |
/// |---|---|---|---|
/// | Klear-46B-A2.5B (256 experts, top-8) | 1.655e-3 | 1.025e-2 | 96/96, 6.21x |
/// | qwen3-30b-a3b (128 experts, top-8) | 1.650e-3 | 1.022e-2 | 96/96, 6.16x |
///
/// (normalized RMS, median over calls; every rerun was bitwise deterministic)
///
/// So the kernel is the more accurate of the two paths, and the fused-vs-
/// `gather_qmm` disagreement is very nearly `gather_qmm`'s own distance from
/// truth. Whether that difference flips a greedy argmax depends on how
/// knife-edge the checkpoint's routing is, which is why a 256-expert top-8
/// router with a learned shared-expert blend diverges where a 128-expert one
/// does not.
///
/// When reference-diffing a new MoE port against mlx-lm, set
/// `MLXCEL_FUSED_MOE=0` so the comparison is against the path mlx-lm actually
/// mirrors. See `docs/adding-models.md`.
///
/// #886 hardening: the original kernel rounded each per-expert partial to the
/// activation dtype before the K-sum, which blew up to 5-13% relative error
/// on decode steps whose expert outputs nearly cancel and corrupted long
/// gemma-4-26b-a4b greedy runs. The down kernel now emits f32 partials, the
/// K-sum runs in f32, and the result is rounded once at the end; parity vs
/// the all-f32 dense reference is pinned by `fused_moe_parity_tests` in
/// `mlxcel-core`. `MLXCEL_FUSED_MOE_PARITY_CHECK=1` enables a heavy per-call
/// in-situ probe (fused rerun determinism + gather_qmm reference + f32 ground
/// truth) for future corruption triage.
///
/// On CUDA the kernel pair is an `mx.fast.cuda_kernel`, NVRTC-compiled at its
/// first launch, which is the first decode step. Upstream MLX never wrote
/// custom kernels to the disk cache, so every process paid that compile (about
/// 1.2 s on GB10) inside its decode time, and granite-4.0-h read 20% slower at
/// `mlxcel generate -n 256` with the kernel than without it although the
/// kernel is faster per token. The `jit_module.cpp` overlay caches custom
/// kernels since issue #2492; see
/// `docs/benchmark_results/versions/v0.8.0.md#fused-moe-jit-cache-gb10-2026-10-22` before
/// reading a short-run CUDA A/B of this gate as a per-token result.
///
/// This only chooses whether to *attempt* the kernel. Callers still fall back to
/// `gather_qmm` automatically for any config the kernel does not support
/// (non-affine, unsupported bit widths, mismatched gate/up bits, prefill).
///
/// The variable is read once and cached for the process lifetime.
pub fn fused_moe_enabled() -> bool {
    // Cache the launch-time flag, mirroring the `OnceLock` env-gate convention
    // used by other hot-path flags (e.g. gemma4's `mtp_divergent_fix_disabled`).
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| fused_moe_enabled_from(std::env::var("MLXCEL_FUSED_MOE").ok().as_deref()))
        // Reads the fused MoE kernels' own port tables (gate-up and down), so
        // this gate opens exactly where the launcher has both ports: Metal,
        // CUDA, and ROCm since issue #2065. It was a backend-wide
        // `custom_kernels_available()` before, which kept a ROCm port
        // unreachable. Load-bearing for safety under issue #1803, when the
        // bridge function did not return `Result`; issue #1885 made it
        // `Result`, and `forward_fused_kernel` turns a refusal into the `None`
        // it already returns for any unsupported config. The term stays
        // because deciding here is cheaper and clearer than building the
        // flattened arguments only to have the launcher refuse, and on a
        // backend without the ports it selects the same SwitchGLU path
        // `MLXCEL_FUSED_MOE=0` selects.
        && mlxcel_core::fused_moe_kernels_available()
}

/// Whether [`SwitchGLU::forward`] tries the gate/up kernel for this batch.
///
/// Single-token decode only. Multi-token decode loses to `gather_qmm` at every
/// measured batch size: on M1 Ultra about 10% (Qwen3-30B-A3B 4-bit is 94.2 vs
/// 104.1 tok/s at B=2 and 115.3 vs 124.5 at B=4, Mixtral 8x7B 4-bit 34.3 vs
/// 41.1 at B=4; #2587), and on M3 Ultra 3.6% to 7.6% at B=2 to B=7 in the
/// corrected-geometry A/B in
/// `docs/benchmark_results/versions/unreleased.md#switch-gate-up-batch-m3ultra-2026-11-04`, whose
/// B=8 sorted-path control sits at +0.6%. The 2026-10-21 record that kept the
/// kernel on at B >= 2 ran the default `--parallel 4`, so its concurrency 5 to
/// 8 levels queued behind four decoding rows and its batch-3 and batch-4 cells
/// were inside its noise floor; a focused `--parallel 4` replication at the
/// current head shows -4.3% at B=2 and -7.5% at B=4. M4 and M5 are unmeasured
/// and decline with every other generation.
///
/// [`SwitchGLU::forward_activated`] (Inkling's decode) is unaffected: it calls
/// the kernel directly at its measured single-token win.
pub(crate) fn switch_gate_up_preferred_in_forward(tokens: i32) -> bool {
    tokens == 1
}

/// Pure decision behind [`fused_moe_enabled`], split out so it can be unit-tested
/// without mutating process-global environment state. `None` (unset) is on; an
/// explicit `0`/`false`/`off`/`no` (case-insensitive, trimmed) is off; any other
/// value is on.
pub(crate) fn fused_moe_enabled_from(value: Option<&str>) -> bool {
    match value {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => true,
    }
}

/// Metal default for the fused decode-MoE expert-intermediate (Dff) upper bound.
///
/// The fused two-kernel path wins only while `gather_qmm` underutilizes the GPU
/// (small experts); above this bound the caller falls back to `gather_qmm`.
/// Tuned on M1 Ultra, where phi-3.5-moe (Dff 6400) already regresses. See
/// `docs/benchmark_results/versions/v0.3.0.md#fused-moe-decode-kernel-design`.
const FUSED_MOE_MAX_DFF_METAL: i32 = 4096;

/// CUDA default for the same bound. At batch=1 `gather_qmm` leaves far more of
/// the GPU idle than on Metal, so the fused path keeps paying off to a larger
/// expert size.
///
/// Set to 8192 by the GB10 sweep of #626 (MLX pin e9463bb) and confirmed by
/// #712 and by the 2026-11-11 re-measurement on pin 9f806b36 (#2540,
/// `docs/benchmark_results/fused-moe-dff-crossover-gb10-2026-11-11.md`), which
/// added a null arm and interleaved rounds. That record measures a clear fused
/// win at Dff 768 (qwen3-30b, +28% to +35%), ties at 1792 (lfm2) and 6400
/// (phi-3.5-moe), and a clear loss at 14336 (mixtral, about -2%), so the
/// crossover lies between 6400 and 14336 and 8192 keeps mixtral on
/// `gather_qmm`.
///
/// Dff 8192 itself has not been measured through the fused kernel. The
/// llama-4-scout row the earlier sweeps read as "break-even at 8192" is not a
/// fused-path point: Llama 4 has its own `SwitchGLU` (`llama4.rs`) that calls
/// `gather_qmm` and never reads this bound, so both of its arms ran the same
/// code. The env var overrides this default on every backend.
const FUSED_MOE_MAX_DFF_CUDA: i32 = 8192;

/// ROCm default for the same bound. On gfx1151, Mixtral-8x7B (Dff 14336) decodes
/// at 24.9 tok/s through the fused kernels and 8.2 through `gather_qmm`. No wider
/// expert has been measured, so the bound stops at that shape.
const FUSED_MOE_MAX_DFF_ROCM: i32 = 14336;

/// The default bound of a non-Metal build, whose fused kernels are its GPU port.
const FUSED_MOE_MAX_DFF_GPU_PORT: i32 = if cfg!(feature = "rocm") {
    FUSED_MOE_MAX_DFF_ROCM
} else {
    FUSED_MOE_MAX_DFF_CUDA
};

/// Resolve the fused-MoE Dff upper bound. An explicit positive
/// `MLXCEL_FUSED_MOE_MAX_DFF` wins on both backends; otherwise the default is
/// backend-specific (Metal keeps the conservative 4096, CUDA uses the higher
/// measured crossover, ROCm its own measured width). Split out as a pure function so the backend-aware
/// default is unit-testable without mutating process-global env or querying the
/// live device; `metal_available` mirrors `mlx::core::metal::is_available()`.
///
/// The cap is family-agnostic, but it only governs families whose fused decode
/// goes through the shared [`SwitchGLU::forward_fused_kernel`]: AFMoE,
/// BailingMoe, Cohere2Moe, DBRX, dots.llm1, GraniteMoeHybrid, Inkling, Klear,
/// Kolibri-1, Laguna, LFM2, Mellum, MiniMax, Mixtral, OLMoE, PhiMoE (phi-3.5-moe),
/// Qwen2Moe, Qwen3-MoE and Qwen3-VL-MoE (and the Qwen3-Omni-MoE thinker, which
/// is built as a `Qwen3VLMoeModel`). Two families still drive a fused kernel
/// from their own
/// expert type and do not read it: `qwen3_next.rs` (Qwen3Next, Qwen3.5 and the
/// Qwen3-Omni-MoE talker, SwiGLU kernel) and `gemma4.rs` (GeGLU kernel), and
/// NemotronH's opt-in `MLXCEL_FUSED_MOE_RELU2` path launches the down kernel
/// without it as well. Qwen3-MoE and Qwen3-VL-MoE ignored it the same way until
/// issue #1884 moved them onto the shared type. The backend is resolved at
/// runtime via
/// `metal_is_available()` (at the call site in `forward_fused_kernel`) rather
/// than a `cfg!(feature = "cuda")` compile-time switch, so a single binary built
/// with both backends picks the cap from the live device. This matches the fused
/// kernel's own runtime dispatch: `run_fused_moe_two_kernel` selects the
/// `cuda_kernel` port when `metal::is_available()` is false, so gating the cap
/// the same way keeps the decision consistent with which kernel actually runs.
pub(crate) fn fused_moe_max_dff_from(env: Option<&str>, metal_available: bool) -> i32 {
    env.and_then(|s| s.parse::<i32>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(if metal_available {
            FUSED_MOE_MAX_DFF_METAL
        } else {
            FUSED_MOE_MAX_DFF_GPU_PORT
        })
}

/// The numeric mode of the fused NVFP4 MoE primitive after applying the
/// process-wide `MLXCEL_FP4_MODE` override to `MLXCEL_FUSED_MOE_NVFP4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FusedMoeNvfp4Mode {
    /// Unset, `0`, or an unknown value: the experts keep the W4A16
    /// `gather_qmm` path.
    Off,
    /// `w4a4`: activations quantized to NVFP4 with the checkpoint's static
    /// `input_scale`, so the expert outputs differ from the W4A16 path.
    W4a4,
}

/// Which implementation runs a Gemma 4 NVFP4 expert block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusedMoeNvfp4Backend {
    /// The existing path (sorted `gather_qmm` and the single-token kernel).
    None,
    /// `mlxcel_core::fused_moe_nvfp4` on an exact SM100a or SM103a target.
    CudaSm100x,
    /// `mlxcel_core::fused_moe_nvfp4` on an exact SM110a target.
    CudaSm110,
    /// `mlxcel_core::fused_moe_nvfp4` on an exact SM120a or SM121a target.
    CudaSm12x,
}

/// Pure parse behind [`fused_moe_nvfp4_mode`]: `None`, empty and `0` are off,
/// `w4a4` (case-insensitive, trimmed) is on. Any other value is off, and the
/// second element says so, so the caller can warn once.
pub(crate) fn fused_moe_nvfp4_mode_from(value: Option<&str>) -> (FusedMoeNvfp4Mode, bool) {
    let Some(raw) = value else {
        return (FusedMoeNvfp4Mode::Off, false);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "0" => (FusedMoeNvfp4Mode::Off, false),
        "w4a4" => (FusedMoeNvfp4Mode::W4a4, false),
        _ => (FusedMoeNvfp4Mode::Off, true),
    }
}

/// Apply the process-wide FP4 mode to the legacy fused-MoE switch.
///
/// Used by: [`fused_moe_nvfp4_mode`] and precedence table tests.
pub(crate) fn fused_moe_nvfp4_mode_with_global(
    global: mlxcel_core::fp4_policy::Fp4ModeSetting,
    legacy: Option<&str>,
) -> (FusedMoeNvfp4Mode, bool) {
    let (legacy, unknown) = fused_moe_nvfp4_mode_from(legacy);
    let enabled = global.apply_to_legacy(legacy == FusedMoeNvfp4Mode::W4a4);
    (
        if enabled {
            FusedMoeNvfp4Mode::W4a4
        } else {
            FusedMoeNvfp4Mode::Off
        },
        unknown,
    )
}

/// The environment settings are read once. Device and backend capability are
/// intentionally resolved separately on every call.
pub(crate) fn fused_moe_nvfp4_mode() -> FusedMoeNvfp4Mode {
    if mlxcel_core::fp4_runtime::prepare_nvfp4() {
        return FusedMoeNvfp4Mode::W4a4;
    }
    process_nvfp4_mode()
}

fn process_nvfp4_mode() -> FusedMoeNvfp4Mode {
    static MODE: std::sync::OnceLock<FusedMoeNvfp4Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("MLXCEL_FUSED_MOE_NVFP4").ok();
        let (mode, unknown) = fused_moe_nvfp4_mode_with_global(
            mlxcel_core::fp4_policy::fp4_mode(),
            value.as_deref(),
        );
        if unknown {
            eprintln!(
                "MLXCEL_FUSED_MOE_NVFP4={:?} is not one of `0` or `w4a4`; ignoring the legacy setting",
                value.unwrap_or_default()
            );
        }
        mode
    })
}

/// Pure decision behind [`fused_moe_nvfp4_backend`], so the architecture rule
/// is testable without a device: the primitive runs only when the flag asks
/// for it, the live device is an explicitly registered compute capability
/// 10.0, 10.3, 11.0, 12.0 or 12.1 target, and the build carries the primitive.
/// Other 10.x/11.x/12.x minors, 9.x, 8.x and a non-CUDA backend
/// (`cc = None`: Metal, ROCm, CPU) keep the existing path whatever the flag says.
pub(crate) fn fused_moe_nvfp4_backend_from(
    mode: FusedMoeNvfp4Mode,
    cc: Option<(u32, u32)>,
    available: impl FnOnce() -> bool,
) -> FusedMoeNvfp4Backend {
    if mode == FusedMoeNvfp4Mode::Off
        || !matches!(cc, Some((10, 0 | 3) | (11, 0) | (12, 0 | 1)))
        || !available()
    {
        return FusedMoeNvfp4Backend::None;
    }
    match cc {
        Some((10, _)) => FusedMoeNvfp4Backend::CudaSm100x,
        Some((11, _)) => FusedMoeNvfp4Backend::CudaSm110,
        _ => FusedMoeNvfp4Backend::CudaSm12x,
    }
}

/// Whether Gemma 4's NVFP4 experts run through the fused primitive on the
/// live device. Environment parsing is process-wide, while device capability
/// is deliberately resolved on every call so a prior device or checkpoint
/// cannot leak its selection. The capability registry caches attributes per
/// physical device and reads only the current default device index per call.
///
/// Used by: the ModelOpt NVFP4 repack and Gemma 4 expert stacking
/// (`src/models/sanitize.rs`, to keep the experts' `input_scale`), and
/// `gemma4::Experts` (`from_weights`)
pub fn fused_moe_nvfp4_backend() -> FusedMoeNvfp4Backend {
    let mode = fused_moe_nvfp4_mode();
    let device = mlxcel_core::fp4_capability::current_cuda_device();
    let cc = device.map(|device| device.compute_capability);
    let backend = fused_moe_nvfp4_backend_from(mode, cc, || {
        mlxcel_core::fp4_capability::current_variant_available(
            mlxcel_core::fp4_capability::Fp4KernelVariant::NvGroupedMoeBlackwell,
        ) && mlxcel_core::fused_moe_nvfp4_available()
    });
    if mode != FusedMoeNvfp4Mode::Off {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            eprintln!("{}", fused_moe_nvfp4_log_line(mode, cc, backend));
        });
    }
    backend
}

/// Whether the family of `config` hands its experts to [`RoutedNvfp4Adapter`].
/// Every other family runs routed NVFP4 experts as W4A16 whatever the mode.
/// Extend this together with a new caller of the adapter.
///
/// Used by: `fp4_inventory`. Families: Gemma 4 (`gemma4::Experts`),
/// Qwen3-MoE and Qwen3-VL-MoE (`SwitchGLU::forward_weighted`)
pub(crate) fn family_routes_nvfp4_w4a4(config: &serde_json::Value) -> bool {
    [
        Some(config),
        config.get("text_config"),
        config.get("llm_config"),
    ]
    .into_iter()
    .flatten()
    .filter_map(|c| c.get("model_type")?.as_str())
    .any(|t| t.starts_with("gemma4") || t.starts_with("qwen3_vl_moe") || t == "qwen3_moe")
}

/// The startup line [`fused_moe_nvfp4_backend`] logs: the selected backend,
/// the mode, and the compute capability it was decided on.
pub(crate) fn fused_moe_nvfp4_log_line(
    mode: FusedMoeNvfp4Mode,
    cc: Option<(u32, u32)>,
    backend: FusedMoeNvfp4Backend,
) -> String {
    let cc = cc.map_or_else(
        || "none".to_string(),
        |(major, minor)| format!("{major}.{minor}"),
    );
    let mode = match mode {
        FusedMoeNvfp4Mode::Off => "off",
        FusedMoeNvfp4Mode::W4a4 => "w4a4",
    };
    let backend = match backend {
        FusedMoeNvfp4Backend::None => "none (existing expert path)",
        FusedMoeNvfp4Backend::CudaSm100x => "cuda-sm100x",
        FusedMoeNvfp4Backend::CudaSm110 => "cuda-sm110",
        FusedMoeNvfp4Backend::CudaSm12x => "cuda-sm12x",
    };
    format!("fused NVFP4 MoE: backend={backend} mode={mode} compute_capability={cc}")
}

/// One NVFP4 expert stack as the fused primitive reads it, borrowed from a
/// [`SwitchLinear`] so the planes are not held twice.
pub(crate) struct Nvfp4ExpertPlane<'a> {
    /// `[E, N, K/8]` uint32 codes.
    pub(crate) weight: &'a MlxArray,
    /// `[E, N, K/16]` uint8 E4M3 block scales.
    pub(crate) scales: &'a MlxArray,
    /// `[E]` f32 per-expert multiplier (ModelOpt `weight_scale_2`).
    pub(crate) global_scale: &'a MlxArray,
}

/// Activation implemented by the native routed NVFP4 primitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RoutedNvfp4Activation {
    GeGluTanh,
    SwiGlu,
}

impl RoutedNvfp4Activation {
    pub(crate) const fn kernel_value(self) -> i32 {
        match self {
            Self::GeGluTanh => 0,
            Self::SwiGlu => 1,
        }
    }
}

/// Shared binding between a routed model layer and the native NVFP4 expert
/// primitive. The packed planes remain owned by the model's `SwitchLinear`s;
/// this adapter owns only the two layer activation scales and the semantic
/// activation selector.
pub(crate) struct RoutedNvfp4Adapter {
    site: mlxcel_core::fp4_runtime::Site,
    in13: UniquePtr<MlxArray>,
    in2: UniquePtr<MlxArray>,
    activation: RoutedNvfp4Activation,
}

impl RoutedNvfp4Adapter {
    /// Bind one three-projection expert stack. A mixed plane, missing or bad
    /// static calibration, unsupported build/device, or invalid model-local
    /// scale multiplier leaves the existing expert path intact.
    ///
    /// `down_scale_multiplier` is one for shared SwiGLU families. Gemma 4
    /// passes its measured model-local down-projection headroom.
    pub(crate) fn from_weights(
        weights: &WeightMap,
        prefixes: [&str; 3],
        projections: [&SwitchLinear; 3],
        activation: RoutedNvfp4Activation,
        down_scale_multiplier: f32,
    ) -> Option<Self> {
        if fused_moe_nvfp4_backend() == FusedMoeNvfp4Backend::None {
            return None;
        }
        Self::from_weights_when_available(
            weights,
            prefixes,
            projections,
            activation,
            down_scale_multiplier,
        )
    }

    fn from_weights_when_available(
        weights: &WeightMap,
        prefixes: [&str; 3],
        projections: [&SwitchLinear; 3],
        activation: RoutedNvfp4Activation,
        down_scale_multiplier: f32,
    ) -> Option<Self> {
        if !down_scale_multiplier.is_finite() || down_scale_multiplier <= 0.0 {
            return None;
        }
        for (prefix, projection) in prefixes.into_iter().zip(projections) {
            let plane = projection.nvfp4_expert_plane()?;
            let count = mlxcel_core::array_shape(plane.weight)[0];
            if matches!(
                expert_bank_disposition(weights, prefix, count).ok()?,
                mlxcel_core::layers::DenseFp4Disposition::Excluded
                    | mlxcel_core::layers::DenseFp4Disposition::Incompatible
            ) {
                return None;
            }
        }
        let [gate_prefix, up_prefix, down_prefix] = prefixes;
        let (in13, in2) = routed_activation_scales(
            routed_input_scale(weights, gate_prefix)?,
            routed_input_scale(weights, up_prefix)?,
            routed_input_scale(weights, down_prefix)?,
            down_scale_multiplier,
        )?;
        Some(Self {
            site: mlxcel_core::fp4_runtime::Site::new(gate_prefix),
            in13: mlxcel_core::from_slice_f32(&[in13], &[1]),
            in2: mlxcel_core::from_slice_f32(&[in2], &[1]),
            activation,
        })
    }

    /// Execute and combine one routed expert block. A runtime refusal is
    /// returned to the caller so it can run its unchanged fallback.
    pub(crate) fn forward(
        &self,
        projections: [&SwitchLinear; 3],
        x: &MlxArray,
        indices: &MlxArray,
        routing_weights: &MlxArray,
    ) -> Option<Result<UniquePtr<MlxArray>, String>> {
        if !mlxcel_core::fp4_runtime::active() && process_nvfp4_mode() == FusedMoeNvfp4Mode::Off {
            return None;
        }
        if !self
            .site
            .fused_nv_allowed(mlxcel_core::fp4_policy::Fp4Operation::RoutedMoe, x)
        {
            return None;
        }
        let [gate, up, down] = projections.map(SwitchLinear::nvfp4_expert_plane);
        let (gate, up, down) = (gate?, up?, down?);
        Some(
            mlxcel_core::fused_moe_nvfp4(
                x,
                indices,
                routing_weights,
                gate.weight,
                gate.scales,
                up.weight,
                up.scales,
                down.weight,
                down.scales,
                gate.global_scale,
                up.global_scale,
                down.global_scale,
                &self.in13,
                &self.in2,
                self.activation.kernel_value(),
            )
            .map_err(|err| err.to_string()),
        )
    }
}

pub(crate) fn routed_activation_scales(
    gate: f32,
    up: f32,
    down: f32,
    down_scale_multiplier: f32,
) -> Option<(f32, f32)> {
    let usable = |value: f32| value.is_finite() && value > 0.0;
    let down = down * down_scale_multiplier;
    if !usable(gate) || !usable(up) || !usable(down) {
        return None;
    }
    Some((gate.max(up), down))
}

/// Read one scalar or expert-order vector of static activation calibration
/// and reduce it to the positive layer maximum expected by the fused kernel.
fn routed_input_scale(weights: &WeightMap, prefix: &str) -> Option<f32> {
    use mlxcel_core::dtype::{BFLOAT16, FLOAT16, FLOAT32};

    let scale = weights.get(&format!("{prefix}.input_scale"))?;
    if mlxcel_core::array_size(scale) == 0
        || !matches!(
            mlxcel_core::array_dtype(scale),
            FLOAT16 | BFLOAT16 | FLOAT32
        )
    {
        return None;
    }
    let scale = mlxcel_core::reshape(&mlxcel_core::astype(scale, FLOAT32), &[-1]);
    mlxcel_core::eval(&scale);
    let values = mlxcel_core::utils::array_to_vec_f32(&scale);
    if values
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return None;
    }
    values
        .into_iter()
        .reduce(f32::max)
        .filter(|value| *value > 0.0)
}

/// Borrowed group-32 MXFP4 expert projection shared by the generic
/// `SwitchLinear` and GPT-OSS's bias-carrying custom `ExpertLinear`.
pub(crate) struct Mxfp4ExpertPlane<'a> {
    disposition: mlxcel_core::layers::DenseFp4Disposition,
    site: mlxcel_core::fp4_runtime::Site,
    weight: &'a MlxArray,
    scales: &'a MlxArray,
}

impl<'a> Mxfp4ExpertPlane<'a> {
    pub(crate) fn from_parts(
        weight: &'a MlxArray,
        scales: &'a MlxArray,
        quant_biases_present: bool,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Option<Self> {
        if quant_biases_present || group_size != 32 || bits != 4 || mode != "mxfp4" {
            return None;
        }
        let plane = Self {
            weight,
            scales,
            disposition: mlxcel_core::layers::DenseFp4Disposition::Legacy,
            site: mlxcel_core::fp4_runtime::Site::UNKNOWN,
        };
        plane.valid_shape().then_some(plane)
    }

    pub(crate) fn at(
        mut self,
        site: mlxcel_core::fp4_runtime::Site,
        disposition: mlxcel_core::layers::DenseFp4Disposition,
    ) -> Self {
        self.site = site;
        self.disposition = disposition;
        self
    }

    fn valid_shape(&self) -> bool {
        let w_shape = mlxcel_core::array_shape(self.weight);
        let s_shape = mlxcel_core::array_shape(self.scales);
        let [experts, output, packed_reduction] = w_shape[..] else {
            return false;
        };
        let [scale_experts, scale_output, scale_groups] = s_shape[..] else {
            return false;
        };
        (1..=1024).contains(&experts)
            && output >= 8
            && output % 8 == 0
            && packed_reduction >= 4
            && packed_reduction % 4 == 0
            && scale_experts == experts
            && scale_output == output
            && scale_groups * 32 == packed_reduction * 8
    }

    pub(crate) fn uses_grouped_w4a4_with(
        &self,
        setting: mlxcel_core::fp4_policy::Fp4ModeSetting,
        kernel_available: bool,
    ) -> bool {
        use mlxcel_core::fp4_policy::{
            Fp4ActivationKind, Fp4ActivationScheme, Fp4Exclusion, Fp4Format, Fp4KernelCapability,
            Fp4Operation, Fp4Precision, Fp4Projection, resolve_fp4_plan,
        };

        let capability = Fp4KernelCapability {
            weight_format: Fp4Format::MxFp4,
            activation_format: Fp4Format::MxFp4,
            activation_kind: Fp4ActivationKind::Dynamic,
            operation: Fp4Operation::RoutedMoe,
        };
        let plan = resolve_fp4_plan(
            setting,
            Fp4Projection {
                compatible: self.disposition.permits_dynamic_w4a4(),
                weight_format: Some(Fp4Format::MxFp4),
                activation: if self.disposition == mlxcel_core::layers::DenseFp4Disposition::Dynamic
                {
                    Fp4ActivationScheme::Dynamic(Fp4Format::MxFp4)
                } else {
                    Fp4ActivationScheme::WeightOnly
                },
                operation: Fp4Operation::RoutedMoe,
                exclusion: if self.disposition == mlxcel_core::layers::DenseFp4Disposition::Excluded
                {
                    Fp4Exclusion::Excluded
                } else {
                    Fp4Exclusion::Included
                },
            },
            if kernel_available {
                std::slice::from_ref(&capability)
            } else {
                &[]
            },
        );
        self.site.trace_plan(
            Fp4Format::MxFp4,
            Fp4Operation::RoutedMoe,
            mlxcel_core::fp4_runtime::Site::token_rows(),
            setting.mode,
            &plan,
        );
        plan.precision == Fp4Precision::W4a4
    }

    pub(crate) fn uses_grouped_w4a4(&self) -> bool {
        self.uses_grouped_w4a4_with(
            self.site
                .routed_setting(mlxcel_core::fp4_policy::Fp4Format::MxFp4),
            mlxcel_core::fp4_capability::current_variant_available(
                mlxcel_core::fp4_capability::Fp4KernelVariant::MxGroupedMoeBlackwellCutlass,
            ) && mlxcel_core::grouped_mxfp4_qmm_available(),
        )
    }

    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        sorted_indices: &MlxArray,
    ) -> Option<Result<UniquePtr<MlxArray>, String>> {
        let mut out_shape = mlxcel_core::array_shape(x);
        let output_axis = out_shape.len().checked_sub(1)?;
        let input_width = out_shape[output_axis];
        let rows: i32 = out_shape[..output_axis].iter().product();
        let flat = mlxcel_core::reshape(x, &[rows, input_width]);
        Some(
            mlxcel_core::grouped_mxfp4_qmm(&flat, sorted_indices, self.weight, self.scales)
                .map(|grouped| {
                    out_shape[output_axis] = mlxcel_core::array_shape(self.weight)[1];
                    mlxcel_core::reshape(&grouped, &out_shape)
                })
                .map_err(|err| err.to_string()),
        )
    }
}

pub(crate) fn warn_grouped_mxfp4_fallback(err: &dyn std::fmt::Display) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        eprintln!("grouped MXFP4 expert projection declined ({err}); using gather_qmm");
    });
}

fn warn_routed_nvfp4_fallback(err: &dyn std::fmt::Display) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        eprintln!("routed NVFP4 expert adapter declined ({err}); using the existing expert path");
    });
}

/// Refuse an f16/bf16 unquantized expert plane on a CPU process.
///
/// Unquantized MoE planes reach MLX through `gather_mm`, whose CPU backend
/// implements float32 only (`[GatherMM::eval] Currently only supports
/// float32.`). That throw happens at eval time and crosses the cxx bridge as
/// an uncatchable abort at the first routed forward pass, so a CPU process
/// asked for a half-precision plane fails the load here instead, the same
/// rule `validate_native_global_scale` applies (issue #2351).
///
/// Every family that builds its own `Regular` expert variant calls this, so
/// the refusal does not depend on which `SwitchLinear` type a family uses.
///
/// Used by: `SwitchLinear::from_stacked_parts`, DeepSeek, DeepSeekV2,
///          DeepSeekV32, GLM4MoE, GLM4MoELite, Ernie45MoE, ExaoneMoE,
///          HunyuanMoE, Llama4, Qwen3Next, GptOss
pub(crate) fn refuse_cpu_half_expert_plane(prefix: &str, weight: &MlxArray) -> Result<(), String> {
    match cpu_half_expert_plane_refusal(
        prefix,
        mlxcel_core::array_dtype(weight),
        mlxcel_core::default_device_is_gpu(),
    ) {
        Some(message) => Err(message),
        None => Ok(()),
    }
}

/// The decision behind [`refuse_cpu_half_expert_plane`], with the device
/// passed in so a GPU host can test the CPU arm.
fn cpu_half_expert_plane_refusal(prefix: &str, dtype: i32, on_gpu: bool) -> Option<String> {
    if on_gpu
        || !matches!(
            dtype,
            mlxcel_core::dtype::FLOAT16 | mlxcel_core::dtype::BFLOAT16
        )
    {
        return None;
    }
    Some(format!(
        "{prefix}: an f16/bf16 expert plane runs on MLX's `gather_mm`, whose CPU backend \
         implements float32 only and throws on every other dtype; this process runs on the {} \
         backend, so the load is refused rather than aborting the first routed forward pass. \
         Cast the expert stack to f32, or run on a GPU backend",
        mlxcel_core::hardware::gpu_backend_kind().display_name()
    ))
}

/// Bound a declared `group_size` / `bits` pair before a family-local expert
/// loader stores it on a quantized expert plane (issue #958).
///
/// [`SwitchLinear::from_stacked_parts`] below carries this bound for every
/// family that routes its experts through the shared loader, Qwen3-MoE and
/// Qwen3-VL-MoE included since issue #1884. Fifteen families keep their own
/// quantized expert type instead (a local `SwitchLinear` /
/// `SwitchGLU` / `ExpertLinear` / `QuantizedSwitchLinear`), and those types
/// store the declared pair verbatim and hand it to `gather_qmm`, which reaches
/// the same `w.shape(-1) * 32 / bits` division inside
/// `extract_quantized_matmul_dims`. Because `gather_qmm` crosses the cxx bridge
/// as `UniquePtr<MlxArray>` rather than `Result`, the resulting C++ throw is an
/// uncatchable `std::terminate` at the first routed forward pass rather than a
/// load error. See [`mlxcel_core::layers::validate_quantization_params`] for why
/// the bound is a range rather than an allowlist of the widths MLX supports.
///
/// KimiLinear is the one caller below that is not an expert plane: it keeps a
/// private `MultiLinear` for MLA rather than using
/// [`mlxcel_core::layers::MultiLinear`], so it does not inherit the bound that
/// loader carries, and its stored pair reaches `quantized_matmul` on the same
/// infallible bridge.
///
/// The check belongs here, at the point the pair is stored, rather than once at
/// each family's model-level `from_weights`. A load-boundary check does not
/// dominate these constructions: the pipeline stage executors
/// (`distributed/pipeline/stage_executor/{glm4,deepseek_v3,llama4}.rs`), the
/// `*StageModel::from_filtered_weights` entry points, the VLM text wrappers
/// (`glm4v_moe`, `ernie4_5_moe_vl`, `loading/vlm_step3p7.rs`), `glm_moe_dsa` and
/// `audio/qwen3_omni_moe/talker.rs` all build expert planes without ever calling
/// the family's own model constructor, `ernie4_5_moe_vl` builds
/// `ernie4_5_moe`'s quantized variant as a bare struct literal from another
/// module, and `nemotron_h` has no named constructor for its
/// `QuantizedSwitchLinear` at all. The pair
/// also arrives from more than one config type per expert enum, so bounding the
/// producer would not cover it either.
///
/// `prefix` names the offending tensor so the load error points at the weight
/// rather than at the config alone.
///
/// Used by: DeepSeek, DeepSeekV2, DeepSeekV3, DeepSeekV32, GLM4MoE,
///          GLM4MoELite, Ernie45MoE, Ernie45MoEVL, ExaoneMoE, HunyuanMoE,
///          Llama4, NemotronH, Qwen3Next (and Qwen3.5 through it), Step3p5,
///          GptOss, KimiLinear
pub(crate) fn validate_expert_quantization_params(
    prefix: &str,
    group_size: i32,
    bits: i32,
) -> Result<(), String> {
    mlxcel_core::layers::validate_quantization_params(group_size, bits)
        .map_err(|e| format!("{prefix}: {e}"))
}

/// Cross-check a declared `group_size` / `bits` pair against the expert plane it
/// is about to be stored on (issue #975).
///
/// [`validate_expert_quantization_params`] above bounds the pair on its own, and
/// deliberately stays a range rather than an allowlist so mixed-precision
/// exports keep loading. That leaves the other half open: a pair that is
/// individually in range can still describe a different tensor than the one on
/// disk, and nothing on the expert path notices. The dense projections are
/// covered, because `reconcile_quantization_layout` re-derives an effective pair
/// from the shapes, but `SwitchLinear::from_stacked_parts` stores what it was
/// given and hands it to `gather_qmm`.
///
/// This is MLX's own precondition, restated where the shapes are still in hand.
/// `gather_qmm` reaches `extract_quantized_matmul_dims`, which requires
/// `packed_in * 32 == bits * num_groups * group_size` for a `[experts, out,
/// packed_in]` weight against `[experts, out, num_groups]` scales, and throws
/// `The shapes of the weight and scales are incompatible based on bits and
/// group_size` otherwise. Because `gather_qmm` crosses the cxx bridge as
/// `UniquePtr<MlxArray>` rather than `Result`, that throw is an uncatchable
/// `std::terminate` at the first routed forward pass. Checking the same equality
/// here can only refuse a load that was already going to abort: it cannot reject
/// a checkpoint that works.
///
/// The arithmetic is done in `i64` because `bits * num_groups * group_size`
/// overflows `i32` well inside the range
/// [`mlxcel_core::layers::validate_quantization_params`] accepts.
///
/// Used by: DeepSeek. The other fifteen families listed on
///          [`validate_expert_quantization_params`] are the obvious next
///          adopters and are left alone here so this stays one logical change;
///          they are unaffected either way, because none of them reads a
///          declared pair that this crate was previously discarding.
pub(crate) fn validate_expert_quantization_shapes(
    prefix: &str,
    weight_shape: &[i32],
    scales_shape: &[i32],
    group_size: i32,
    bits: i32,
) -> Result<(), String> {
    let (Some(&packed_in), Some(&num_groups)) = (weight_shape.last(), scales_shape.last()) else {
        return Ok(());
    };
    let declared = i64::from(bits) * i64::from(num_groups) * i64::from(group_size);
    let actual = i64::from(packed_in) * 32;
    if declared == actual {
        return Ok(());
    }
    Err(format!(
        "{prefix}: the declared quantization pair (group_size {group_size}, bits {bits}) does not \
         describe this expert plane: MLX requires packed_in * 32 == bits * num_groups * \
         group_size, and the checkpoint ships weight {weight_shape:?} with scales \
         {scales_shape:?}, giving {actual} against {declared}. Either the config declares a \
         quantization block these tensors were not produced with, or the expert plane is from a \
         different export. gather_qmm would otherwise throw at the first routed forward pass, and \
         that throw crosses the cxx bridge as an uncatchable abort rather than a load error"
    ))
}

/// Refuse a quantized expert plane whose dtypes `gather_qmm` would throw on.
///
/// MLX checks that the packed weight is `uint32` and, for a bias-free
/// (block-float) plane, that the scales are `uint8`, but only inside
/// `gather_qmm` at the first routed forward pass, where the throw crosses the
/// cxx bridge as an uncatchable abort. Every expert loader that stores a
/// quantized plane runs this first, so the same mistake is a load error naming
/// the tensor (issue #4119). An affine plane keeps its float scales. Check the
/// arrays that are stored, after any stacking or concatenation, so the check
/// and the stored plane cannot disagree.
///
/// Used by: [`SwitchLinear::from_weights`] and
///          [`SwitchLinear::from_weights_with_mode`] (through
///          `from_stacked_parts`, which covers the per-expert stacking path),
///          and the family-local expert loaders of DeepSeek (v1, v2, v3,
///          v3.2), ERNIE 4.5 MoE (text and VL), EXAONE MoE, GLM-4 MoE,
///          GLM-4 MoE Lite, gpt-oss, Hunyuan MoE, Llama 4, Qwen3-Next and
///          Step 3.5
pub(crate) fn check_expert_plane_dtypes(
    prefix: &str,
    weight: &MlxArray,
    scales: &MlxArray,
    has_biases: bool,
) -> Result<(), String> {
    let weight_name = format!("{prefix}.weight");
    mlxcel_core::layers::check_packed_weight_dtype(&weight_name, mlxcel_core::array_dtype(weight))?;
    if !has_biases {
        mlxcel_core::layers::check_block_float_scales_dtype(
            &weight_name,
            &format!("{prefix}.scales"),
            mlxcel_core::array_dtype(scales),
        )?;
    }
    Ok(())
}

/// Insert one affine expert plane in the pre-stacked `switch_mlp` layout that
/// mlx-community conversions ship: a `[experts, out, packed_in]` packed weight
/// with `[experts, out, num_groups]` scales and zero points.
///
/// Shared by the per-family quantization-bound tests (issue #958) so each of
/// them drives its own real expert loader over the same honest tensor layout,
/// and the only thing that varies between the hostile case and its positive
/// control is the declared `group_size` / `bits` pair.
///
/// Used by: the guard tests of every family listed on
///          [`validate_expert_quantization_params`], plus the Qwen3MoE and
///          Qwen3VLMoE block-loader guard tests (their experts moved onto the
///          shared loader in issue #1884), and the Xing4.0 per-plane width
///          refusal test (issue #2356)
#[cfg(test)]
pub(crate) fn insert_stacked_quantized_expert_plane(
    weights: &mut WeightMap,
    prefix: &str,
    experts: i32,
    out: i32,
    packed_in: i32,
    num_groups: i32,
) {
    let plane = |last: i32, value: f32| {
        let n = (experts * out * last) as usize;
        mlxcel_core::from_slice_f32(&vec![value; n], &[experts, out, last])
    };
    // Packed codes are uint32, as MLX packs them; the loaders refuse any other
    // dtype (issue #4119).
    weights.insert(
        format!("{prefix}.weight"),
        mlxcel_core::zeros(&[experts, out, packed_in], dtype::UINT32),
    );
    weights.insert(format!("{prefix}.scales"), plane(num_groups, 1.0));
    weights.insert(format!("{prefix}.biases"), plane(num_groups, 0.0));
}

/// Group size of the planes [`insert_honest_affine_swiglu_experts`] builds.
#[cfg(test)]
pub(crate) const HONEST_EXPERT_GROUP_SIZE: i32 = 64;

/// Insert `experts` affine 4-bit SwiGLU expert planes (`gate_proj`, `up_proj`,
/// `down_proj`) of intermediate width `dff` under a `...switch_mlp` `prefix`,
/// quantized with `quantize_weights` from deterministic bf16 values and stacked
/// into the pre-stacked layout a converted checkpoint ships.
///
/// Unlike [`insert_stacked_quantized_expert_plane`], whose all-zero codes only
/// exercise a loader, these planes carry real codes, so a `gather_qmm` forward
/// or a fused-kernel launch over them computes something checkable. `hidden`
/// and `dff` must both be multiples of [`HONEST_EXPERT_GROUP_SIZE`]. Nothing is
/// evaluated here; the quantization stays lazy until a caller evaluates it.
///
/// Used by: the fused-kernel `dff` decline tests of Qwen3MoE and Qwen3VLMoE
///          (issue #1884)
#[cfg(test)]
pub(crate) fn insert_honest_affine_swiglu_experts(
    weights: &mut WeightMap,
    prefix: &str,
    experts: i32,
    hidden: i32,
    dff: i32,
) {
    let mut state = 0x1884_u64 ^ u64::from(dff.unsigned_abs());
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    for (leaf, out, input) in [
        ("gate_proj", dff, hidden),
        ("up_proj", dff, hidden),
        ("down_proj", hidden, dff),
    ] {
        let (mut w, mut s, mut b) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..experts {
            let data: Vec<f32> = (0..out * input).map(|_| next()).collect();
            let dense = mlxcel_core::from_slice_f32(&data, &[out, input]);
            let dense = mlxcel_core::astype(&dense, dtype::BFLOAT16);
            let q = mlxcel_core::quantize_weights(&dense, HONEST_EXPERT_GROUP_SIZE, 4);
            w.push(mlxcel_core::quantized_weights_w(&q));
            s.push(mlxcel_core::quantized_weights_scales(&q));
            b.push(mlxcel_core::quantized_weights_biases(&q));
        }
        let plane = format!("{prefix}.{leaf}");
        weights.insert(format!("{plane}.weight"), mlxcel_core::stack_owned(&w, 0));
        weights.insert(format!("{plane}.scales"), mlxcel_core::stack_owned(&s, 0));
        weights.insert(format!("{plane}.biases"), mlxcel_core::stack_owned(&b, 0));
    }
}

/// The `group_size` / `bits` pairs no tensor layout can describe, paired with
/// the config field each one must be blamed on.
///
/// `bits` outside `1..=32` divides by zero or collapses the reconstructed input
/// width to zero; a non-positive `group_size` makes the right-hand side of MLX's
/// width comparison unmatchable. Every family's guard test walks this list so
/// they cannot drift apart on which values count as hostile.
#[cfg(test)]
pub(crate) const HOSTILE_QUANT_PARAMS: [(i32, i32, &str); 5] = [
    (64, 0, "bits"),
    (64, -4, "bits"),
    (64, 33, "bits"),
    (0, 4, "group_size"),
    (-64, 4, "group_size"),
];

/// The `mode` strings MLX's `string_to_quantization_mode` refuses to parse.
///
/// `optiq` / `gptq` / `int4` are the external formats a mis-exported checkpoint
/// actually tags itself with. The rest are the near misses: an empty string, a
/// whitespace-only string, wrong casing, and stray leading whitespace. All four
/// are rejected because MLX compares exactly and mlxcel deliberately does not
/// normalize before handing the string over (issue #973).
/// Every family's guard test walks this list so they cannot drift apart on
/// which strings count as hostile.
#[cfg(test)]
pub(crate) const HOSTILE_QUANT_MODES: [&str; 7] =
    ["optiq", "gptq", "int4", "", "  ", "Affine", " mxfp4"];

/// Per-expert 3D linear layer (falls back to gather_mm for non-quantized models)
/// Supports affine, mxfp4, nvfp4, and mxfp8 quantization modes.
pub enum SwitchLinear {
    /// Quantized path: uses gather_qmm
    Quantized {
        mx_site: Option<(
            mlxcel_core::fp4_runtime::Site,
            mlxcel_core::layers::DenseFp4Disposition,
        )>,
        weight: UniquePtr<MlxArray>,
        scales: UniquePtr<MlxArray>,
        biases: Option<UniquePtr<MlxArray>>,
        group_size: i32,
        bits: i32,
        mode: String,
        /// Optional per-expert output multiplier, shape `[num_experts]` f32,
        /// loaded from the in-process `{prefix}.inv_global_scale` key.
        ///
        /// The compressed-tensors `nvfp4-pack-quantized` layout (Laguna,
        /// issue #1347) carries one `weight_global_scale` per expert plane on
        /// top of the E4M3 block scales: `W = code * E4M3(scale) / global`.
        /// Folding `1 / global` into the E4M3 block scales is lossy (3
        /// mantissa bits), so the loader keeps `1 / global[e]` here and the
        /// gathered matmul output is multiplied by the selected experts'
        /// entries after `gather_qmm`. ModelOpt NVFP4 experts carry the same
        /// kind of multiplier (`weight_scale_2`, stacked by
        /// [`stack_expert_leaf`], issue #2351). This is the per-expert analogue
        /// of `QuantizedWeight::apply_global_scale` on a dense linear. `None`
        /// for every other layout.
        inv_global_scale: Option<UniquePtr<MlxArray>>,
        /// Optional MLX-native per-expert NVFP4 tensor scale, shape
        /// `[num_experts]` f32, handed to `gather_qmm` (issue #2351).
        ///
        /// mlx-lm's `quantize_model(..., mode="nvfp4", global_scale=True)`
        /// writes `max|w[e]|` per expert as `{prefix}.global_scale` and records
        /// `"global_scale": true` on the layer's `quantization` entry; the
        /// kernels dequantize with `global_scale / (448 * 6)`. It means the
        /// opposite of `inv_global_scale`, so it is only taken from the
        /// `{prefix}.native_global_scale` key that
        /// [`apply_native_global_scale_flags`] produces when the config flags
        /// the layer, never from the bare on-disk key.
        native_global_scale: Option<UniquePtr<MlxArray>>,
    },
    /// Non-quantized path: uses gather_mm
    Regular { weight: UniquePtr<MlxArray> },
}

// Some loaders assemble a bank after checkpoint annotation. A refusal on
// any constituent must survive stacking, even with a forced global mode.
fn expert_bank_disposition(
    weights: &WeightMap,
    prefix: &str,
    count: i32,
) -> Result<mlxcel_core::layers::DenseFp4Disposition, String> {
    use mlxcel_core::layers::{DenseFp4Disposition, dense_fp4_marker};
    let bank = dense_fp4_marker(weights, prefix)?;
    if bank != DenseFp4Disposition::Legacy || weights.contains_key(&format!("{prefix}.weight")) {
        return Ok(bank);
    }
    let Some((root, proj)) = mlxcel_model_spec::expert_layout::split_switch_mlp_prefix(prefix)
    else {
        return Ok(bank);
    };
    let mut common = None;
    for i in 0..count {
        let d = dense_fp4_marker(weights, &format!("{root}.experts.{i}.{proj}"))?;
        if !d.permits_dynamic_w4a4() {
            return Ok(d);
        }
        if common.is_some_and(|first| first != d) {
            return Ok(DenseFp4Disposition::Incompatible);
        }
        common = Some(d);
    }
    Ok(common.unwrap_or(bank))
}

impl SwitchLinear {
    /// Gathered expert matmul for `indices` (the per-token expert ids), with
    /// MLX's default `lhs_indices`.
    ///
    /// Used by: DeepSeek, Ernie4_5Moe, ExaOneMoe, Gemma4, GLM4Moe, GLM4MoeLite,
    ///          GptOss, HunyuanMoe, Llama4, MiniMaxM3Moe, Mistral5, Moondream3,
    ///          NemotronH, Phixtral, Qwen3Next (each drives its own
    ///          projections)
    pub fn forward(&self, x: &MlxArray, indices: &MlxArray, sorted: bool) -> UniquePtr<MlxArray> {
        self.forward_indexed(x, None, indices, sorted)
    }

    /// The plane in the layout the fused NVFP4 MoE primitive takes, or `None`
    /// when it is anything else: not quantized, not `nvfp4` with 4 bits and
    /// group size 16, carrying affine biases, or without the per-expert
    /// output multiplier a ModelOpt export stacks as `inv_global_scale`
    /// (`W = code * E4M3(scale) * weight_scale_2[e]`). An mlx-lm
    /// `native_global_scale` means a different dequantization and is not
    /// taken.
    ///
    /// Used by: [`RoutedNvfp4Adapter`] for Gemma 4 and shared SwitchGLU families.
    pub(crate) fn nvfp4_expert_plane(&self) -> Option<Nvfp4ExpertPlane<'_>> {
        match self {
            SwitchLinear::Quantized {
                weight,
                scales,
                biases: None,
                group_size: 16,
                bits: 4,
                mode,
                inv_global_scale: Some(global_scale),
                native_global_scale: None,
                ..
            } if mode == "nvfp4" => Some(Nvfp4ExpertPlane {
                weight,
                scales,
                global_scale,
            }),
            _ => None,
        }
    }

    /// The shared grouped MXFP4 view, without changing ownership of the
    /// packed expert stack. Per-expert affine zero points and either NVFP4
    /// tensor-scale convention are incompatible with this kernel.
    ///
    /// Used by: [`Self::forward_indexed`] and [`SwitchGLU::uses_grouped_mxfp4_w4a4`].
    pub(crate) fn mxfp4_expert_plane(&self) -> Option<Mxfp4ExpertPlane<'_>> {
        match self {
            Self::Quantized {
                mx_site: Some((site, disposition)),
                weight,
                scales,
                biases,
                group_size,
                bits,
                mode,
                inv_global_scale: None,
                native_global_scale: None,
            } => Mxfp4ExpertPlane::from_parts(
                weight,
                scales,
                biases.is_some(),
                *group_size,
                *bits,
                mode,
            )
            .map(|p| p.at(*site, *disposition)),
            _ => None,
        }
    }

    pub(crate) fn uses_grouped_mxfp4_w4a4(&self) -> bool {
        self.mxfp4_expert_plane()
            .is_some_and(|plane| plane.uses_grouped_w4a4())
    }

    /// Like [`Self::forward`], with the gather indices supplied by the caller.
    ///
    /// `gather_qmm` / `gather_mm` turn missing or non-`uint32` indices into
    /// graph nodes on every call: an `AsType` for the expert ids, and an
    /// `Arange` + `Reshape` + `Broadcast` for the default `lhs_indices`. A
    /// block that runs several projections over the same routing (gate, up
    /// and down in [`SwitchGLU`]) builds them once with
    /// [`prepare_gather_indices`] and passes them here, so MLX receives
    /// arrays that are already `uint32` and already broadcast and adds no node
    /// of its own (issue #1713). The values are the ones MLX would have
    /// synthesized, so the kernel sees identical inputs. `lhs = None` keeps
    /// MLX's default.
    ///
    /// `lhs` must be `None` when `sorted` is true. Upstream builds the
    /// primitive with `right_sorted = sorted_indices && !lhs_indices`, so an
    /// explicit lhs, identity or not, takes every backend off its sorted MoE
    /// prefill kernel (issue #2241). [`SwitchGLU::forward`]'s sorted path
    /// therefore shares only the `uint32` ids.
    ///
    /// Used by: `SwitchLinear::forward`, `SwitchGLU::forward`,
    ///          `SwitchGLU::forward_with_expert_scales`,
    ///          `DeepSeekV4Moe` (`LimitedSwitchGlu::forward`),
    ///          `DeepSeekV3` (`FloatSwitchGLU::forward`)
    pub(crate) fn forward_indexed(
        &self,
        x: &MlxArray,
        lhs: Option<&MlxArray>,
        indices: &MlxArray,
        sorted: bool,
    ) -> UniquePtr<MlxArray> {
        debug_assert!(
            !(sorted && lhs.is_some()),
            "an explicit lhs_indices clears right_sorted and loses the sorted MoE prefill \
             kernel on every backend (issue #2241); pass None with sorted = true"
        );
        // Null selects MLX's default. Otherwise it borrows `lhs`, which lives
        // for the whole call, so the FFI calls below never see a dangling
        // pointer.
        let lhs_ptr: *const MlxArray = match lhs {
            Some(l) => l as *const MlxArray,
            None => std::ptr::null(),
        };
        match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                mode,
                inv_global_scale,
                native_global_scale,
                ..
            } => {
                if sorted
                    && let Some(plane) = self.mxfp4_expert_plane()
                    && plane.uses_grouped_w4a4()
                    && let Some(grouped) = plane.forward(x, indices)
                {
                    match grouped {
                        Ok(out) => return out,
                        Err(err) => warn_grouped_mxfp4_fallback(&err),
                    }
                }
                let biases_ptr: *const MlxArray = match biases {
                    Some(b) => b.as_ref().unwrap() as *const MlxArray,
                    None => std::ptr::null(),
                };
                // Validated at load against MLX's preconditions (nvfp4,
                // `[num_experts]` f32, a GPU stream), so this cannot throw.
                let native_ptr: *const MlxArray = match native_global_scale {
                    Some(g) => g.as_ref().unwrap() as *const MlxArray,
                    None => std::ptr::null(),
                };
                let out = unsafe {
                    mlxcel_core::gather_qmm(
                        x,
                        weight,
                        scales,
                        biases_ptr,
                        lhs_ptr,
                        indices as *const _,
                        true,
                        *group_size,
                        *bits,
                        sorted,
                        mode,
                        native_ptr,
                    )
                };
                match inv_global_scale {
                    Some(scale) => apply_expert_global_scale(out, scale, indices),
                    None => out,
                }
            }
            Self::Regular { weight } => {
                // Python: gather_mm(x, weight.swapaxes(-1, -2), rhs_indices=indices)
                let wt = mlxcel_core::swap_axes(weight, -1, -2);
                unsafe { mlxcel_core::gather_mm(x, &wt, lhs_ptr, indices as *const _, sorted) }
            }
        }
    }

    /// Load an expert plane whose family declares no quantization mode.
    ///
    /// Affine planes carry zero-point `.biases` and float scales. A plane with
    /// `uint8` scales and no biases is block-float (MLX stores E8M0 / E4M3
    /// scales as bytes), and its mode and group size follow from the shapes
    /// alone ([`infer_block_float_layout`]), the way
    /// `UnifiedLinear::from_weights` infers a dense linear's mode. That is
    /// what lets an mlx-lm `nvfp4` export of a family that only threads
    /// `group_size` / `bits` (OLMoE, Qwen2-MoE, Qwen3-MoE, ...) load at all
    /// (issue #2351); before, such a plane was declared affine and refused for
    /// its missing biases. Anything else stays affine, so an affine plane that
    /// lost its biases is still refused as before.
    pub fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        Self::load(weights, prefix, group_size, bits, None)
    }

    /// Expose the quantized triple (weight, scales, biases, group_size,
    /// bits, mode) for callers that want to drive a fused compile path
    /// over several `SwitchLinear`s (e.g. SwitchGeGLU gate/up/down
    /// compiled into one graph). Returns `None` for the non-quantized
    /// `Regular` variant or when biases are absent (the fused compile
    /// currently requires affine biases).
    pub fn quantized_parts(&self) -> Option<QuantizedSwitchLinearRef<'_>> {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases: Some(biases),
                group_size,
                bits,
                mode,
                // The fused compile paths have no slot for either per-expert
                // scale, so a plane that carries one must stay on `forward`.
                inv_global_scale: None,
                native_global_scale: None,
                ..
            } => Some(QuantizedSwitchLinearRef {
                weight,
                scales,
                biases,
                group_size: *group_size,
                bits: *bits,
                mode: mode.as_str(),
            }),
            _ => None,
        }
    }
}

/// Borrowed view over a `SwitchLinear::Quantized` with biases present,
/// used to drive fused compile paths over several quantized switch
/// linears without moving the originals.
pub struct QuantizedSwitchLinearRef<'a> {
    pub weight: &'a UniquePtr<MlxArray>,
    pub scales: &'a UniquePtr<MlxArray>,
    pub biases: &'a UniquePtr<MlxArray>,
    pub group_size: i32,
    pub bits: i32,
    pub mode: &'a str,
}

impl SwitchLinear {
    /// The bit width of a quantized stack, `None` for a dense one.
    ///
    /// Used by: Qwen3Next's block-float expert stacks
    /// (`qwen3_next::SwitchLinear::quantized_bits`, read by Qwen4-Exp for
    /// issue #4336).
    pub fn quantized_bits(&self) -> Option<i32> {
        match self {
            Self::Quantized { bits, .. } => Some(*bits),
            Self::Regular { .. } => None,
        }
    }

    /// The stack's logical `[experts, out_features, in_features]`; a packed
    /// stack reports the input width it dequantizes to. All zero for a stack
    /// that is not 3-D, which no config matches.
    ///
    /// Used by: [`SwitchGLU::check_shapes`]
    fn logical_shape(&self) -> [i32; 3] {
        let (weight, packed) = match self {
            Self::Quantized {
                weight,
                scales,
                group_size,
                ..
            } => (weight, Some((scales, *group_size))),
            Self::Regular { weight } => (weight, None),
        };
        let shape = mlxcel_core::array_shape(weight);
        let [experts, out_features, stored] = shape[..] else {
            return [0; 3];
        };
        let in_features = packed.map_or(stored, |(scales, group_size)| {
            mlxcel_core::array_shape(scales)
                .last()
                .map_or(0, |groups| groups.saturating_mul(group_size))
        });
        [experts, out_features, in_features]
    }

    /// Check the stack's input width against the config's `in_features`
    /// (issue #3457), as `UnifiedLinear::check_input_width` does for a
    /// dense projection: a mismatch would abort inside `gather_qmm` /
    /// `gather_mm` at the first routed forward pass.
    ///
    /// Used by: [`SwitchGLU::check_input_widths`], [`SwitchGLU::check_shapes`],
    /// `LimitedSwitchGlu::check_input_widths` (DeepSeekV4, DeepSeekV4.1)
    pub fn check_input_width(&self, label: &str, in_features: usize) -> Result<(), String> {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                mode,
                ..
            } => {
                let w_shape = mlxcel_core::array_shape(weight);
                let s_shape = mlxcel_core::array_shape(scales);
                let b_shape = biases.as_ref().map(|b| mlxcel_core::array_shape(b));
                let shapes = mlxcel_core::layers::QuantizedTensorShapes {
                    weight: &w_shape,
                    scales: &s_shape,
                    biases: b_shape.as_deref(),
                };
                mlxcel_core::layers::validate_quantized_packing(
                    label,
                    &shapes,
                    in_features,
                    *group_size,
                    *bits,
                    mode,
                )
                .map_err(|e| format!("{label}.weight: input width check failed: {e}"))
            }
            Self::Regular { weight } => {
                let shape = mlxcel_core::array_shape(weight);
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

    pub fn from_weights_with_mode(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Result<Self, String> {
        Self::load(weights, prefix, group_size, bits, Some(mode))
    }

    /// Shared body of [`Self::from_weights`] (`mode = None`, inferred from the
    /// tensors) and [`Self::from_weights_with_mode`].
    fn load(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        mode: Option<&str>,
    ) -> Result<Self, String> {
        // The bare on-disk key is mlx-lm's native tensor scale only when the
        // config flags the layer, and `apply_native_global_scale_flags` has
        // then already moved it to the resolved key. One still sitting here
        // was never flagged, and guessing its meaning is how a `max|w|` scale
        // ends up multiplied into the output instead of divided by 2688
        // (issue #2351), so it fails the load instead.
        if weights.contains_key(&format!("{prefix}.global_scale")) {
            return Err(format!(
                "{prefix}.global_scale is present, but the checkpoint's config.json does not \
                 declare \"global_scale\": true on the `quantization` entry for {prefix}. mlx-lm \
                 writes that flag next to every per-expert NVFP4 tensor scale it exports, and the \
                 scale cannot be applied without knowing its meaning; re-export the model with a \
                 current mlx-lm or add the flag to the layer's quantization entry"
            ));
        }

        // Pre-stacked layout: `{prefix}.weight` (plus optional `.scales`/`.biases`)
        // already holds every expert in one `[num_experts, ...]` tensor.
        if let Some(weight) = weights.get(&format!("{}.weight", prefix)) {
            let weight = mlxcel_core::copy(weight);
            let scales = weights
                .get(&format!("{}.scales", prefix))
                .map(|w| mlxcel_core::copy(w));
            // biases may not exist for mxfp4/nvfp4/mxfp8 modes
            let biases = weights
                .get(&format!("{}.biases", prefix))
                .map(|w| mlxcel_core::copy(w));
            // Per-expert output multiplier emitted in process by the
            // compressed-tensors NVFP4 transcode (issue #1347) or stacked from
            // ModelOpt `weight_scale_2` sidecars (issue #2351).
            let inv_global_scale = weights
                .get(&format!("{prefix}.{INV_GLOBAL_SCALE_LEAF}"))
                .map(|w| mlxcel_core::copy(w));
            // MLX-native tensor scale, resolved from the config flag.
            let native_global_scale = weights
                .get(&format!("{prefix}.{NATIVE_GLOBAL_SCALE_LEAF}"))
                .map(|w| mlxcel_core::copy(w));
            // Static routed-activation calibration is consumed by the
            // enclosing SwitchGLU adapter, not by one projection. Keep it in
            // the common parts bundle so the numbered-expert materializer can
            // carry the same leaf without inventing a parallel return type.
            let input_scale = weights
                .get(&format!("{prefix}.input_scale"))
                .map(|w| mlxcel_core::copy(w));
            let parts = StackedParts {
                weight,
                scales,
                biases,
                inv_global_scale,
                native_global_scale,
                input_scale,
            };
            refuse_unstacked_expert_sidecars(weights, prefix, &parts)?;
            let (mode, group_size) = resolve_mode(mode, &parts, group_size);
            return Self::from_stacked_parts(weights, prefix, parts, group_size, bits, mode);
        }

        // Per-expert layout: `{root}.experts.{idx}.{proj}.{weight,scales,biases}`.
        // Some mlx-lm checkpoints (e.g. Qwen2-MoE / Qwen1.5-MoE) ship the experts
        // unstacked under `experts.{idx}` rather than as a single `switch_mlp`
        // tensor. Stack them here so the gather paths see the same `[num_experts,
        // ...]` layout as the pre-stacked checkpoints. This branch only runs when
        // the pre-stacked tensor is absent, so it never changes behavior for an
        // already-loadable checkpoint. No declared expert count is available at
        // this generic call site, so the shortfall cross-check is skipped
        // (`None`); callers that do carry one (DeepSeek v1) pass it through.
        if let Some(parts) = stack_individual_expert_parts(weights, prefix)? {
            refuse_unstacked_expert_sidecars(weights, prefix, &parts)?;
            let (mode, group_size) = resolve_mode(mode, &parts, group_size);
            return Self::from_stacked_parts(weights, prefix, parts, group_size, bits, mode);
        }

        Err(format!("Missing weight: {}", prefix))
    }

    /// Build a `SwitchLinear` from a stacked `[num_experts, ...]` weight (plus
    /// optional scales/biases). Present scales select the quantized path and the
    /// per-tensor bit width is inferred from the packed-weight and scales shapes;
    /// absent scales select the non-quantized `Regular` path.
    ///
    /// This is the one quantized loader that does **not** go through
    /// `reconcile_quantization_layout`, so it carries its own guards (issue
    /// #929). The MoE path reaches MLX through `gather_qmm`, which shares
    /// `extract_quantized_matmul_dims` (and therefore the `w.shape(-1) * 32 /
    /// bits` division) with the dense `quantized_matmul` path, so a declared
    /// `group_size` of 0 or a `bits` outside `1..=32` aborts the process at the
    /// first routed forward pass exactly as it would for a dense projection.
    /// Guarding only the reconciler would have left every quantized MoE
    /// checkpoint exposed. The declared `mode` is bounded here for the same
    /// reason (issue #973): `SwitchLinear::from_weights` hardcodes `"affine"`,
    /// but `from_weights_with_mode` is `pub` and takes an unbounded `&str`.
    fn from_stacked_parts(
        weights: &WeightMap,
        prefix: &str,
        parts: StackedParts,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Result<Self, String> {
        let StackedParts {
            weight,
            scales,
            biases,
            inv_global_scale,
            native_global_scale,
            input_scale: _,
        } = parts;
        match scales {
            Some(scales) => {
                // Bound the declared pair before anything derived from it is
                // stored on the layer. `group_size` is never inferred on this
                // path, so a declared 0 would otherwise zero the denominator
                // below, skip inference entirely, and be handed to the kernel.
                mlxcel_core::layers::validate_quantization_params(group_size, bits)
                    .map_err(|e| format!("{prefix}: {e}"))?;

                // Same for the declared mode, which is stored verbatim below and
                // handed to `gather_qmm` on every routed forward pass (issue
                // #973). The bias-presence half of this is MLX's own
                // `validate_mode_with_type` precondition, so it can only refuse
                // a load that was already going to abort.
                mlxcel_core::layers::validate_quantization_biases(mode, biases.is_some())
                    .map_err(|e| format!("{prefix}: {e}"))?;
                // And a mode the running backend has no kernel for is refused
                // here rather than aborting in `gather_qmm` (issue #1806).
                mlxcel_core::layers::validate_quantization_mode_for_running_backend(mode)
                    .map_err(|e| format!("{prefix}: {e}"))?;

                // Infer the actual bit width from the packed weight and scales
                // shapes (group_size fixed): mixed-precision checkpoints such as
                // dots.llm1 quantize some expert projections at 6-bit while the
                // model default is 4-bit, so the passed `bits` is only the
                // default. The invariant is `packed_in * 32 == bits * num_groups *
                // group_size`.
                let w_shape = mlxcel_core::array_shape(&weight);
                let s_shape = mlxcel_core::array_shape(&scales);
                // `gather_qmm` indexes scales by expert and output row, and MLX
                // checks neither axis, so a short one reads past the scales
                // buffer (issue #3457).
                let b_shape = biases.as_ref().map(|b| mlxcel_core::array_shape(b));
                mlxcel_core::layers::check_scales_leading_axes(
                    prefix,
                    &w_shape,
                    &s_shape,
                    b_shape.as_deref(),
                )?;
                let packed_in = *w_shape.last().unwrap_or(&0);
                let num_groups = *s_shape.last().unwrap_or(&0);

                // A zero or absent last axis on either tensor used to be treated
                // as "no layout signal, trust the caller", which let a plane of
                // shape [E, out, 0] satisfy every arithmetic check below (0 == 0)
                // and then abort inside `extract_quantized_matmul_dims` on the
                // inner-dimension comparison. Present `.scales` means a real
                // quantized tensor, so both axes must be real.
                if packed_in < 1 || num_groups < 1 {
                    return Err(format!(
                        "{prefix}: stacked expert weight {w_shape:?} and scales {s_shape:?} must \
                         both carry a positive last axis; a zero-length packed axis describes no \
                         input width and aborts inside gather_qmm rather than failing at load"
                    ));
                }

                // i64 throughout: `group_size` is bounded above by the guard, but
                // `num_groups * group_size` is still a config-influenced multiply
                // in a load path, and an unchecked i32 version wraps in release
                // and panics in an overflow-checked build.
                let denom = i64::from(num_groups) * i64::from(group_size);
                let packed_bits = i64::from(packed_in) * 32;
                let effective_bits = if denom > 0 && packed_bits % denom == 0 {
                    let inferred = packed_bits / denom;
                    if (2..=8).contains(&inferred) {
                        i32::try_from(inferred).unwrap_or(bits)
                    } else {
                        bits
                    }
                } else {
                    bits
                };

                // 1-bit dense linears and embeddings run on mlxcel's own
                // kernels (issue #1370), but expert stacks go through MLX's
                // `gather_qmm`, which has no 1-bit kernel and would abort at
                // the first routed forward pass. No public checkpoint ships a
                // 1-bit expert stack, so refuse it at load.
                if effective_bits == 1 {
                    return Err(format!(
                        "{prefix}: 1-bit quantization is supported for dense linears and \
                         embeddings only; 1-bit MoE expert stacks (gather_qmm) are not supported"
                    ));
                }

                // The fallback above keeps the declared `bits` whenever the
                // shapes solve to something outside the supported widths, which
                // stores a triple MLX will reject. Refuse it here instead, using
                // MLX's own predicate from `validate_quantized_input` so this
                // fires exactly when the kernel would have thrown.
                let described = packed_bits / i64::from(effective_bits);
                if described != denom {
                    return Err(format!(
                        "{prefix}: stacked expert weight {w_shape:?} and scales {s_shape:?} \
                         describe an input width of {described} at {effective_bits}-bit, but \
                         {num_groups} groups at group_size {group_size} describe {denom}. MLX \
                         checks exactly this in extract_quantized_matmul_dims before gather_qmm \
                         and throws on a mismatch, and that throw crosses the cxx bridge as an \
                         uncatchable abort at the first routed forward pass rather than a load \
                         error."
                    ));
                }

                // `validate_quantized_input` throws on a `biases` whose shape
                // differs from `scales` as well, on the same infallible path.
                if let Some(biases) = biases.as_ref() {
                    let b_shape = mlxcel_core::array_shape(biases);
                    if b_shape != s_shape {
                        return Err(format!(
                            "{prefix}: stacked expert biases {b_shape:?} must have the same shape \
                             as the scales {s_shape:?}; MLX rejects a mismatch by throwing, which \
                             crosses the cxx bridge as an uncatchable abort at the first routed \
                             forward pass"
                        ));
                    }
                }

                // Both per-expert scales are indexed by the same expert ids the
                // routed `gather_qmm` uses, so each must carry exactly one entry
                // per stacked expert; anything else is a corrupted transcode
                // that `take` would turn into an out-of-range read, or a shape
                // MLX's `gather_qmm` throws on mid-generation.
                let num_experts = w_shape.first().copied().unwrap_or(0);
                for (scale, what) in [
                    (&inv_global_scale, "output multiplier"),
                    (&native_global_scale, "NVFP4 global_scale"),
                ] {
                    if let Some(scale) = scale.as_ref() {
                        let g_shape = mlxcel_core::array_shape(scale);
                        if w_shape.len() != 3 || g_shape.len() != 1 || g_shape[0] != num_experts {
                            return Err(format!(
                                "{prefix}: per-expert {what} {g_shape:?} must be a rank-1 vector \
                                 with one entry per stacked expert ({num_experts}) of a \
                                 [num_experts, out, in] stack {w_shape:?}"
                            ));
                        }
                    }
                }
                // Last of the plane checks, so a shape or mode problem keeps
                // its more specific error (issue #4119).
                check_expert_plane_dtypes(prefix, &weight, &scales, biases.is_some())?;
                let native_global_scale = match native_global_scale {
                    Some(scale) => {
                        if inv_global_scale.is_some() {
                            return Err(format!(
                                "{prefix}: carries both an MLX-native NVFP4 global_scale and a \
                                 post-matmul expert multiplier; the two describe different \
                                 exports and cannot both apply"
                            ));
                        }
                        Some(validate_native_global_scale(prefix, mode, scale)?)
                    }
                    None => None,
                };

                Ok(Self::Quantized {
                    mx_site: if mode == "mxfp4" {
                        Some((
                            mlxcel_core::fp4_runtime::Site::new(prefix),
                            expert_bank_disposition(weights, prefix, w_shape[0])?,
                        ))
                    } else {
                        None
                    },
                    weight,
                    scales,
                    biases,
                    group_size,
                    bits: effective_bits,
                    mode: mode.to_string(),
                    inv_global_scale,
                    native_global_scale,
                })
            }
            None => {
                if inv_global_scale.is_some() || native_global_scale.is_some() {
                    return Err(format!(
                        "{prefix}: a per-expert global scale is only meaningful next to \
                         quantized `.scales`; the stacked weight carries none"
                    ));
                }
                refuse_cpu_half_expert_plane(prefix, &weight)?;
                Ok(Self::Regular { weight })
            }
        }
    }
}

/// The tensors of one stacked expert projection, as read from the weight map.
pub(crate) struct StackedParts {
    pub(crate) weight: UniquePtr<MlxArray>,
    pub(crate) scales: Option<UniquePtr<MlxArray>>,
    pub(crate) biases: Option<UniquePtr<MlxArray>>,
    pub(crate) inv_global_scale: Option<UniquePtr<MlxArray>>,
    pub(crate) native_global_scale: Option<UniquePtr<MlxArray>>,
    /// Optional expert-order static activation calibration. SwitchLinear does
    /// not consume it; the enclosing routed adapter reads the materialized
    /// `{prefix}.input_scale` from the weight map.
    pub(crate) input_scale: Option<UniquePtr<MlxArray>>,
}

/// In-process key of the per-expert post-matmul multiplier,
/// `{prefix}.inv_global_scale`. Produced by the Laguna compressed-tensors
/// transcode and by [`stack_expert_leaf`] from ModelOpt sidecars, so it can
/// never collide with the `.global_scale` key mlx-lm writes (issue #2351).
pub(crate) const INV_GLOBAL_SCALE_LEAF: &str = "inv_global_scale";

/// In-process key of an MLX-native per-expert NVFP4 tensor scale,
/// `{prefix}.native_global_scale`. Only [`apply_native_global_scale_flags`]
/// writes it, from a `{prefix}.global_scale` tensor whose layer the config
/// flags with `"global_scale": true`; a checkpoint that ships the key itself
/// is refused there (issue #2351).
pub(crate) const NATIVE_GLOBAL_SCALE_LEAF: &str = "native_global_scale";

/// Resolve mlx-lm's per-expert NVFP4 tensor scales against the config that
/// declares them (issue #2351).
///
/// mlx-lm records `"global_scale": true` on the `quantization` entry of every
/// switch layer it quantized with a tensor scale, next to the
/// `{path}.global_scale` tensor it saved. For each flagged path this moves that
/// tensor to `{path}.native_global_scale`, the only key `SwitchLinear` hands to
/// `gather_qmm`. The decision is the config's, not the key's: a flag with no
/// tensor fails the load here, a `.global_scale` tensor at a switch prefix
/// that was not flagged fails it in `SwitchLinear`, and a checkpoint that
/// ships the resolved key itself fails it here. Runs on the file's keys before
/// any family sanitizer, so the per-layer paths mlx-lm wrote still match.
///
/// Reads the top-level and `text_config` `quantization` and
/// `quantization_config` objects (mlx-lm writes both, identical).
///
/// Used by: `load_text_weights` and `sanitize_gemma4_nvfp4_weights`
/// (`src/models/sanitize.rs`), and `resolve_and_sanitize_gemma4_unified_weights`
/// (`src/loading/vlm_gemma_unified.rs`)
pub(crate) fn apply_native_global_scale_flags(
    weights: &mut WeightMap,
    config: Option<&serde_json::Value>,
) -> Result<(), String> {
    resolve_native_global_scale_flags(weights, config, false)
}

/// [`apply_native_global_scale_flags`] for a map that may hold only part of
/// the checkpoint (issue #2444): a flagged path with neither its `.weight` nor
/// its `.global_scale` in the map was filtered out and is skipped rather than
/// reported as an incomplete export. A flagged path whose `.weight` is present
/// without the scale still fails the load.
///
/// Used by: `finish_vlm_weights_common` (`src/loading/vlm.rs`), the tail of
/// both the full and the filtered VLM weight loaders
pub(crate) fn apply_native_global_scale_flags_to_subset(
    weights: &mut WeightMap,
    config: Option<&serde_json::Value>,
) -> Result<(), String> {
    resolve_native_global_scale_flags(weights, config, true)
}

fn resolve_native_global_scale_flags(
    weights: &mut WeightMap,
    config: Option<&serde_json::Value>,
    subset: bool,
) -> Result<(), String> {
    let suffix = format!(".{NATIVE_GLOBAL_SCALE_LEAF}");
    if let Some(key) = weights.keys().find(|k| k.ends_with(&suffix)) {
        return Err(format!(
            "{key}: `{NATIVE_GLOBAL_SCALE_LEAF}` is the loader's own name for a resolved NVFP4 \
             tensor scale and cannot come from a checkpoint; mlx-lm saves the tensor as \
             `.global_scale` and flags its layer with \"global_scale\": true"
        ));
    }
    let Some(config) = config else {
        return Ok(());
    };
    let mut flagged: Vec<String> = Vec::new();
    let null = serde_json::Value::Null;
    let text_config = config.get("text_config").unwrap_or(&null);
    for root in [config, text_config] {
        for key in ["quantization", "quantization_config"] {
            let Some(entries) = root.get(key).and_then(|q| q.as_object()) else {
                continue;
            };
            for (path, entry) in entries {
                let is_flagged = entry
                    .get("global_scale")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                if is_flagged && !flagged.contains(path) {
                    flagged.push(path.clone());
                }
            }
        }
    }
    for path in flagged {
        if subset
            && !weights.contains_key(&format!("{path}.global_scale"))
            && !weights.contains_key(&format!("{path}.weight"))
        {
            continue;
        }
        let Some(scale) = weights.remove(&format!("{path}.global_scale")) else {
            return Err(format!(
                "config.json declares \"global_scale\": true on the quantization entry for \
                 {path}, but the checkpoint has no {path}.global_scale tensor; the export is \
                 incomplete"
            ));
        };
        // gather_qmm applies the scale to an expert stack only; a flagged
        // dense linear would load with its scale renamed and never read.
        if let Some(weight) = weights.get(&format!("{path}.weight")) {
            let rank = mlxcel_core::array_shape(weight).len();
            if rank != 3 {
                return Err(format!(
                    "config.json declares \"global_scale\": true on {path}, whose weight is \
                     rank {rank}; MLX applies a per-expert NVFP4 tensor scale to a \
                     [num_experts, out, in] expert stack only"
                ));
            }
        }
        weights.insert(format!("{path}.{NATIVE_GLOBAL_SCALE_LEAF}"), scale);
    }
    Ok(())
}

/// Check an MLX-native tensor scale against the preconditions MLX's
/// `gather_qmm` enforces by throwing, so a bad one fails the load rather than
/// aborting the first routed forward pass (issue #2351). Returns it as f32,
/// the only dtype MLX takes.
fn validate_native_global_scale(
    prefix: &str,
    mode: &str,
    scale: UniquePtr<MlxArray>,
) -> Result<UniquePtr<MlxArray>, String> {
    if mode != "nvfp4" {
        return Err(format!(
            "{prefix}: a per-expert NVFP4 global_scale needs the nvfp4 quantization mode, but \
             the plane loads as {mode:?}; MLX's gather_qmm accepts a tensor scale for nvfp4 only"
        ));
    }
    let backend = mlxcel_core::hardware::gpu_backend_kind();
    let gpu = mlxcel_core::default_device_is_gpu();
    // ROCm's GatherQMM applies the per-expert scale since lablup/mlxcel#2617.
    let supported = matches!(
        backend,
        mlxcel_core::hardware::GpuBackendKind::Metal
            | mlxcel_core::hardware::GpuBackendKind::Cuda
            | mlxcel_core::hardware::GpuBackendKind::Rocm
    );
    if !gpu || !supported {
        let device = if gpu { "GPU" } else { "CPU" };
        return Err(format!(
            "{prefix}: per-expert NVFP4 global_scale planes run only on the Metal, CUDA and ROCm \
             GPU backends, and this process runs on the {} backend ({device} stream); MLX's \
             gather_qmm refuses the tensor scale elsewhere",
            backend.display_name()
        ));
    }
    if mlxcel_core::array_dtype(&scale) == mlxcel_core::dtype::FLOAT32 {
        Ok(scale)
    } else {
        Ok(mlxcel_core::astype(&scale, mlxcel_core::dtype::FLOAT32))
    }
}

/// Refuse a bias-free block-float plane whose ModelOpt per-expert
/// `weight_scale_2` sidecars were left behind by a family stacking loop that
/// only knows `weight` / `scales` / `biases` (issue #2351).
///
/// `load_text_weights` repacks ModelOpt NVFP4 triplets for every text family,
/// leaving one `[1]` multiplier per expert at `{root}.experts.{e}.{proj}.global_scale`.
/// Only the loops that use [`EXPERT_PLANE_LEAVES`] carry it into
/// `inv_global_scale`; the others (OLMoE, dots1, Solar Open, ...) stack the
/// codes and E4M3 block scales and leave the sidecar unread, and the plane
/// then loads as plain nvfp4 with every routed expert off by its
/// `weight_scale_2`. That is silent wrong output where the checkpoint used to
/// fail to load, so a plane without a multiplier that still has per-expert
/// sidecars under its MoE block fails the load instead. The scan only runs
/// for bias-free `uint8`-scale planes that carry neither global scale.
fn refuse_unstacked_expert_sidecars(
    weights: &WeightMap,
    prefix: &str,
    parts: &StackedParts,
) -> Result<(), String> {
    if parts.inv_global_scale.is_some()
        || parts.native_global_scale.is_some()
        || parts.biases.is_some()
    {
        return Ok(());
    }
    let Some(scales) = parts.scales.as_ref() else {
        return Ok(());
    };
    if mlxcel_core::array_dtype(scales) != dtype::UINT8 {
        return Ok(());
    }
    // `{root}.{container}.{proj}`, e.g. `model.layers.0.mlp.switch_mlp.gate_proj`.
    let Some(root) = prefix.rsplitn(3, '.').nth(2) else {
        return Ok(());
    };
    let lead = format!("{root}.");
    let orphan = weights.keys().find(|k| {
        k.ends_with(".global_scale")
            && k.contains(".experts.")
            && k.strip_prefix(&lead).is_some_and(|rest| {
                rest.split('.')
                    .any(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()))
            })
    });
    match orphan {
        Some(key) => Err(format!(
            "{prefix}: the stacked NVFP4 expert plane carries no per-expert output multiplier, \
             but {key} (a ModelOpt weight_scale_2 sidecar) was left unstacked; this family's \
             expert stacking drops it, and loading without it would scale every routed expert \
             output wrong"
        )),
        None => Ok(()),
    }
}

/// The block-float layout a bias-free expert plane with `uint8` scales
/// describes, as `(mode, group_size)`, from the packed-weight and scales
/// widths alone.
///
/// MLX packs `in * bits / 32` words per row and stores `in / group_size`
/// scales, so `words / groups = bits * group_size / 32` is 2 for nvfp4
/// (4-bit, groups of 16), 4 for mxfp4 (4-bit, 32) and 8 for mxfp8 (8-bit,
/// 32), and those are the only bias-free modes MLX has. `None` for float
/// scales or any other ratio, which the caller leaves on the affine path to
/// refuse.
///
/// Used by: [`resolve_mode`], and Raon1Mini's and Raon1Nano's dense linears
/// and `lm_head` (`raon1_mini_quant::linear`)
pub(crate) fn infer_block_float_layout(
    weight: &MlxArray,
    scales: &MlxArray,
) -> Option<(&'static str, i32)> {
    if mlxcel_core::array_dtype(scales) != mlxcel_core::dtype::UINT8 {
        return None;
    }
    let words = *mlxcel_core::array_shape(weight).last()?;
    let groups = *mlxcel_core::array_shape(scales).last()?;
    if groups < 1 || words % groups != 0 {
        return None;
    }
    match words / groups {
        2 => Some(("nvfp4", 16)),
        4 => Some(("mxfp4", 32)),
        8 => Some(("mxfp8", 32)),
        _ => None,
    }
}

/// The mode and group size a plane loads with: the caller's declaration when
/// there is one, otherwise affine unless the tensors are bias-free block-float
/// ([`SwitchLinear::from_weights`]).
fn resolve_mode<'a>(
    declared: Option<&'a str>,
    parts: &StackedParts,
    group_size: i32,
) -> (&'a str, i32) {
    if let Some(mode) = declared {
        return (mode, group_size);
    }
    match parts.scales.as_ref() {
        Some(scales) if parts.biases.is_none() => {
            infer_block_float_layout(&parts.weight, scales).unwrap_or(("affine", group_size))
        }
        _ => ("affine", group_size),
    }
}

/// The per-expert leaves a stacking loop collects from
/// `experts.{e}.{proj}.{leaf}`, in order. `global_scale` is the ModelOpt
/// `weight_scale_2` sidecar the NVFP4 repack leaves on each expert plane
/// (issue #2351); [`stack_expert_leaf`] stores it under
/// [`INV_GLOBAL_SCALE_LEAF`]. `input_scale` is optional static activation
/// calibration and is flattened into an expert-order f32 vector.
pub(crate) const EXPERT_PLANE_LEAVES: [&str; 5] =
    ["weight", "scales", "biases", "global_scale", "input_scale"];

/// Stack one leaf of every expert's projection into a `[num_experts, ...]`
/// tensor and name the key it belongs under, so the family stacking loops
/// (DeepSeek-V3, Mistral 4, PhiMoE) and [`stack_individual_experts`] share
/// one rule for the scale sidecar instead of each growing a fourth suffix.
///
/// `weight` / `scales` / `biases` are stacked as they are. The `global_scale`
/// sidecar is a one-element post-matmul multiplier per expert: each part is
/// flattened and the parts concatenated into a `[num_experts]` f32 vector
/// stored as `inv_global_scale`. Concatenating rather than stacking means a
/// malformed part changes the length, which `SwitchLinear`'s per-expert shape
/// check refuses, instead of making `stack` throw across the bridge.
///
/// Every pointer must point at a live array; the result keeps its inputs
/// alive on its own (the C++ shims copy each refcounted handle).
pub(crate) fn stack_expert_leaf(
    leaf: &str,
    parts: &[*const MlxArray],
) -> (&'static str, UniquePtr<MlxArray>) {
    match leaf {
        "global_scale" | "input_scale" => {
            let flat: Vec<UniquePtr<MlxArray>> = parts
                .iter()
                .map(|p| {
                    // SAFETY: the caller passes pointers into a live weight map.
                    let part = unsafe { &**p };
                    mlxcel_core::reshape(&mlxcel_core::astype(part, dtype::FLOAT32), &[-1])
                })
                .collect();
            let refs: Vec<&MlxArray> = flat
                .iter()
                .map(|a| a.as_ref().expect("reshape returns an array"))
                .collect();
            let output = if leaf == "global_scale" {
                INV_GLOBAL_SCALE_LEAF
            } else {
                "input_scale"
            };
            (output, mlxcel_core::concatenate_many(&refs, 0))
        }
        "weight" => ("weight", mlxcel_core::stack(parts, 0)),
        "scales" => ("scales", mlxcel_core::stack(parts, 0)),
        "biases" => ("biases", mlxcel_core::stack(parts, 0)),
        other => panic!("stack_expert_leaf: {other} is not one of EXPERT_PLANE_LEAVES"),
    }
}

/// Refuse per-expert parts of one leaf that disagree in shape or dtype, before
/// they reach `mlxcel_core::stack`. That FFI is not fallible, so MLX's
/// `[stack]` shape exception would terminate the process instead of failing
/// the load (issue #3297). `parts` pairs each expert index with its tensor;
/// the first part is the reference, and `key(e)` names expert `e`'s tensor in
/// the error.
///
/// Used by: [`drain_numbered_expert_planes_tracked`],
/// [`stack_individual_experts_with_count`], and the family-local expert
/// stacking in DeepSeek-V3, Mistral4, PhiMoE, OLMoE, MiMo-V2 and Mellum
/// (issue #3320)
pub(crate) fn refuse_mismatched_expert_parts(
    parts: &[(usize, &MlxArray)],
    key: impl Fn(usize) -> String,
) -> Result<(), String> {
    let Some(&(first, reference)) = parts.first() else {
        return Ok(());
    };
    let want_shape = mlxcel_core::array_shape(reference);
    let want_dtype = mlxcel_core::array_dtype(reference);
    for &(expert, part) in &parts[1..] {
        let shape = mlxcel_core::array_shape(part);
        let dtype = mlxcel_core::array_dtype(part);
        if shape != want_shape || dtype != want_dtype {
            return Err(format!(
                "{}: expert {expert} has shape {shape:?} (dtype {dtype}), but expert {first} \
                 ({}) has shape {want_shape:?} (dtype {want_dtype}); every expert's plane must \
                 match before the experts are stacked",
                key(expert),
                key(first),
            ));
        }
    }
    Ok(())
}

/// Static activation calibration is optional. Return false for a partial,
/// non-scalar, non-finite or wholly-zero expert bank so callers drop only the
/// calibration and keep otherwise valid W4A16 weights. Zero entries inside a
/// bank are allowed: calibration may never have routed tokens to that expert.
pub(crate) fn expert_input_scale_bank_usable(parts: &[(usize, &MlxArray)], experts: usize) -> bool {
    use mlxcel_core::dtype::{BFLOAT16, FLOAT16, FLOAT32};
    if parts.len() != experts || parts.iter().enumerate().any(|(slot, (e, _))| slot != *e) {
        return false;
    }
    if parts.iter().any(|(_, part)| {
        mlxcel_core::array_size(part) != 1
            || !matches!(mlxcel_core::array_dtype(part), FLOAT16 | BFLOAT16 | FLOAT32)
    }) {
        return false;
    }
    let scalars: Vec<UniquePtr<MlxArray>> = parts
        .iter()
        .map(|(_, part)| mlxcel_core::reshape(&mlxcel_core::astype(part, FLOAT32), &[1]))
        .collect();
    let refs: Vec<&MlxArray> = scalars
        .iter()
        .map(|scalar| scalar.as_ref().expect("scale is non-null"))
        .collect();
    let bank = mlxcel_core::concatenate_many(&refs, 0);
    mlxcel_core::eval(&bank);
    let values = mlxcel_core::utils::array_to_vec_f32(&bank);
    values
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0)
        && values.iter().any(|value| *value > 0.0)
}

/// Drain the numbered per-expert planes `{experts_root}.{e}.{src_proj}.{leaf}`
/// (`e` from 0 until an expert has no `weight`) out of `weights` and insert
/// each leaf, stacked over the experts, under `{stacked_prefix}.{leaf}`. A
/// no-op when expert 0 has no `weight`.
///
/// The leaves are [`EXPERT_PLANE_LEAVES`] through [`stack_expert_leaf`], so
/// the `global_scale` sidecar the NVFP4 repack leaves beside each expert's
/// plane (issue #2351) lands as `inv_global_scale`. A loop that stacks only
/// `weight` / `scales` / `biases` leaves the sidecar in the map, and
/// [`refuse_unstacked_expert_sidecars`] then refuses the load. A leaf only
/// some experts carry stacks shorter than `weight`, which `SwitchLinear`'s
/// shape checks refuse.
///
/// Returns `Err` naming the key, the expert index and both shapes when one
/// expert's `weight`, `scales` or `biases` differs in shape or dtype from the
/// first expert that carries the leaf (issue #3297). The sidecar is exempt:
/// it is flattened and concatenated, so a malformed one changes the vector's
/// length instead of aborting, and `SwitchLinear` refuses that. On `Err` the
/// drained planes are dropped; the load is failing anyway.
///
/// On a CUDA GPU every stacked leaf is evaluated before this returns, which
/// frees its per-expert sources ([`materialize_stacked_plane`], issue #4211);
/// a failed evaluation is an `Err` naming the stacked key. The caller owns
/// the flag across projections so partial failures also trigger cleanup.
///
/// Used by: the MoE stacking passes of Qwen3.5 (`qwen3_5::sanitize_weights`)
/// and Qwen3-Next (`Qwen3NextModel::sanitize_weights`), Gemma 4's
/// `stack_gemma4_per_expert_planes` (`src/models/sanitize.rs`), ERNIE 4.5 text
/// (`Ernie45MoeModel::prepare_checkpoint_weights`), Kolibri-1 (`kolibri1_weights::sanitize_weights`),
/// Flint, and Raon1Mini's ModelOpt NVFP4 experts (`raon1_mini_quant::sanitize_export`)
pub(crate) fn drain_numbered_expert_planes_tracked(
    weights: &mut WeightMap,
    experts_root: &str,
    src_proj: &str,
    stacked_prefix: &str,
    materialized: &mut bool,
) -> Result<(), String> {
    drain_expert_bank(
        weights,
        experts_root,
        src_proj,
        stacked_prefix,
        materialized,
        None,
    )
}

/// Qwen and Nemotron-H float switch layers lack a count check. Refuse a
/// partial bank before evaluating it, while allowing absent projection aliases.
pub(crate) fn drain_expert_bank(
    weights: &mut WeightMap,
    experts_root: &str,
    src_proj: &str,
    stacked_prefix: &str,
    materialized: &mut bool,
    expected: Option<usize>,
) -> Result<(), String> {
    let mut planes: [Vec<(usize, UniquePtr<MlxArray>)>; EXPERT_PLANE_LEAVES.len()] =
        Default::default();
    let mut expert = 0;
    while let Some(weight) = weights.remove(&format!("{experts_root}.{expert}.{src_proj}.weight")) {
        planes[0].push((expert, weight));
        for (slot, leaf) in EXPERT_PLANE_LEAVES.iter().enumerate().skip(1) {
            if let Some(part) =
                weights.remove(&format!("{experts_root}.{expert}.{src_proj}.{leaf}"))
            {
                planes[slot].push((expert, part));
            }
        }
        expert += 1;
    }
    if let Some(count) = expected
        && expert != 0
        && expert != count
    {
        let index = expert.min(count);
        let problem = if expert < count {
            "missing"
        } else {
            "unexpected"
        };
        return Err(format!(
            "{problem} {experts_root}.{index}.{src_proj}.weight: expected {count} experts, found {expert} contiguous weights"
        ));
    }
    let mut stacked_leaves = Vec::with_capacity(EXPERT_PLANE_LEAVES.len());
    for (leaf, parts) in EXPERT_PLANE_LEAVES.iter().zip(&planes) {
        if parts.is_empty() {
            continue;
        }
        let borrowed: Vec<(usize, &MlxArray)> = parts
            .iter()
            .map(|(e, part)| (*e, part.as_ref().expect("weight map holds no null handles")))
            .collect();
        // Never compact a sparse sidecar: row e must belong to expert e.
        // A leaf absent on every expert is optional (e.g. bias-free packs).
        if *leaf == "input_scale" && !expert_input_scale_bank_usable(&borrowed, expert) {
            continue;
        }
        if expected.is_some() && parts.len() != expert {
            let missing = parts
                .iter()
                .enumerate()
                .position(|(i, (e, _))| i != *e)
                .unwrap_or(parts.len());
            return Err(format!(
                "missing {experts_root}.{missing}.{src_proj}.{leaf}: expected {expert} entries, found {}",
                parts.len()
            ));
        }
        if !matches!(*leaf, "global_scale" | "input_scale") {
            refuse_mismatched_expert_parts(&borrowed, |e| {
                format!("{experts_root}.{e}.{src_proj}.{leaf}")
            })?;
        }
        let ptrs: Vec<*const MlxArray> = borrowed
            .iter()
            .map(|(_, part)| *part as *const MlxArray)
            .collect();
        stacked_leaves.push(stack_expert_leaf(leaf, &ptrs));
    }
    // The stacks hold their own handles. With these gone, evaluating a stack
    // frees its sources before the next leaf is read.
    drop(planes);
    for (leaf, stacked) in stacked_leaves {
        let key = format!("{stacked_prefix}.{leaf}");
        materialize_stacked_plane(&key, &stacked, materialized)?;
        weights.insert(key, stacked);
    }
    Ok(())
}

// Keep the same single-projection fixture callable against the upstream tree.
#[cfg(test)]
pub(crate) fn drain_numbered_expert_planes(
    weights: &mut WeightMap,
    experts_root: &str,
    src_proj: &str,
    stacked_prefix: &str,
) -> Result<(), String> {
    drain_numbered_expert_planes_tracked(
        weights,
        experts_root,
        src_proj,
        stacked_prefix,
        &mut false,
    )
}

/// Multiply a gathered expert output by the selected experts' global scales.
///
/// `out` is the `gather_qmm` result for `indices` (its leading axes equal the
/// index tensor's shape, followed by `[1, out_features]`), and `global_scale`
/// is the `[num_experts]` f32 sidecar. The selected scales are broadcast over
/// the trailing axes and applied in f32, then cast back so the expert stream
/// keeps its bf16/f16 dtype (the same shape as
/// `QuantizedWeight::apply_global_scale` on a dense linear).
///
/// Used by: `SwitchLinear::forward_indexed` (compressed-tensors NVFP4 experts)
fn apply_expert_global_scale(
    out: UniquePtr<MlxArray>,
    global_scale: &MlxArray,
    indices: &MlxArray,
) -> UniquePtr<MlxArray> {
    let out_dtype = mlxcel_core::array_dtype(&out);
    let out_rank = mlxcel_core::array_shape(&out).len();
    let idx_rank = mlxcel_core::array_shape(indices).len();
    let selected = mlxcel_core::take(global_scale, indices, 0);
    // One ExpandDims node for all trailing axes.
    let trailing: Vec<i32> = (idx_rank..out_rank).map(|r| r as i32).collect();
    let selected = if trailing.is_empty() {
        selected
    } else {
        mlxcel_core::expand_dims_multi(&selected, &trailing)
    };
    let scaled = mlxcel_core::multiply(&out, &selected);
    if mlxcel_core::array_dtype(&scaled) == out_dtype {
        scaled
    } else {
        mlxcel_core::astype(&scaled, out_dtype)
    }
}

/// Stack per-expert projection tensors (`{root}.experts.{idx}.{proj}.{weight,
/// scales,biases}`) into single `[num_experts, ...]` tensors, given a
/// stacked-style `prefix` of the form `{root}.switch_mlp.{proj}`. Returns
/// `Ok(None)` when the prefix is not in that form or no `experts.0` weight
/// exists, so the caller falls through to its own missing-weight error.
///
/// `scales`/`biases` are stacked only when expert 0 carries them, matching the
/// quantized/regular split the stacked loader applies. Experts are gathered
/// contiguously from index 0 until the first gap.
///
/// `expected_experts` lets a caller that knows the model's declared expert
/// count (e.g. DeepSeek's `n_routed_experts`) cross-check it against how many
/// were actually stacked: `Err` is returned when fewer contiguous experts were
/// found than declared, so a truncated checkpoint fails at load time with a
/// clear message instead of silently registering fewer experts than the
/// router can index (which would otherwise surface as an out-of-range
/// `gather_qmm`/`gather_mm` at inference). Pass `None` to skip the check (the
/// generic MoE loaders below do not have an expected count to check against).
///
/// The stacks come back lazy on every backend. The caller keeps `weights`, so
/// evaluating them here would hold a second copy of every expert until that map
/// is dropped; a loader that owns the map runs [`build_with_stacked_experts`]
/// first and never gets here on a CUDA GPU (issue #4211).
///
/// The expert leaf name comes from the `{proj}` segment of the prefix, so a
/// caller that passes overridden leaf names (e.g. Mixtral's `w1`/`w2`/`w3` via
/// `SwitchGLU::from_weights_with_proj_names`) loads from the matching expert
/// keys without any name baked in here.
///
/// Used by: every family behind the shared `SwitchGLU` / `SwitchLinear`, which
///          reaches this through `SwitchLinear::from_weights_with_mode`
///          whenever its checkpoint ships experts unstacked (BailingMoe,
///          Cohere2Moe, Dots1, Gemma4, GraniteMoeHybrid, Jamba, KimiLinear,
///          Lfm2, Llada2Moe, LongcatFlashNgram, Mellum, MiniMax, MiniMaxM3Moe,
///          Mistral4, Mixtral, Moondream3, OLMoE, PhiMoE, Qwen2Moe, Qwen3Moe,
///          Qwen3VLMoe, SolarOpen), plus DeepSeek v1
///          (`src/models/deepseek.rs`), which calls it directly for the
///          `baidu/Unlimited-OCR` raw per-expert checkpoint. The layouts that
///          actually exercise it today are the Qwen1.5-MoE / Qwen2-MoE
///          individual-expert exports, Mixtral's
///          `block_sparse_moe.experts.{idx}.{w1,w2,w3}`, and Ling-lite.
///
/// PhiMoE and OLMoE are listed for completeness but normally pre-stack in their
/// own `sanitize_weights`, so the shared loader sees `switch_mlp.{proj}.weight`
/// and takes the pre-stacked branch. PhiMoE reaches this branch only for a
/// checkpoint that ships experts unstacked under `gate_proj`/`up_proj`/
/// `down_proj` names, because its sanitizer probes `experts.0.w1.weight` and
/// falls through to a plain copy otherwise.
pub(crate) fn stack_individual_experts(
    weights: &WeightMap,
    prefix: &str,
    expected_experts: Option<usize>,
) -> Result<
    Option<(
        UniquePtr<MlxArray>,
        Option<UniquePtr<MlxArray>>,
        Option<UniquePtr<MlxArray>>,
    )>,
    String,
> {
    let Some((parts, found)) = stack_individual_experts_with_count(weights, prefix)? else {
        return Ok(None);
    };
    let StackedParts {
        weight,
        scales,
        biases,
        ..
    } = parts;

    refuse_truncated_experts(prefix, found, expected_experts)?;

    Ok(Some((weight, scales, biases)))
}

/// Refuse a per-expert plane that stops short of the declared expert count.
///
/// Used by: [`stack_individual_experts`], [`build_with_stacked_experts`]
fn refuse_truncated_experts(
    prefix: &str,
    found: usize,
    expected_experts: Option<usize>,
) -> Result<(), String> {
    match expected_experts {
        Some(expected) if found < expected => Err(format!(
            "{prefix}: checkpoint provides only {found} of the {expected} experts declared \
             by the model config (stacked contiguously from index 0 until the first gap); \
             refusing to load a truncated MoE layer"
        )),
        _ => Ok(()),
    }
}

/// [`stack_individual_experts`] for `SwitchLinear`'s own loader, which also
/// takes the stacked ModelOpt scale sidecar (issue #2351).
fn stack_individual_expert_parts(
    weights: &WeightMap,
    prefix: &str,
) -> Result<Option<StackedParts>, String> {
    Ok(stack_individual_experts_with_count(weights, prefix)?.map(|(parts, _)| parts))
}

/// Same contiguous per-expert stacking as [`stack_individual_experts`], plus
/// the number of experts actually found so the caller can cross-check it
/// against a declared expert count. The per-expert `global_scale` sidecar is
/// stacked into `inv_global_scale` through [`stack_expert_leaf`] when expert 0
/// carries one; an expert without it shortens the vector, which
/// `SwitchLinear`'s shape check refuses.
///
/// `Ok(None)` when the prefix is not in the stacked form or there is no
/// expert 0. `Err` when an expert lacks `scales` / `biases` that expert 0
/// carries, or when an expert's `weight`, `scales` or `biases` differs in
/// shape or dtype from expert 0's: `mlxcel_core::stack` would otherwise abort
/// the process on the mismatch (issue #3297).
fn stack_individual_experts_with_count(
    weights: &WeightMap,
    prefix: &str,
) -> Result<Option<(StackedParts, usize)>, String> {
    // prefix: "{root}.switch_mlp.{proj}"  ->  experts at "{root}.experts.{idx}.{proj}"
    // The per-expert naming rule is shared with the OpenXLA loader, which
    // restacks the same tensors at upload (#4191).
    let Some((root, proj)) = mlxcel_model_spec::expert_layout::split_switch_mlp_prefix(prefix)
    else {
        return Ok(None);
    };
    let expert_key = |idx: usize, leaf: &str| {
        mlxcel_model_spec::expert_layout::per_expert_name(root, idx, proj, leaf)
    };

    if !weights.contains_key(&expert_key(0, "weight")) {
        return Ok(None);
    }
    let has_scales = weights.contains_key(&expert_key(0, "scales"));
    let has_biases = weights.contains_key(&expert_key(0, "biases"));
    let has_sidecar = weights.contains_key(&expert_key(0, "global_scale"));

    // Borrow the per-expert tensors instead of copying them (issue #948). The
    // copies existed only to produce owned `UniquePtr`s for `stack_owned` and
    // contributed nothing to the result, so building the stack from borrowed
    // pointers drops one graph node per tensor: 5376 of them for
    // `models/ling-lite-1.5`, whose per-expert projections are its entire routed
    // payload.
    //
    // What that saves is graph metadata and eval scheduling, NOT memory traffic.
    // Issue #948 framed this as ~31 GB of redundant copy traffic at the first
    // forward, and that framing is wrong: `mlxcel_core::copy` lowers to
    // `mx::copy`, whose `Copy::eval` is `out.copy_shared_buffer(inputs[0])`
    // (`mlx/backend/common/common.cpp`, reached from both `Copy::eval_gpu` and
    // `Copy::eval_cpu`). That aliases the input buffer; it allocates nothing and
    // writes nothing. The materializing `copy_gpu(..., CopyType::General)` a few
    // lines above it in the same file belongs to `Contiguous::eval_gpu`, which is
    // a different primitive. So there was never a 31 GB transfer, and there was
    // never a per-projection peak-memory transient either. Do not reintroduce
    // that claim without re-reading the pinned MLX source.
    //
    // `ops::stack` already takes `*const MlxArray`, so no new borrowing entry
    // point is needed. The pointers are collected and consumed inside the live
    // `&WeightMap` borrow, and the map is only read; do not switch this to
    // `remove`-based draining the way `src/models/olmoe.rs` does, because this
    // helper is called from a `&WeightMap` context. The C++ `stack` shim copies
    // each `a->inner` into its own `std::vector<array>` and `mx::array` is a
    // refcounted handle, so the stacked node keeps its inputs alive
    // independently of the map (pinned by
    // `stacked_experts_outlive_the_weight_map_they_were_borrowed_from`).
    let as_ptr = |array: &UniquePtr<MlxArray>| {
        // Same contract as `ops::stack_owned`, which this replaces: a WeightMap
        // never stores a null handle, and the previous `mlxcel_core::copy` call
        // panicked identically on one via `UniquePtr`'s `Deref`.
        array.as_ref().expect("weight map holds no null handles") as *const MlxArray
    };
    let mut weight_ptrs: Vec<*const MlxArray> = Vec::new();
    let mut scales_ptrs: Vec<*const MlxArray> = Vec::new();
    let mut biases_ptrs: Vec<*const MlxArray> = Vec::new();
    let mut sidecar_ptrs: Vec<*const MlxArray> = Vec::new();
    let mut input_scale_parts: Vec<(usize, *const MlxArray)> = Vec::new();
    let required = |idx: usize, leaf: &str| {
        weights.get(&expert_key(idx, leaf)).ok_or_else(|| {
            format!(
                "{} is missing, but {} exists; every expert must carry the same leaves",
                expert_key(idx, leaf),
                expert_key(0, leaf)
            )
        })
    };
    let mut idx = 0;
    while let Some(weight) = weights.get(&expert_key(idx, "weight")) {
        weight_ptrs.push(as_ptr(weight));
        if has_scales {
            scales_ptrs.push(as_ptr(required(idx, "scales")?));
        }
        if has_biases {
            biases_ptrs.push(as_ptr(required(idx, "biases")?));
        }
        if has_sidecar && let Some(sidecar) = weights.get(&expert_key(idx, "global_scale")) {
            sidecar_ptrs.push(as_ptr(sidecar));
        }
        if let Some(input_scale) = weights.get(&expert_key(idx, "input_scale")) {
            input_scale_parts.push((idx, as_ptr(input_scale)));
        }
        idx += 1;
    }

    // Check every stacked leaf before the first `stack` call: the FFI aborts
    // on a shape mismatch instead of returning an error.
    for (leaf, ptrs) in [
        ("weight", &weight_ptrs),
        ("scales", &scales_ptrs),
        ("biases", &biases_ptrs),
    ] {
        let parts: Vec<(usize, &MlxArray)> = ptrs
            .iter()
            .enumerate()
            // SAFETY: the pointers were taken from `weights`, which is borrowed
            // for the whole function and only read.
            .map(|(e, p)| (e, unsafe { &**p }))
            .collect();
        refuse_mismatched_expert_parts(&parts, |e| expert_key(e, leaf))?;
    }

    let weight = mlxcel_core::stack(&weight_ptrs, 0);
    let scales = has_scales.then(|| mlxcel_core::stack(&scales_ptrs, 0));
    let biases = has_biases.then(|| mlxcel_core::stack(&biases_ptrs, 0));
    let inv_global_scale = has_sidecar.then(|| stack_expert_leaf("global_scale", &sidecar_ptrs).1);
    let borrowed_input_scales: Vec<(usize, &MlxArray)> = input_scale_parts
        .iter()
        // SAFETY: the pointers were taken from `weights`, which remains
        // immutably borrowed for this entire helper.
        .map(|(e, p)| (*e, unsafe { &**p }))
        .collect();
    let input_scale = expert_input_scale_bank_usable(&borrowed_input_scales, idx).then(|| {
        let ptrs: Vec<*const MlxArray> = input_scale_parts.iter().map(|(_, p)| *p).collect();
        stack_expert_leaf("input_scale", &ptrs).1
    });
    Ok(Some((
        StackedParts {
            weight,
            scales,
            biases,
            inv_global_scale,
            native_global_scale: None,
            input_scale,
        },
        idx,
    )))
}

/// The gating nonlinearity a [`SwitchGLU`] applies between its `gate_proj` /
/// `up_proj` pair and `down_proj`.
///
/// Every existing caller keeps [`SwitchGluActivation::SwiGlu`] (the default,
/// `silu(gate) * up` through the compiled kernel). Kimi K3 routes its
/// `hidden_act: "situ"` experts through [`SwitchGluActivation::SiTU`], which is
/// [`situ_activation`] with the config's `activation_situ_beta` and
/// `activation_situ_linear_beta`.
///
/// Used by: KimiK3 and Raon1Mini (SiTU); every other `SwitchGLU` caller
/// stays on SwiGlu.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SwitchGluActivation {
    /// `silu(gate) * up`.
    #[default]
    SwiGlu,
    /// `(beta * tanh(gate / beta) * sigmoid(gate)) * (linear_beta * tanh(up / linear_beta))`,
    /// with the second factor reducing to `up` when `linear_beta` is `None`.
    SiTU { beta: f32, linear_beta: Option<f32> },
}

/// SiTU gated activation (Moonshot's `SituAndMul`), computed in float32 and
/// cast back to `up`'s dtype:
///
/// ```text
/// situ(up, gate) = (beta * tanh(gate / beta) * sigmoid(gate)) * (linear_beta * tanh(up / linear_beta))
/// ```
///
/// When `linear_beta` is `None` the second factor is `up` itself. The float32
/// promotion mirrors the reference, which upcasts both halves before the
/// products and casts the result back (`SituAndMul.forward` in
/// https://huggingface.co/moonshotai/Kimi-K3/blob/main/modeling_kimi_linear.py).
///
/// Used by: KimiK3 (`KimiK3MLP`, and `SwitchGLU` through
/// [`SwitchGluActivation::SiTU`]), Raon1Mini (`RaonSituMlp` and its MoE experts)
pub fn situ_activation(
    gate: &MlxArray,
    up: &MlxArray,
    beta: f32,
    linear_beta: Option<f32>,
) -> UniquePtr<MlxArray> {
    let out_dtype = mlxcel_core::array_dtype(up);
    let gate_f32 = mlxcel_core::astype(gate, mlxcel_core::dtype::FLOAT32);
    let up_f32 = mlxcel_core::astype(up, mlxcel_core::dtype::FLOAT32);
    let bounded = mlxcel_core::multiply_scalar(
        &mlxcel_core::tanh(&mlxcel_core::multiply_scalar(&gate_f32, 1.0 / beta)),
        beta,
    );
    let situ_a = mlxcel_core::multiply(&bounded, &mlxcel_core::sigmoid(&gate_f32));
    let linear = match linear_beta {
        Some(lb) => mlxcel_core::multiply_scalar(
            &mlxcel_core::tanh(&mlxcel_core::multiply_scalar(&up_f32, 1.0 / lb)),
            lb,
        ),
        None => up_f32,
    };
    let product = mlxcel_core::multiply(&situ_a, &linear);
    if out_dtype == mlxcel_core::dtype::FLOAT32 {
        product
    } else {
        mlxcel_core::astype(&product, out_dtype)
    }
}

pub struct SwitchGLU {
    gate_proj: SwitchLinear,
    up_proj: SwitchLinear,
    down_proj: SwitchLinear,
    /// Gating nonlinearity; SwiGLU unless a caller opts into SiTU through
    /// [`SwitchGLU::with_activation`].
    activation: SwitchGluActivation,
    /// Static NVFP4 binding for the three projections. `None` is the normal
    /// path for affine, MXFP4, mixed, uncalibrated and unsupported stacks.
    routed_nvfp4: Option<RoutedNvfp4Adapter>,
}

impl SwitchGLU {
    /// Check the three stacks' input widths (issue #3457): `gate_proj` and
    /// `up_proj` take `hidden`, `down_proj` takes `intermediate`. `prefix` is
    /// the `switch_mlp` key the stacks were loaded from.
    ///
    /// Used by: Flint, Omoikane, Raon1Mini (`RaonMoe::check_input_widths`)
    pub fn check_input_widths(
        &self,
        prefix: &str,
        hidden: usize,
        intermediate: usize,
    ) -> Result<(), String> {
        self.gate_proj
            .check_input_width(&format!("{prefix}.gate_proj"), hidden)?;
        self.up_proj
            .check_input_width(&format!("{prefix}.up_proj"), hidden)?;
        self.down_proj
            .check_input_width(&format!("{prefix}.down_proj"), intermediate)
    }

    /// Check both axes of the three stacks against the config (issue #4451):
    /// `[experts, intermediate, hidden]` for the gate and up projections and
    /// `[experts, hidden, intermediate]` for the down one, over one expert
    /// count. `leaves` are the projection names under `prefix`, in gate, up,
    /// down order; the error names the tensor and both shapes.
    ///
    /// Used by: Mixtral, GraniteMoe
    pub(crate) fn check_shapes(
        &self,
        prefix: &str,
        leaves: [&str; 3],
        hidden: usize,
        intermediate: usize,
    ) -> Result<(), String> {
        let [gate, up, down] = self.projections().map(SwitchLinear::logical_shape);
        let inner = crate::models::projection_shapes::served_intermediate_size(
            prefix,
            [gate[1], up[1], down[2]],
            intermediate,
        );
        let experts = usize::try_from(self.num_experts()).unwrap_or(0);
        for ((proj, leaf), [out_features, in_features]) in self
            .projections()
            .into_iter()
            .zip(leaves)
            .zip([[inner, hidden], [inner, hidden], [hidden, inner]])
        {
            let label = format!("{prefix}.{leaf}");
            let expected = [experts, out_features, in_features];
            let found = proj.logical_shape();
            if found.map(|axis| usize::try_from(axis).unwrap_or(0)) != expected {
                return Err(format!(
                    "{label}.weight: config.json implies the stacked shape {expected:?}, but the \
                     checkpoint has {found:?}"
                ));
            }
            proj.check_input_width(&label, in_features)?;
        }
        Ok(())
    }

    /// Refuse a bank with fewer experts than the config declares. A numbered
    /// bank stops at (or skips) a missing weight, and the gather does not range
    /// check the ids the router picks. Checks every projection, including lazy
    /// stacks that bypass CUDA materialization. Surplus experts are accepted,
    /// as in [`refuse_truncated_experts`]: the router never picks them.
    ///
    /// Used by: Qwen3-VL-MoE, Qwen2-MoE, Qwen3-MoE, Cohere2Moe, MiniCPM5-MoE,
    /// LLaDA2-MoE, Jamba, DBRX, OLMoE, PhiMoE, Dots1, LongCat-Flash, Kimi Linear
    pub(crate) fn check_expert_count(&self, prefix: &str, expected: usize) -> Result<(), String> {
        for (proj, leaf) in
            self.projections()
                .into_iter()
                .zip(["gate_proj", "up_proj", "down_proj"])
        {
            let found = usize::try_from(proj.logical_shape()[0]).unwrap_or(0);
            if found < expected {
                return Err(format!(
                    "{prefix}.{leaf}.weight: expected {expected} experts, found {found}"
                ));
            }
        }
        Ok(())
    }

    /// The number of experts in the gate projection's stack.
    ///
    /// Used by: [`Self::check_shapes`], Mixtral, GraniteMoe
    pub(crate) fn num_experts(&self) -> i32 {
        self.gate_proj.logical_shape()[0]
    }

    /// Replace the gating nonlinearity. Every constructor starts at
    /// [`SwitchGluActivation::SwiGlu`]; Kimi K3 chains this to select SiTU.
    pub fn with_activation(mut self, activation: SwitchGluActivation) -> Self {
        self.activation = activation;
        if activation != SwitchGluActivation::SwiGlu {
            self.routed_nvfp4 = None;
        }
        self
    }

    /// The gating nonlinearity this layer applies.
    pub fn activation(&self) -> SwitchGluActivation {
        self.activation
    }

    /// The `(gate, up, down)` expert planes, for a caller that drives its own
    /// expert kernel over them.
    ///
    /// Used by: Inkling 2 (`kernels::grouped_expert_projections`, #3359)
    pub(crate) fn projections(&self) -> [&SwitchLinear; 3] {
        [&self.gate_proj, &self.up_proj, &self.down_proj]
    }

    fn bind_routed_nvfp4(mut self, weights: &WeightMap, prefix: &str, leaves: [&str; 3]) -> Self {
        let prefixes = leaves.map(|leaf| format!("{prefix}.{leaf}"));
        self.routed_nvfp4 = RoutedNvfp4Adapter::from_weights(
            weights,
            [&prefixes[0], &prefixes[1], &prefixes[2]],
            self.projections(),
            RoutedNvfp4Activation::SwiGlu,
            1.0,
        );
        self
    }

    fn uses_grouped_mxfp4_w4a4(&self) -> bool {
        self.projections()
            .into_iter()
            .any(SwitchLinear::uses_grouped_mxfp4_w4a4)
    }

    /// Run a conventional routed SwiGLU and combine it with `scores`. The
    /// shared NVFP4 adapter is attempted first; all refusals preserve the
    /// existing per-projection graph and f32 weighted-sum behavior.
    ///
    /// Used by: Qwen3-MoE's text decoder and the FP4 crossover benchmark.
    pub fn forward_weighted(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        scores: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        if let Some(out) = self.try_forward_routed_nvfp4(x, indices, scores) {
            return out;
        }
        let dtype = mlxcel_core::array_dtype(x);
        let expert_out = self.forward(x, indices);
        moe_weighted_sum(&expert_out, scores, dtype)
    }

    pub(crate) fn try_forward_routed_nvfp4(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        scores: &MlxArray,
    ) -> Option<UniquePtr<MlxArray>> {
        let dtype = mlxcel_core::array_dtype(x);
        if matches!(dtype, dtype::BFLOAT16 | dtype::FLOAT16)
            && let Some(adapter) = &self.routed_nvfp4
            && let Some(result) = adapter.forward(self.projections(), x, indices, scores)
        {
            match result {
                Ok(out) => return Some(out),
                Err(err) => warn_routed_nvfp4_fallback(&err),
            }
        }
        None
    }

    /// Apply the configured activation to a gate / up pair.
    ///
    /// Used by: `SwitchGLU`'s own forwards, and Inkling 2
    /// (`kernels::grouped_expert_projections`, #3359)
    pub(crate) fn activate(&self, x_gate: &MlxArray, x_up: &MlxArray) -> UniquePtr<MlxArray> {
        match self.activation {
            SwitchGluActivation::SwiGlu => mlxcel_core::compiled_swiglu_activation(x_gate, x_up),
            SwitchGluActivation::SiTU { beta, linear_beta } => {
                situ_activation(x_gate, x_up, beta, linear_beta)
            }
        }
    }

    /// Run the selected experts: `down(act(gate(x), up(x)))` per expert id.
    ///
    /// The expert ids are cast to `uint32` once per call and shared by the
    /// three projections (issue #1713). In the unsorted path (decode, small
    /// prefill) gate/up also share one `lhs_indices` array (the default MLX
    /// would build for `x`'s batch shape); down keeps MLX's default because
    /// its input has a different batch shape (`[n, k]` rather than `[n, 1]`).
    ///
    /// The sorted path (`n * k >= 64`, large prefill) never passes
    /// `lhs_indices`. Upstream `gather_qmm` and `gather_mm` build their
    /// primitive with `right_sorted = sorted_indices && !lhs_indices`, and
    /// every backend keys its sorted MoE prefill kernel on that flag (the ROCm
    /// expert-batched kernel and sorted-rhs schedule, Metal's `gather_qmm_rhs`
    /// and `M == 1` sorted `gather_mm`, CUDA's grouped GEMM). Passing the
    /// identity arange here, as the first version of the sharing did, cleared
    /// the flag and cost 1.7x to 4.8x of MoE prefill on gfx1151 (issue #2241).
    /// MLX's default lhs is that same arange, so leaving it to MLX costs three
    /// small index nodes per projection on the prefill graph and nothing else.
    ///
    /// Used by: AfMoE, BailingMoe, BailingMoeLinear, BailingMoeV3, Cohere2Moe, Dbrx,
    ///          DeepSeekV2, DeepSeekV3, DeepSeekV32, Dots1, Ernie4_5MoeVL,
    ///          GLM4Moe, GraniteMoe, GraniteMoeHybrid, Jamba, KimiK3, KimiLinear, Klear,
    ///          Kolibri1, Laguna, Lfm2, LongcatFlashNgram, Mellum, MiniMax, Mistral4,
    ///          Mixtral, OLMoE, PhiMoE, Qwen2Moe, Qwen3_5, Qwen3Moe,
    ///          Qwen3VLMoe, SolarOpen, Step3p5, and Inkling through
    ///          [`Self::forward_with_expert_scales`]
    pub fn forward(&self, x: &MlxArray, indices: &MlxArray) -> UniquePtr<MlxArray> {
        let indices_shape = mlxcel_core::array_shape(indices);
        let n_tokens = indices_shape[0];
        let top_k = indices_shape[1];
        let total = n_tokens * top_k;
        let _rows = mlxcel_core::fp4_runtime::routed_rows(n_tokens);
        let do_sort = total >= 64 || self.uses_grouped_mxfp4_w4a4();

        // `[..., d]` -> `[..., 1, 1, d]` as one ExpandDims node.
        let x_exp = mlxcel_core::expand_dims_multi(x, &[-3, -2]);

        if do_sort {
            let (sorted_x, sorted_idx, inv_order) = gather_sort(&x_exp, indices);
            // Only the `uint32` ids are shared. An explicit `lhs_indices`
            // would clear `right_sorted` on every backend (issue #2241; see
            // the doc comment above).
            let rhs = mlxcel_core::astype(&sorted_idx, dtype::UINT32);
            let x_gate = self.gate_proj.forward(&sorted_x, &rhs, true);
            let x_up = self.up_proj.forward(&sorted_x, &rhs, true);
            let activated = self.activate(&x_gate, &x_up);
            let output = self.down_proj.forward(&activated, &rhs, true);
            scatter_unsort(&output, &inv_order, &indices_shape)
        } else if let Some(activated) = switch_gate_up_preferred_in_forward(n_tokens)
            .then(|| self.forward_switch_gate_up_kernel(x, indices))
            .flatten()
        {
            // The kernel's activated output is `[tokens, top_k, dff]`; the
            // down projection's indexed path consumes the gather layout's
            // `[tokens, top_k, 1, dff]`, so one ExpandDims bridges the shapes
            // and the down projection picks the expert rows itself.
            let activated = mlxcel_core::expand_dims(&activated, -2);
            let output = self
                .down_proj
                .forward_indexed(&activated, None, indices, false);
            mlxcel_core::squeeze_axis(&output, -2)
        } else {
            let gi = prepare_gather_indices(&x_exp, indices);
            let lhs = gi.lhs.as_deref();
            let x_gate = self.gate_proj.forward_indexed(&x_exp, lhs, &gi.rhs, false);
            let x_up = self.up_proj.forward_indexed(&x_exp, lhs, &gi.rhs, false);
            let activated = self.activate(&x_gate, &x_up);
            let output = self
                .down_proj
                .forward_indexed(&activated, None, &gi.rhs, false);
            mlxcel_core::squeeze_axis(&output, -2)
        }
    }

    /// LLaDA-Image's `TextMoE` routed experts, on the expert-sorted gather
    /// path at every token count: `x` is `[N, D]`, `indices` the flattened
    /// `[N * k]` expert ids (row-major over tokens, `k` per token) and
    /// `scores` their `[N * k]` f32 routing weights. The weights multiply the
    /// SwiGLU activation in f32 BEFORE the down projection, and the result is
    /// rounded back to `x`'s dtype, as the checkpoint's fused MoE does. Returns
    /// the `[N * k, D]` expert outputs in the input order, unsummed.
    ///
    /// Used by: Llada2Moe (`Llada2Numerics::LladaImage`, issue #2346)
    pub(crate) fn forward_prescaled_down(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        scores: &MlxArray,
        top_k: i32,
    ) -> UniquePtr<MlxArray> {
        let order = mlxcel_core::argsort(indices, -1);
        let selected = mlxcel_core::take(indices, &order, 0);
        let k = mlxcel_core::astype(
            &mlxcel_core::from_slice_i32(&[top_k], &[1]),
            mlxcel_core::array_dtype(&order),
        );
        let token = mlxcel_core::floor_divide(&order, &k);
        let routed = mlxcel_core::expand_dims(&mlxcel_core::take(x, &token, 0), 1);
        let gate = self.gate_proj.forward(&routed, &selected, true);
        let up = self.up_proj.forward(&routed, &selected, true);
        let activated = mlxcel_core::multiply(&mlxcel_core::silu(&gate), &up);
        let weights =
            mlxcel_core::expand_dims_multi(&mlxcel_core::take(scores, &order, 0), &[-2, -1]);
        // Explicit f32: the CUDA build of mlxcel's MLX would otherwise compute
        // a bf16 x f32 product in bf16.
        let weighted = mlxcel_core::multiply(
            &mlxcel_core::astype(&activated, dtype::FLOAT32),
            &mlxcel_core::astype(&weights, dtype::FLOAT32),
        );
        let weighted = mlxcel_core::astype(&weighted, mlxcel_core::array_dtype(x));
        let output = self.down_proj.forward(&weighted, &selected, true);
        let output = mlxcel_core::take(&output, &mlxcel_core::argsort(&order, -1), 0);
        let hidden = *mlxcel_core::array_shape(&output).last().unwrap_or(&0);
        mlxcel_core::reshape(&output, &[-1, hidden])
    }

    /// Run selected experts with optional per-expert gate and output scales.
    ///
    /// ModelOpt NVFP4 exports keep a scalar `weight_scale_2` for each expert
    /// plane outside the native block scales. Inkling needs the W13 scalar on
    /// the activated intermediate and the product of W13/W2 scalars on the
    /// expert output. The scaled path deliberately uses the unsorted gather
    /// form: the selected indices retain their `[tokens, top_k]` layout, which
    /// lets the sidecars broadcast without building a second permutation.
    /// Callers with no sidecars stay on [`Self::forward`] and retain its sorted
    /// large-prefill optimization.
    ///
    /// Used by: Inkling
    pub fn forward_with_expert_scales(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        gate_scale: Option<&MlxArray>,
        out_scale: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if gate_scale.is_none() && out_scale.is_none() {
            return self.forward(x, indices);
        }

        let x_exp = mlxcel_core::expand_dims_multi(x, &[-3, -2]);
        let gi = prepare_gather_indices(&x_exp, indices);
        let lhs = gi.lhs.as_deref();
        let mut x_gate = self.gate_proj.forward_indexed(&x_exp, lhs, &gi.rhs, false);
        let x_up = self.up_proj.forward_indexed(&x_exp, lhs, &gi.rhs, false);
        if let Some(scale) = gate_scale {
            let selected = mlxcel_core::take(scale, indices, 0);
            let selected = mlxcel_core::expand_dims_multi(&selected, &[-2, -1]);
            let selected = mlxcel_core::astype(&selected, mlxcel_core::array_dtype(&x_gate));
            x_gate = mlxcel_core::multiply(&x_gate, &selected);
        }
        let activated = self.activate(&x_gate, &x_up);
        let mut output = self
            .down_proj
            .forward_indexed(&activated, None, &gi.rhs, false);
        if let Some(scale) = out_scale {
            let selected = mlxcel_core::take(scale, indices, 0);
            let selected = mlxcel_core::expand_dims_multi(&selected, &[-2, -1]);
            let selected = mlxcel_core::astype(&selected, mlxcel_core::array_dtype(&output));
            output = mlxcel_core::multiply(&output, &selected);
        }
        mlxcel_core::squeeze_axis(&output, -2)
    }

    /// Selected experts' gate/up projections and activation, without the down
    /// projection: `act(gate(x), up(x))` per expert id, `[tokens, k, dff]`.
    ///
    /// Partial of [`Self::forward`] for callers that consume the activated
    /// intermediate directly. Inkling's decode down-combine kernel folds the
    /// weighted expert sum into the down projection, so the `[n, k, out]`
    /// expert output never exists there (issue #2479).
    pub(crate) fn forward_activated(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let indices_shape = mlxcel_core::array_shape(indices);
        let total = indices_shape[0] * indices_shape[1];
        let do_sort = total >= 64;
        let x_exp = mlxcel_core::expand_dims_multi(x, &[-3, -2]);
        if do_sort {
            let (sorted_x, sorted_idx, inv_order) = gather_sort(&x_exp, indices);
            let rhs = mlxcel_core::astype(&sorted_idx, dtype::UINT32);
            let x_gate = self.gate_proj.forward(&sorted_x, &rhs, true);
            let x_up = self.up_proj.forward(&sorted_x, &rhs, true);
            let activated = self.activate(&x_gate, &x_up);
            scatter_unsort(&activated, &inv_order, &indices_shape)
        } else if let Some(activated) = self.forward_switch_gate_up_kernel(x, indices) {
            activated
        } else {
            let gi = prepare_gather_indices(&x_exp, indices);
            let lhs = gi.lhs.as_deref();
            let x_gate = self.gate_proj.forward_indexed(&x_exp, lhs, &gi.rhs, false);
            let x_up = self.up_proj.forward_indexed(&x_exp, lhs, &gi.rhs, false);
            let activated = self.activate(&x_gate, &x_up);
            mlxcel_core::squeeze_axis(&activated, -2)
        }
    }

    /// Borrowed quantized parts of the down projection, for callers that drive
    /// a custom kernel over it (Inkling's decode down-combine kernel).
    pub fn down_quantized_parts(&self) -> Option<QuantizedSwitchLinearRef<'_>> {
        self.down_proj.quantized_parts()
    }

    /// Selected gate/up projection for affine q4 experts at decode as one
    /// Metal kernel, with the configured activation applied on its output.
    ///
    /// The routed down-projection side of the fused decode path is already a
    /// dequant+combine dispatch (issue #2479); the gate/up pair next to it
    /// still runs two indexed gather_qmm dispatches whose per-expert vector
    /// mode streams the same packed weights at a fraction of the device's
    /// practical bandwidth. This kernel is its analogue: one threadgroup per
    /// (8 output rows, route) reads both planes' packed q4 with the scale and
    /// zero-point in-kernel, so the per-token weight AsType and the gather
    /// never run. The reference is mlx-vlm's
    /// `short_block_affine4_switch_gate_up`, whose gate is generic (any
    /// affine 4-bit quantized switch MoE at decode shapes), so it lives here
    /// in the shared [`SwitchGLU`] rather than a model crate. Wired into
    /// [`Self::forward_activated`] (inkling's decode) and, at one token only,
    /// into [`Self::forward`] ahead of its gather path; the measured
    /// multi-token batch loss keeps that second wire-in single-token, see
    /// [`switch_gate_up_preferred_in_forward`].
    ///
    /// Returns `None` when any condition fails and the caller stays on the
    /// gather path: non-affine or block-float planes, bits other than 4,
    /// missing zero points, scales or zero points outside the activation
    /// dtype (the mixed-dtype gather cliff in reverse), reduction geometry
    /// the kernel's per-lane indexing cannot hold, or the activation kill
    /// switch. Deliberately not `expect`: a decline is the contract.
    fn forward_switch_gate_up_kernel(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
    ) -> Option<UniquePtr<MlxArray>> {
        if !fused_moe_enabled() || !mlxcel_core::metal_is_available() {
            return None;
        }
        // The kernel reads the routes flattened against x's token rows and
        // searches adjacent positions for the route pairing.
        let indices_shape = mlxcel_core::array_shape(indices);
        if indices_shape.len() != 2 {
            return None;
        }
        let tokens = indices_shape[0];
        let top_k = indices_shape[1];
        if !(1..=8).contains(&tokens) || !(1..=8).contains(&top_k) {
            return None;
        }
        if mlxcel_core::array_dtype(indices) != dtype::UINT32 {
            return None;
        }
        let x_shape = mlxcel_core::array_shape(x);
        if x_shape.len() != 2 || x_shape[0] != tokens {
            return None;
        }
        let x_dtype = mlxcel_core::array_dtype(x);
        if x_dtype != dtype::BFLOAT16 && x_dtype != dtype::FLOAT16 {
            return None;
        }
        let gate = self.gate_proj.quantized_parts()?;
        let up = self.up_proj.quantized_parts()?;
        if gate.mode != "affine" || up.mode != "affine" {
            return None;
        }
        if gate.bits != 4 || up.bits != 4 || gate.group_size != up.group_size {
            return None;
        }
        if gate.group_size <= 0 || gate.group_size % 16 != 0 || 512 % gate.group_size != 0 {
            return None;
        }
        let gate_shape = mlxcel_core::array_shape(gate.weight.as_ref().unwrap());
        let up_shape = mlxcel_core::array_shape(up.weight.as_ref().unwrap());
        if gate_shape != up_shape || gate_shape.len() != 3 {
            return None;
        }
        let k_size = up_shape[2] * 8;
        let n_size = up_shape[1];
        if k_size <= 0
            || n_size <= 0
            || k_size != x_shape[1]
            || k_size % 512 != 0
            || n_size % 8 != 0
        {
            return None;
        }
        if mlxcel_core::array_dtype(up.scales.as_ref().unwrap()) != x_dtype
            || mlxcel_core::array_dtype(up.biases.as_ref().unwrap()) != x_dtype
            || mlxcel_core::array_dtype(gate.scales.as_ref().unwrap()) != x_dtype
            || mlxcel_core::array_dtype(gate.biases.as_ref().unwrap()) != x_dtype
        {
            return None;
        }
        let sidecar_shape = vec![up_shape[0], n_size, k_size / gate.group_size];
        for plane in [&gate, &up] {
            if mlxcel_core::array_dtype(plane.weight.as_ref()?) != dtype::UINT32
                || mlxcel_core::array_shape(plane.scales.as_ref()?) != sidecar_shape
                || mlxcel_core::array_shape(plane.biases.as_ref()?) != sidecar_shape
            {
                return None;
            }
        }
        let mut up_out = mlxcel_core::UniquePtr::null();
        let mut gate_out = mlxcel_core::UniquePtr::null();
        mlxcel_core::moe_switch_gate_up_kernel(
            x,
            indices,
            up.weight.as_ref().unwrap(),
            up.scales.as_ref().unwrap(),
            up.biases.as_ref().unwrap(),
            gate.weight.as_ref().unwrap(),
            gate.scales.as_ref().unwrap(),
            gate.biases.as_ref().unwrap(),
            top_k,
            gate.group_size,
            &mut up_out,
            &mut gate_out,
        )
        .ok()?;
        Some(self.activate(gate_out.as_ref().unwrap(), up_out.as_ref().unwrap()))
    }

    /// Single-token decode via the fused MoE expert Metal kernel (#268, step 2b).
    ///
    /// Computes `sum_k scores[k] * down_k(silu(gate_k(x)) * up_k(x))` for the K
    /// selected experts as two all-cores Metal dispatches (gate/up+swiglu, then
    /// down+score), beating gather_qmm by ~3.5% on qwen3-30b-a3b. Greedy output
    /// can match exactly on that checkpoint, but that depends on the prompt and
    /// the family; see
    /// [`fused_moe_enabled`] for the measured parity picture and for why
    /// `MLXCEL_FUSED_MOE=0` is the right switch when reference-diffing a port.
    /// gate/up are 4/8-bit; down also handles
    /// 6-bit, so mixed widths like dots.llm1 (gate/up 4-bit, down 6-bit) are
    /// supported. Returns `None` (caller falls back to `forward` +
    /// `moe_weighted_sum`) for any unsupported config: non-affine, gate/up not
    /// 4/8-bit or down not 4/6/8-bit, gate/up bits mismatch, group_size mismatch
    /// across gate/up/down, missing biases, a non-single-token `x`, or a
    /// non-SwiGLU activation (the kernel fuses `silu(gate) * up` and nothing
    /// else, so Kimi K3's SiTU experts stay on the gather path). Gated by the
    /// caller (`MLXCEL_FUSED_MOE`).
    ///
    /// Used by: AfMoE, BailingMoe, BailingMoeV3, Cohere2Moe, Dbrx, Dots1, GraniteMoeHybrid,
    ///          Inkling, Klear, Kolibri1, Laguna, Lfm2, Mellum, MiniMax, Mixtral,
    ///          OLMoE, PhiMoE, Qwen2Moe, Qwen3Moe, and Qwen3VLMoE
    pub fn forward_fused_kernel(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        scores: &MlxArray,
    ) -> Option<UniquePtr<MlxArray>> {
        if self.activation != SwitchGluActivation::SwiGlu {
            return None;
        }
        let gate = self.gate_proj.quantized_parts()?;
        let up = self.up_proj.quantized_parts()?;
        let down = self.down_proj.quantized_parts()?;
        // Kernel A (gate/up) is power-of-2 only; kernel B (down) also handles
        // 6-bit. gate/up must match each other; down may differ (dots.llm1:
        // gate/up 4-bit, down 6-bit). group_size is shared across all three.
        if gate.bits != 4 && gate.bits != 8 {
            return None;
        }
        if down.bits != 4 && down.bits != 8 && down.bits != 6 {
            return None;
        }
        if gate.bits != up.bits
            || gate.group_size != up.group_size
            || gate.group_size != down.group_size
        {
            return None;
        }
        if gate.mode != "affine" || up.mode != "affine" || down.mode != "affine" {
            return None;
        }
        let gw_shape = mlxcel_core::array_shape(gate.weight.as_ref().unwrap());
        if gw_shape.len() != 3 {
            return None;
        }
        let dff = gw_shape[1];
        let din = gw_shape[2] * (32 / gate.bits);
        // Large experts: gather_qmm already saturates the GPU, so the two-kernel
        // fused path's all-cores advantage disappears and its extra dispatch +
        // global-memory activation staging becomes a net loss. The break-even is
        // backend-dependent (Metal ~4096, CUDA ~8192, ROCm above 14336; see
        // FUSED_MOE_MAX_DFF_*),
        // so the default follows the live backend and the env var overrides both.
        // Decline above the bound so the caller falls back to gather_qmm.
        let max_dff = fused_moe_max_dff_from(
            std::env::var("MLXCEL_FUSED_MOE_MAX_DFF").ok().as_deref(),
            mlxcel_core::metal_is_available(),
        );
        if dff > max_dff {
            return None;
        }
        // 6-bit down packs 4 weights into 3 bytes; the kernel reads the row as
        // bytes and needs Dff divisible by 16 (whole uint32 columns).
        if down.bits == 6 && dff % 16 != 0 {
            return None;
        }
        let k = *mlxcel_core::array_shape(indices).last()?;
        let x_elems: i32 = mlxcel_core::array_shape(x).iter().product();
        if x_elems != din {
            return None;
        }
        let x_flat = mlxcel_core::reshape(x, &[din]);
        let idx_flat = mlxcel_core::reshape(indices, &[k]);
        let sc_flat = mlxcel_core::reshape(scores, &[k]);
        // The launcher refuses on a backend with no kernel port (issue #1885),
        // and `None` is exactly this function's contract for "the fast path
        // does not apply", so the caller takes the graph path. Deliberately not
        // `expect`: a direct call on such a backend is legitimate.
        mlxcel_core::fused_moe_expert_kernel(
            &x_flat,
            &idx_flat,
            gate.weight.as_ref().unwrap(),
            gate.scales.as_ref().unwrap(),
            gate.biases.as_ref().unwrap(),
            up.weight.as_ref().unwrap(),
            up.scales.as_ref().unwrap(),
            up.biases.as_ref().unwrap(),
            down.weight.as_ref().unwrap(),
            down.scales.as_ref().unwrap(),
            down.biases.as_ref().unwrap(),
            &sc_flat,
            din,
            dff,
            k,
            gate.bits,
            down.bits,
            gate.group_size,
        )
        .ok()
    }

    pub fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        Self::from_weights_with_proj_names(
            weights,
            prefix,
            group_size,
            bits,
            ["gate_proj", "up_proj", "down_proj"],
        )
    }

    /// Load a stacked SwiGLU expert plane with an explicit quantization mode.
    ///
    /// Most families use affine experts and call [`Self::from_weights`]. Three
    /// carry native non-affine planes without zero-point biases and must pass
    /// their mode through to every projection: Inkling, from a ModelOpt NVFP4
    /// export; Laguna, from a `compressed-tensors` `nvfp4-pack-quantized`
    /// export that [`crate::models::laguna_sanitize`] transcodes at load and
    /// which additionally carries a per-expert `.inv_global_scale` sidecar; and
    /// Kimi K3, from a `compressed-tensors` `mxfp4-pack-quantized` export
    /// (uint32 packed codes and uint8 E8M0 scales, no biases).
    ///
    /// Used by: Inkling (nvfp4), Laguna (nvfp4), KimiK3 (mxfp4).
    pub fn from_weights_with_mode(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Result<Self, String> {
        Self::from_projections(|leaf| {
            SwitchLinear::from_weights_with_mode(
                weights,
                &format!("{prefix}.{leaf}"),
                group_size,
                bits,
                mode,
            )
        })
        .map(|layer| {
            layer.bind_routed_nvfp4(weights, prefix, ["gate_proj", "up_proj", "down_proj"])
        })
    }

    /// Load each stack using its own quantization override where supplied.
    /// Used by: Flint, GraniteMoe, `SwitchGLU::from_weights_with_mode`.
    pub(crate) fn from_projections(
        mut load: impl FnMut(&str) -> Result<SwitchLinear, String>,
    ) -> Result<Self, String> {
        Ok(Self {
            gate_proj: load("gate_proj")?,
            up_proj: load("up_proj")?,
            down_proj: load("down_proj")?,
            activation: SwitchGluActivation::SwiGlu,
            routed_nvfp4: None,
        })
    }

    /// Like [`SwitchGLU::from_weights`], but with overridable projection leaf
    /// names so checkpoints that do not use the `gate_proj`/`up_proj`/`down_proj`
    /// convention can still load through the shared loader. `proj_names` is
    /// `[gate, up, down]`, naming the per-projection leaf under `prefix`
    /// (pre-stacked `{prefix}.{leaf}.weight`) or under the per-expert layout
    /// `{root}.experts.{idx}.{leaf}` when `prefix` ends in `.switch_mlp`.
    ///
    /// Mixtral stores its experts under the `w1`/`w2`/`w3` convention, mapping
    /// gate=`w1`, up=`w3`, down=`w2`; it passes those leaf names here so the
    /// shared code stays generic (no checkpoint-specific names baked in).
    pub fn from_weights_with_proj_names(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        proj_names: [&str; 3],
    ) -> Result<Self, String> {
        let [gate_leaf, up_leaf, down_leaf] = proj_names;
        Ok(Self {
            gate_proj: SwitchLinear::from_weights(
                weights,
                &format!("{}.{}", prefix, gate_leaf),
                group_size,
                bits,
            )?,
            up_proj: SwitchLinear::from_weights(
                weights,
                &format!("{}.{}", prefix, up_leaf),
                group_size,
                bits,
            )?,
            down_proj: SwitchLinear::from_weights(
                weights,
                &format!("{}.{}", prefix, down_leaf),
                group_size,
                bits,
            )?,
            activation: SwitchGluActivation::SwiGlu,
            routed_nvfp4: None,
        }
        .bind_routed_nvfp4(weights, prefix, proj_names))
    }
}

/// Gather indices built once and shared by several expert projections.
///
/// `rhs` is the expert-id tensor cast to `uint32`, the dtype `gather_qmm` /
/// `gather_mm` cast to internally. `lhs` is the `lhs_indices` array MLX would
/// synthesize for the `x` it was built from (`arange` over `x`'s batch
/// dimensions, reshaped and broadcast against `rhs`), or `None` when the two
/// shapes do not broadcast, in which case MLX builds (and validates) it as
/// before.
pub(crate) struct GatherIndices {
    pub(crate) lhs: Option<UniquePtr<MlxArray>>,
    pub(crate) rhs: UniquePtr<MlxArray>,
}

/// Build [`GatherIndices`] for gathering `x` (`[..batch, rows, cols]`) with
/// the expert ids `indices` (issue #1713).
///
/// Every value matches what MLX's `indices_or_default` + `broadcast_arrays`
/// produce inside each `gather_qmm` / `gather_mm` call, so passing these
/// changes the graph's node count and nothing else.
///
/// Used by: `SwitchGLU::forward`, `SwitchGLU::forward_with_expert_scales`,
///          `DeepSeekV4Moe` (`LimitedSwitchGlu::forward`),
///          `DeepSeekV3` (`FloatSwitchGLU::forward`)
pub(crate) fn prepare_gather_indices(x: &MlxArray, indices: &MlxArray) -> GatherIndices {
    let rhs = mlxcel_core::astype(indices, dtype::UINT32);
    let x_shape = mlxcel_core::array_shape(x);
    let batch = &x_shape[..x_shape.len().saturating_sub(2)];
    let idx_shape = mlxcel_core::array_shape(indices);
    let lhs = broadcast_shape(batch, &idx_shape).map(|target| {
        let total: i32 = batch.iter().product();
        let lhs = mlxcel_core::arange_u32(total);
        let lhs = if batch == [total] {
            lhs
        } else {
            mlxcel_core::reshape(&lhs, batch)
        };
        if target.as_slice() == batch {
            lhs
        } else {
            mlxcel_core::broadcast_to(&lhs, &target)
        }
    });
    GatherIndices { lhs, rhs }
}

/// NumPy broadcast of two shapes, or `None` when they are incompatible.
///
/// Used by: `prepare_gather_indices`
fn broadcast_shape(a: &[i32], b: &[i32]) -> Option<Vec<i32>> {
    let n = a.len().max(b.len());
    let mut out = vec![0; n];
    for i in 0..n {
        let da = if i < n - a.len() {
            1
        } else {
            a[i - (n - a.len())]
        };
        let db = if i < n - b.len() {
            1
        } else {
            b[i - (n - b.len())]
        };
        out[i] = match (da, db) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => return None,
        };
    }
    Some(out)
}

/// Sort tokens by expert index for efficient gather_qmm/gather_mm
/// Used by: SwitchGLU, GptOss, Mistral5
pub fn gather_sort(
    x: &MlxArray,
    indices: &MlxArray,
) -> (
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
) {
    let indices_shape = mlxcel_core::array_shape(indices);
    let top_k = indices_shape[indices_shape.len() - 1];
    let flat_indices = mlxcel_core::reshape(indices, &[-1]);
    let order = mlxcel_core::argsort(&flat_indices, -1);
    let inv_order = mlxcel_core::argsort(&order, -1);
    let x_shape = mlxcel_core::array_shape(x);
    let x_flat = mlxcel_core::reshape(x, &[x_shape[0], 1, x_shape[3]]);
    let top_k_arr = mlxcel_core::from_slice_i32(&[top_k], &[1]);
    let token_indices = mlxcel_core::divide(&order, &top_k_arr);
    let token_indices = mlxcel_core::astype(&token_indices, dtype::INT32);
    let sorted_x = mlxcel_core::take(&x_flat, &token_indices, 0);
    let sorted_indices = mlxcel_core::take(&flat_indices, &order, 0);
    (sorted_x, sorted_indices, inv_order)
}

/// Unsort tokens back to original order
/// Used by: SwitchGLU, Phixtral, Mistral5
pub(crate) fn scatter_unsort(
    x: &MlxArray,
    inv_order: &MlxArray,
    orig_shape: &[i32],
) -> UniquePtr<MlxArray> {
    let unsorted = mlxcel_core::take(x, inv_order, 0);
    let x_shape = mlxcel_core::array_shape(&unsorted);
    let n_tokens = orig_shape[0];
    let top_k = orig_shape[1];
    let reshaped = mlxcel_core::reshape(&unsorted, &[n_tokens, top_k, x_shape[1], x_shape[2]]);
    mlxcel_core::squeeze_axis(&reshaped, 2)
}

/// Weighted sum over selected expert outputs while preserving the residual dtype.
///
/// Used by: BailingMoe, DeepSeek, DeepSeekV2, DeepSeekV3, DeepSeekV32,
///          ExaOneMoe, Ernie4_5Moe, GLM4Moe, GLM4MoeLite, GptOss, HunyuanMoe, Jamba,
///          KimiK3, KimiLinear, Laguna, MiniMax, Mistral4, Mistral5, Mixtral, Moondream3,
///          OLMoE, PhiMoE, Qwen2Moe, Qwen3Moe, Qwen3Next, Qwen3VLMoe, Qwen4Exp,
///          SolarOpen, Step3p5
///
/// The old `nkh,nk->nh` einsum contraction promotes the combine to float32
/// on M5 for bf16/f16 activations. Match mlx-lm's `y * scores[..., None]`
/// followed by `sum(axis=-2)`, with scores cast to the expert output dtype and
/// the final result restored to the hidden/residual dtype.
pub fn moe_weighted_sum(
    expert_out: &MlxArray,
    scores: &MlxArray,
    output_dtype: i32,
) -> UniquePtr<MlxArray> {
    let scores_exp = mlxcel_core::expand_dims(scores, -1);
    let scores_exp = mlxcel_core::astype(&scores_exp, mlxcel_core::array_dtype(expert_out));
    let weighted = mlxcel_core::multiply(expert_out, &scores_exp);
    let summed = mlxcel_core::sum_axis(&weighted, -2, false);
    if mlxcel_core::array_dtype(&summed) == output_dtype {
        summed
    } else {
        mlxcel_core::astype(&summed, output_dtype)
    }
}

/// Why [`group_mask_scores`] cannot apply a grouped-routing mask to a given
/// `(score row, n_group, topk_group)` triple.
///
/// The first two variants are ordinary configurations that happen to mask
/// nothing. The rest are out-of-range values; [`group_mask_scores`] documents
/// what each one used to do once it reached MLX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroupMaskSkip {
    /// `n_group <= 1`: the model declares no expert groups.
    NotGrouped,
    /// `topk_group == n_group`: every group is kept, so the mask is the
    /// identity. Upstream mlx-lm accepts this and it is what `k == 0` already
    /// produced through an empty bottom-k slice.
    KeepsEveryGroup,
    /// `n_group` is zero or negative.
    InvalidGroupCount,
    /// `topk_group` is outside `1..=n_group`.
    TopkGroupOutOfRange,
    /// The score row does not split into `n_group` equal groups.
    UnevenGroups,
    /// A group holds no experts.
    EmptyGroup,
    /// The router scores are not a rank-2 `[tokens, n_experts]` array.
    BadScoreShape,
}

impl GroupMaskSkip {
    /// Whether this is a broken config worth reporting, as opposed to a
    /// configuration that legitimately masks nothing.
    fn is_config_error(self) -> bool {
        !matches!(self, Self::NotGrouped | Self::KeepsEveryGroup)
    }

    fn reason(self) -> &'static str {
        match self {
            Self::NotGrouped => "the model declares no expert groups",
            Self::KeepsEveryGroup => "topk_group keeps every group",
            Self::InvalidGroupCount => "n_group must be at least 1",
            Self::TopkGroupOutOfRange => "topk_group must be between 1 and n_group",
            Self::UnevenGroups => "num_experts is not divisible by n_group",
            Self::EmptyGroup => "every group must hold at least one expert",
            Self::BadScoreShape => "the router scores are not a rank-2 [tokens, num_experts] array",
        }
    }
}

/// Bounds check for [`group_mask_scores`], returning `experts_per_group` when
/// the grouped-routing mask is well defined for `shape`.
///
/// Pure `i32` arithmetic over values already held in the gate struct: no array
/// work, no device round-trip, no `eval`. It runs once per MoE layer per
/// forward and costs nothing measurable.
fn group_mask_plan(shape: &[i32], n_group: i32, topk_group: i32) -> Result<i32, GroupMaskSkip> {
    if shape.len() != 2 {
        return Err(GroupMaskSkip::BadScoreShape);
    }
    let n_experts = shape[1];
    // Before the division below, and so `n_group == 0` cannot divide by zero.
    if n_group <= 0 {
        return Err(GroupMaskSkip::InvalidGroupCount);
    }
    if n_group == 1 {
        return Err(GroupMaskSkip::NotGrouped);
    }
    if topk_group == n_group {
        return Err(GroupMaskSkip::KeepsEveryGroup);
    }
    // Catches both `topk_group == 0` and the negative value a caller's
    // `args.topk_group as i32` produces from a `usize` above `i32::MAX`.
    if !(1..=n_group).contains(&topk_group) {
        return Err(GroupMaskSkip::TopkGroupOutOfRange);
    }
    if n_experts % n_group != 0 {
        return Err(GroupMaskSkip::UnevenGroups);
    }
    // Also rejects an empty score row: `0 % n_group == 0` passes the
    // divisibility test above and only the group width catches it.
    let experts_per_group = n_experts / n_group;
    if experts_per_group < 1 {
        return Err(GroupMaskSkip::EmptyGroup);
    }
    Ok(experts_per_group)
}

/// Report an out-of-range grouped-routing config once per process.
///
/// `tracing::warn!` is a no-op in the `mlxcel` CLI binary, where nothing
/// installs a subscriber, so this has to reach stderr directly. Every MoE layer
/// of a model shares one `(n_group, topk_group)` pair, so one line is the right
/// granularity: firing per layer per token would bury it.
fn report_group_mask_skipped(skip: GroupMaskSkip, shape: &[i32], n_group: i32, topk_group: i32) {
    static REPORTED: AtomicBool = AtomicBool::new(false);
    if REPORTED.swap(true, Ordering::Relaxed) {
        return;
    }
    eprintln!(
        "warning: grouped MoE expert routing is disabled because {}. config n_group={n_group}, \
         topk_group={topk_group}; router scores {shape:?}. Every token now routes as if the \
         model declared no expert groups, which changes which experts it selects. Correct \
         n_group / topk_group in the model's config.json.",
        skip.reason()
    );
}

/// What [`group_mask_scores_with_fill`] writes into the experts of a dropped
/// group.
///
/// [`Zero`](Self::Zero) is upstream `bailing_moe` / `bailing_moe_linear` /
/// DeepSeek: the dropped experts score 0, which is below any sigmoid or
/// softmax score they could hold. It is wrong when a router correction bias
/// can make a **kept** score negative, because 0 then outranks it: upstream
/// `bailing_hybrid` fills `-inf` for that reason. See
/// [`BailingMoeGate`](crate::models::bailing_moe::BailingMoeGate).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GroupMaskFill {
    /// Write `0.0` into the dropped experts' selection scores.
    #[default]
    Zero,
    /// Write `-inf` into the dropped experts' selection scores.
    NegInf,
}

/// How [`group_mask_scores_by`] ranks the expert groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupScore {
    /// The sum of a group's two largest scores (DeepSeek-V3).
    TopTwoSum,
    /// A group's largest score (DeepSeek-V2 `group_limited_greedy`).
    Max,
}

/// Group-based expert masking for MoE gates with n_group > 1.
///
/// Selects the top `topk_group` expert groups (by sum of up to two highest scores per group)
/// and fills the scores of experts in non-selected groups with `0.0`.
///
/// Used by: AfMoE, DeepSeekV3 (and DeepSeekV2's sigmoid router, which runs its
///          gate), DeepSeekV32, Dots1, ExaOneMoe, GLM4Moe, GLM4MoeLite,
///          HyV4Moe, MiMoV2Flash, SolarOpen.
///
/// # Bounds
///
/// `n_group` and `topk_group` arrive straight from `config.json` on seven of the
/// eight call sites, and this function is the floor that keeps a bad pair from
/// reaching MLX. When the mask is not well defined it returns the scores
/// unmasked and reports the config once, rather than computing a negative `k`:
///
/// - `topk_group == n_group + 1` gives `k == -1`, and [`slice_axis`] reads that
///   `end` as "to the end of the axis", so the bottom-k slice became the whole
///   group axis and every group was zeroed. Nothing threw. Callers gather their
///   combine weights from an untouched copy of the scores, so an all-equal
///   selection row silently handed routing to `argpartition`'s tie-break order
///   while the weights stayed plausible: the router was off, the output was not.
/// - `n_group + 2 <= topk_group <= 2 * n_group - 1` resolved `end` to
///   `n_group + k` and zeroed the wrong *number* of groups. Also silent.
/// - `topk_group >= 2 * n_group`, and any negative `topk_group`, drove
///   `argpartition`'s `kth` out of range. `mlxcel_core::argpartition` is
///   declared non-`Result`, so the MLX throw was an uncatchable abort at the
///   first forward pass rather than a load error.
/// - `topk_group == 0` gives `k == n_group`, zeroing every group.
/// - `n_experts % n_group != 0` truncated `experts_per_group` and threw in the
///   reshape.
///
/// This is not a substitute for load-time validation. A family that wants a bad
/// config to be a load error keeps its own check, as Bailing MoE does in
/// `ModelArgs::validate_routing`.
///
/// Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/deepseek_v3.py (group_expert_select)
pub fn group_mask_scores(scores: &MlxArray, n_group: i32, topk_group: i32) -> UniquePtr<MlxArray> {
    group_mask_scores_with_fill(scores, n_group, topk_group, GroupMaskFill::Zero)
}

/// [`group_mask_scores`] with a caller-chosen fill for the dropped experts.
///
/// Upstream Bailing Hybrid and Omoikane use
/// [`GroupMaskFill::NegInf`]: a router correction bias can drive a **kept**
/// score below zero, and the zero fill would then rank every dropped expert
/// above it. The mask itself is identical, including the skip when
/// `topk_group == n_group` and the unmasked fallback for an out-of-range pair.
///
/// Used by: [`group_mask_scores`], BailingMoe and BailingMoeLinear (`Zero`),
///          Bailing Hybrid, BailingMoeV3 and Omoikane (`NegInf`).
pub fn group_mask_scores_with_fill(
    scores: &MlxArray,
    n_group: i32,
    topk_group: i32,
    fill: GroupMaskFill,
) -> UniquePtr<MlxArray> {
    group_mask_scores_by(scores, n_group, topk_group, GroupScore::TopTwoSum, fill)
}

/// [`group_mask_scores_with_fill`] with a caller-chosen group ranking. The
/// bounds and the unmasked fallback of [`group_mask_scores`] apply.
///
/// Used by: [`group_mask_scores_with_fill`] (`TopTwoSum`), DeepSeekV2 (`Max`).
pub fn group_mask_scores_by(
    scores: &MlxArray,
    n_group: i32,
    topk_group: i32,
    group_score: GroupScore,
    fill: GroupMaskFill,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(scores);
    let experts_per_group = match group_mask_plan(&shape, n_group, topk_group) {
        Ok(experts_per_group) => experts_per_group,
        Err(skip) => {
            if skip.is_config_error() {
                report_group_mask_skipped(skip, &shape, n_group, topk_group);
            }
            return mlxcel_core::copy(scores);
        }
    };
    let n = shape[0];
    let n_experts = shape[1];

    // Unflatten: [n, n_experts] -> [n, n_group, experts_per_group]
    let grouped = mlxcel_core::reshape(scores, &[n, n_group, experts_per_group]);

    // [n, n_group, 1]. A singleton already is its group's score.
    let group_scores = match group_score {
        _ if experts_per_group == 1 => mlxcel_core::copy(&grouped),
        GroupScore::Max => mlxcel_core::max_axis(&grouped, -1, true),
        GroupScore::TopTwoSum => {
            let neg_grouped = mlxcel_core::negative(&grouped);
            let part_idx = mlxcel_core::argpartition(&neg_grouped, 1, -1);
            let top2_idx = slice_axis(&part_idx, -1, 0, 2);
            let top2_vals = mlxcel_core::take_along_axis(&grouped, &top2_idx, -1);
            mlxcel_core::sum_axis(&top2_vals, -1, true)
        }
    };

    // Find bottom-k groups to drop (k = n_group - topk_group)
    let k = n_group - topk_group;
    let group_idx = mlxcel_core::argpartition(&group_scores, k - 1, -2); // [n, n_group, 1]
    let group_idx = slice_axis(&group_idx, -2, 0, k); // [n, k, 1]

    // Fill the experts of the dropped groups. See [`GroupMaskFill`] for why the
    // value is not always 0.
    let value = match fill {
        GroupMaskFill::Zero => 0.0,
        GroupMaskFill::NegInf => f32::NEG_INFINITY,
    };
    let fill_value = mlxcel_core::full_f32(&[1], value, mlxcel_core::array_dtype(&grouped));
    let grouped = mlxcel_core::put_along_axis(&grouped, &group_idx, &fill_value, -2);

    // Flatten back: [n, n_group, experts_per_group] -> [n, n_experts]
    mlxcel_core::reshape(&grouped, &[n, n_experts])
}

/// Load an MLX-native NVFP4 expert plane where the running backend can run it.
///
/// Where NVFP4 is native (Metal, CUDA, and ROCm since lablup/mlxcel#2617)
/// this returns the layer and fails the test with `what` if the load failed.
/// On a backend whose capability table marks the mode `ConvertTo(Affine)`,
/// as ROCm's did from lablup/mlxcel#1806 until then, only ModelOpt
/// checkpoints are converted at load and an MLX-native plane is refused by
/// design. There this asserts that the refusal names the plane and the mode,
/// prints the skip, and returns `None`, so the caller stops before the parts
/// of the test that need the loaded layer.
#[cfg(test)]
pub(crate) fn expect_native_nvfp4_load<T>(
    loaded: Result<T, String>,
    prefix: &str,
    what: &str,
) -> Option<T> {
    use mlxcel_core::hardware::{QuantMode, QuantModeSupport, quant_mode_support};
    if quant_mode_support(QuantMode::Nvfp4) == QuantModeSupport::Native {
        return Some(loaded.unwrap_or_else(|e| panic!("{what}: {e}")));
    }
    let Err(err) = loaded else {
        panic!("{what}: an NVFP4 plane must be refused on a backend without a native NVFP4 kernel");
    };
    assert!(err.contains(prefix) && err.contains("nvfp4"), "{err}");
    eprintln!(
        "skipping the rest of `{what}`: this backend has no native NVFP4 kernel and refuses \
         MLX-native NVFP4 planes at load (lablup/mlxcel#1806)"
    );
    None
}

/// An NVFP4 expert plane (group 16, 4-bit, no zero points): 3 experts, out
/// 4, in 64, so 8 packed words and 4 groups per row. Loader-only fixture;
/// no kernel runs on it.
#[cfg(test)]
pub(crate) fn nvfp4_expert_plane(prefix: &str) -> WeightMap {
    // uint32 codes and uint8 E4M3 scales, as MLX packs NVFP4; the loaders
    // refuse any other dtype for either (issue #4119).
    let mut plane = WeightMap::new();
    for (leaf, last, dt) in [("weight", 8, dtype::UINT32), ("scales", 4, dtype::UINT8)] {
        plane.insert(
            format!("{prefix}.{leaf}"),
            mlxcel_core::zeros(&[3, 4, last], dt),
        );
    }
    plane
}

/// Insert the per-expert plane the ModelOpt NVFP4 direct transcode leaves at
/// `{base}` (`experts.{e}.{proj}`): native NVFP4 `weight` / `scales` and the
/// `[1]` f32 `weight_scale_2` as `global_scale` (issue #2351). Deterministic
/// values from `seed`; `out` x `input` with `input` a multiple of 16.
#[cfg(test)]
pub(crate) fn insert_modelopt_expert_plane(
    weights: &mut WeightMap,
    base: &str,
    out: i32,
    input: i32,
    scale2: f32,
    seed: u32,
) {
    let values: Vec<f32> = (0..out * input)
        .map(|i| {
            (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) % 1000) as f32 - 500.0)
                / 5000.0
        })
        .collect();
    let q = mlxcel_core::quantize_weights_with_mode(
        &mlxcel_core::from_slice_f32(&values, &[out, input]),
        16,
        4,
        "nvfp4",
    );
    weights.insert(
        format!("{base}.weight"),
        mlxcel_core::quantized_weights_w(&q),
    );
    weights.insert(
        format!("{base}.scales"),
        mlxcel_core::quantized_weights_scales(&q),
    );
    weights.insert(
        format!("{base}.global_scale"),
        mlxcel_core::from_slice_f32(&[scale2], &[1]),
    );
}

/// The stacked `[num_experts]` output multiplier at `{prefix}.inv_global_scale`.
#[cfg(test)]
pub(crate) fn stacked_inv_global_scale(weights: &WeightMap, prefix: &str) -> Vec<f32> {
    let key = format!("{prefix}.{INV_GLOBAL_SCALE_LEAF}");
    let arr = weights
        .get(&key)
        .unwrap_or_else(|| panic!("{key} was not stacked"));
    assert!(
        !weights.contains_key(&format!("{prefix}.global_scale")),
        "{prefix}: the sidecar must not land on mlx-lm's native key"
    );
    let arr = mlxcel_core::astype(arr, dtype::FLOAT32);
    mlxcel_core::eval(&arr);
    assert_eq!(
        mlxcel_core::array_shape(&arr).len(),
        1,
        "{key} must be rank 1"
    );
    mlxcel_core::utils::array_to_vec_f32(&arr)
}

#[cfg(test)]
#[path = "switch_layers_mxfp_tests.rs"]
mod mxfp_tests;

#[cfg(test)]
#[path = "switch_layers_gather_index_tests.rs"]
mod gather_index_tests;

#[cfg(test)]
#[path = "switch_layers_global_scale_tests.rs"]
mod global_scale_tests;

#[cfg(test)]
#[path = "switch_layers_expert_shape_tests.rs"]
mod expert_shape_tests;

#[cfg(test)]
#[path = "switch_layers_plane_dtype_tests.rs"]
mod plane_dtype_tests;

#[cfg(test)]
#[path = "switch_layers_fused_moe_nvfp4_tests.rs"]
mod fused_moe_nvfp4_tests;

#[cfg(test)]
#[path = "switch_layers_routed_fp4_tests.rs"]
mod routed_fp4_tests;

#[cfg(test)]
#[path = "switch_layers_sorted_gather_test_support.rs"]
mod sorted_gather_test_support;

#[cfg(test)]
#[path = "switch_layers_sorted_gather_history_tests.rs"]
mod sorted_gather_history_tests;

#[cfg(test)]
#[path = "switch_layers_sorted_gather_layout_tests.rs"]
mod sorted_gather_layout_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// Hold MLX's process-wide default device stable while a Metal-only test
    /// checks availability and runs its graph. Parallel libtest workers can
    /// otherwise observe a temporary CPU guard from an unrelated test and
    /// either skip this test or make the kernel decline midway through it.
    /// `mlx_test_guard` holds the default-device lock and also keeps the graph
    /// off the GPU stream while another test evaluates there (issue #3660).
    fn metal_kernel_or_skip() -> Option<crate::models::embedding_test_support::MlxTestGuard> {
        let device = crate::models::embedding_test_support::mlx_test_guard();
        if !mlxcel_core::metal_is_available() {
            eprintln!("no Metal backend; the switch_gate_up kernel is Metal, skipping");
            return None;
        }
        Some(device)
    }

    /// 1-bit expert stacks would reach MLX's `gather_qmm`, which has no 1-bit
    /// kernel; they are refused at load with the prefix named (issue #1370).
    #[test]
    fn switch_linear_rejects_one_bit_with_prefix() {
        let mut weights = WeightMap::new();
        // 2 experts, 8 output rows, K = 256: packed_in = 8 words, 2 groups of 128.
        let words = vec![0x5555_5555_u32; 2 * 8 * 8];
        let planes = vec![0.01_f32; 2 * 8 * 2];
        weights.insert(
            "moe.gate_proj.weight".into(),
            mlxcel_core::from_slice_u32(&words, &[2, 8, 8]),
        );
        weights.insert(
            "moe.gate_proj.scales".into(),
            mlxcel_core::from_slice_f32(&planes, &[2, 8, 2]),
        );
        weights.insert(
            "moe.gate_proj.biases".into(),
            mlxcel_core::from_slice_f32(&planes, &[2, 8, 2]),
        );
        let err = SwitchLinear::from_weights_with_mode(&weights, "moe.gate_proj", 128, 1, "affine")
            .err()
            .expect("1-bit expert stack must be refused");
        assert!(err.contains("moe.gate_proj"), "{err}");
        assert!(err.contains("1-bit"), "{err}");
    }

    #[test]
    fn expert_scales_broadcast_over_multiple_tokens_and_experts() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let mut weights = WeightMap::new();
        let gate: Vec<f32> = (0..12).map(|i| (i as f32 + 1.0) / 20.0).collect();
        let up: Vec<f32> = (0..12).map(|i| (i as f32 + 2.0) / 17.0).collect();
        let down: Vec<f32> = (0..12).map(|i| (i as f32 - 4.0) / 19.0).collect();
        weights.insert(
            "moe.gate_proj.weight".into(),
            mlxcel_core::from_slice_f32(&gate, &[2, 3, 2]),
        );
        weights.insert(
            "moe.up_proj.weight".into(),
            mlxcel_core::from_slice_f32(&up, &[2, 3, 2]),
        );
        weights.insert(
            "moe.down_proj.weight".into(),
            mlxcel_core::from_slice_f32(&down, &[2, 2, 3]),
        );
        let moe = SwitchGLU::from_weights_with_mode(&weights, "moe", 64, 4, "affine").unwrap();
        let x_values = [1.0, -0.5, 0.25, 2.0, -1.5, 0.75];
        let index_values = [0_u32, 1, 1, 0, 0, 0];
        let gate_scale_values = [1.0_f32, 1.5];
        let out_scale_values = [0.75_f32, 2.0];
        let x = mlxcel_core::from_slice_f32(&x_values, &[3, 2]);
        let indices = mlxcel_core::from_slice_u32(&index_values, &[3, 2]);
        let gate_scale = mlxcel_core::from_slice_f32(&gate_scale_values, &[2]);
        let out_scale = mlxcel_core::from_slice_f32(&out_scale_values, &[2]);
        let output =
            moe.forward_with_expert_scales(&x, &indices, Some(&gate_scale), Some(&out_scale));
        assert_eq!(mlxcel_core::array_shape(&output), [3, 2, 2]);

        let mut expected = Vec::with_capacity(12);
        for token in 0..3 {
            for selected in 0..2 {
                let expert = index_values[token * 2 + selected] as usize;
                let input = &x_values[token * 2..token * 2 + 2];
                let mut activated = [0.0_f32; 3];
                for (intermediate, activation) in activated.iter_mut().enumerate() {
                    let base = expert * 6 + intermediate * 2;
                    let gate_value = (gate[base] * input[0] + gate[base + 1] * input[1])
                        * gate_scale_values[expert];
                    let up_value = up[base] * input[0] + up[base + 1] * input[1];
                    *activation = gate_value / (1.0 + (-gate_value).exp()) * up_value;
                }
                for hidden in 0..2 {
                    let base = expert * 6 + hidden * 3;
                    let value: f32 = (0..3).map(|i| down[base + i] * activated[i]).sum();
                    expected.push(value * out_scale_values[expert]);
                }
            }
        }
        let expected = mlxcel_core::from_slice_f32(&expected, &[3, 2, 2]);
        assert!(mlxcel_core::item_bool(&mlxcel_core::allclose(
            &output, &expected, 1e-5, 1e-5
        )));
    }

    #[test]
    fn moe_weighted_sum_preserves_bf16_output_dtype() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let expert_f32 = mlxcel_core::from_slice_f32(
            &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, //
                2.0, 4.0, 6.0, 8.0, 1.0, 3.0, 5.0, 7.0,
            ],
            &[2, 2, 4],
        );
        let expert = mlxcel_core::astype(&expert_f32, dtype::BFLOAT16);
        let scores = mlxcel_core::from_slice_f32(&[0.25, 0.75, 0.5, 0.5], &[2, 2]);

        let out = moe_weighted_sum(&expert, &scores, dtype::BFLOAT16);
        mlxcel_core::eval(&out);

        assert_eq!(mlxcel_core::array_shape(&out), vec![2, 4]);
        assert_eq!(mlxcel_core::array_dtype(&out), dtype::BFLOAT16);
    }

    #[test]
    fn moe_weighted_sum_preserves_f16_output_dtype() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let expert_f32 = mlxcel_core::from_slice_f32(
            &[
                1.0, 0.0, 3.0, 0.0, 5.0, 0.0, 7.0, 0.0, //
                0.0, 2.0, 0.0, 4.0, 0.0, 6.0, 0.0, 8.0,
            ],
            &[2, 2, 4],
        );
        let expert = mlxcel_core::astype(&expert_f32, dtype::FLOAT16);
        let scores = mlxcel_core::from_slice_f32(&[0.5, 0.5, 0.25, 0.75], &[2, 2]);

        let out = moe_weighted_sum(&expert, &scores, dtype::FLOAT16);
        mlxcel_core::eval(&out);

        assert_eq!(mlxcel_core::array_shape(&out), vec![2, 4]);
        assert_eq!(mlxcel_core::array_dtype(&out), dtype::FLOAT16);
    }

    #[test]
    fn fused_moe_enabled_defaults_on_and_respects_disable_values() {
        // Unset -> on (default-on as of #282).
        assert!(fused_moe_enabled_from(None));
        // Explicit disable values (case-insensitive, trimmed) -> off.
        for v in ["0", "false", "off", "no", "OFF", "False", " 0 ", "No"] {
            assert!(
                !fused_moe_enabled_from(Some(v)),
                "{v:?} should disable the kernel"
            );
        }
        // Any other value, including empty, -> on.
        for v in ["1", "true", "on", "yes", "", "anything"] {
            assert!(
                fused_moe_enabled_from(Some(v)),
                "{v:?} should keep the kernel on"
            );
        }
    }

    #[test]
    fn switch_gate_up_in_forward_is_single_token_only() {
        assert!(switch_gate_up_preferred_in_forward(1));
        for tokens in 2..=8 {
            assert!(
                !switch_gate_up_preferred_in_forward(tokens),
                "multi-token batch decode of {tokens} tokens loses to gather_qmm"
            );
        }
    }

    #[test]
    fn fused_moe_max_dff_default_is_backend_aware_and_env_overrides() {
        // Unset: Metal keeps the conservative 4096; CUDA (no Metal) uses the
        // higher measured GB10 crossover (#626).
        assert_eq!(fused_moe_max_dff_from(None, true), FUSED_MOE_MAX_DFF_METAL);
        assert_eq!(
            fused_moe_max_dff_from(None, false),
            FUSED_MOE_MAX_DFF_GPU_PORT
        );
        // The CUDA default must exceed Metal's, which is the whole point of #626.
        const { assert!(FUSED_MOE_MAX_DFF_CUDA > FUSED_MOE_MAX_DFF_METAL) };
        // An explicit positive value overrides the default on both backends.
        for metal in [true, false] {
            assert_eq!(fused_moe_max_dff_from(Some("16384"), metal), 16384);
            assert_eq!(fused_moe_max_dff_from(Some("1"), metal), 1);
        }
        // Non-positive or unparseable values fall back to the backend default.
        for bad in ["0", "-1", "abc", "", " 4096"] {
            assert_eq!(
                fused_moe_max_dff_from(Some(bad), true),
                FUSED_MOE_MAX_DFF_METAL
            );
            assert_eq!(
                fused_moe_max_dff_from(Some(bad), false),
                FUSED_MOE_MAX_DFF_GPU_PORT
            );
        }
    }

    #[test]
    fn fused_moe_dff_above_cap_declines_and_at_cap_dispatches() {
        // `forward_fused_kernel` declines the fused path (falling back to
        // gather_qmm) exactly when `dff > max_dff`. Pin that boundary against the
        // resolved cap for both backends and an explicit override, so the decline
        // predicate cannot silently drift away from the cap it enforces.
        let declines =
            |dff: i32, env: Option<&str>, metal: bool| dff > fused_moe_max_dff_from(env, metal);

        // Metal default 4096: at the cap dispatches, one above declines.
        assert!(!declines(FUSED_MOE_MAX_DFF_METAL, None, true));
        assert!(declines(FUSED_MOE_MAX_DFF_METAL + 1, None, true));

        // CUDA default 8192 (ROCm 14336): phi-3.5-moe (Dff 6400) and llama-4-scout
        // (Dff 8192) dispatch.
        assert!(!declines(6400, None, false));
        assert!(!declines(FUSED_MOE_MAX_DFF_GPU_PORT, None, false));
        assert!(declines(FUSED_MOE_MAX_DFF_GPU_PORT + 1, None, false));
        // Mixtral (Dff 14336) takes the fused path on ROCm alone.
        assert_eq!(declines(14336, None, false), !cfg!(feature = "rocm"));

        // Metal keeps 4096, so the same mid-size experts decline there.
        assert!(declines(6400, None, true));

        // An explicit override moves the decline boundary on both backends.
        for metal in [true, false] {
            assert!(!declines(14336, Some("16384"), metal));
            assert!(declines(16385, Some("16384"), metal));
        }
    }

    #[test]
    fn fused_kernel_declines_a_non_affine_expert_plane() {
        // The kernel dequantizes affine codes with zero points and nothing else.
        // A block-float plane ships no `.biases`, so `quantized_parts` declines
        // it before the `mode == "affine"` check is reached, and the caller
        // falls back to `gather_qmm`, which does honour the mode. Families that
        // moved onto this type (Qwen3-MoE and Qwen3-VL-MoE in issue #1884) get
        // this for free once they load a non-affine checkpoint. Nothing here is
        // evaluated: the decline happens on shapes and metadata alone, so no
        // kernel is launched on any backend.
        let (experts, hidden, dff, group) = (2i32, 64i32, 64i32, 32i32);
        let prefix = "model.layers.0.mlp.switch_mlp";
        let mut weights = WeightMap::new();
        for (leaf, out, input) in [
            ("gate_proj", dff, hidden),
            ("up_proj", dff, hidden),
            ("down_proj", hidden, dff),
        ] {
            let (mut w, mut sc) = (Vec::new(), Vec::new());
            for e in 0..experts {
                let n = (out * input) as usize;
                let data: Vec<f32> = (0..n)
                    .map(|i| ((i as i32 + e) % 13) as f32 * 0.05 - 0.3)
                    .collect();
                let dense = mlxcel_core::from_slice_f32(&data, &[out, input]);
                let q = mlxcel_core::quantize_weights_with_mode(&dense, group, 4, "mxfp4");
                assert!(
                    !mlxcel_core::quantized_weights_has_biases(&q),
                    "mxfp4 must not produce zero points"
                );
                w.push(mlxcel_core::quantized_weights_w(&q));
                sc.push(mlxcel_core::quantized_weights_scales(&q));
            }
            weights.insert(
                format!("{prefix}.{leaf}.weight"),
                mlxcel_core::stack_owned(&w, 0),
            );
            weights.insert(
                format!("{prefix}.{leaf}.scales"),
                mlxcel_core::stack_owned(&sc, 0),
            );
        }
        let glu = SwitchGLU::from_weights_with_mode(&weights, prefix, group, 4, "mxfp4")
            .expect("an honest mxfp4 expert plane must load");

        let x = mlxcel_core::from_slice_f32(&vec![0.1f32; hidden as usize], &[1, hidden]);
        let indices = mlxcel_core::from_slice_i32(&[0, 1], &[1, experts]);
        let scores = mlxcel_core::from_slice_f32(&[0.5, 0.5], &[1, experts]);
        assert!(
            glu.forward_fused_kernel(&x, &indices, &scores).is_none(),
            "a non-affine plane must stay on gather_qmm"
        );
    }

    #[test]
    fn switch_gate_up_kernel_refuses_a_backend_without_a_port() {
        if mlxcel_core::metal_is_available() {
            return;
        }
        let dummy = mlxcel_core::from_slice_f32(&[0.0], &[1]);
        let mut up = mlxcel_core::UniquePtr::null();
        let mut gate = mlxcel_core::UniquePtr::null();
        let error = mlxcel_core::moe_switch_gate_up_kernel(
            &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, 1, 64, &mut up,
            &mut gate,
        )
        .expect_err("missing Metal port must return an error across FFI");
        assert!(error.to_string().contains("moe_switch_gate_up_kernel"));
        assert!(up.is_null() && gate.is_null());
    }

    /// Affine 4-bit `switch_mlp` fixture for the switch gate/up kernel tests:
    /// three stacked planes under `model.layers.0.mlp.switch_mlp`, bf16-valued
    /// dense quantized with per-group affine zero points. `out`/`input` are
    /// the gate and up planes' geometry; the down plane mirrors them.
    fn affine_switch_glu_fixture(experts: i32, out: i32, input: i32, group: i32) -> SwitchGLU {
        let prefix = "model.layers.0.mlp.switch_mlp";
        let mut weights = WeightMap::new();
        for (leaf, o, i) in [
            ("gate_proj", out, input),
            ("up_proj", out, input),
            ("down_proj", input, out),
        ] {
            let (mut w, mut s, mut b) = (Vec::new(), Vec::new(), Vec::new());
            for e in 0..experts {
                let n = (o * i) as usize;
                let data: Vec<f32> = (0..n)
                    .map(|j| ((j as i32 * 7 + e * 3) % 17) as f32 * 0.04 - 0.3)
                    .collect();
                let dense = mlxcel_core::astype(
                    &mlxcel_core::from_slice_f32(&data, &[o, i]),
                    dtype::BFLOAT16,
                );
                let q = mlxcel_core::quantize_weights_with_mode(&dense, group, 4, "affine");
                assert!(
                    mlxcel_core::quantized_weights_has_biases(&q),
                    "affine must produce zero points"
                );
                w.push(mlxcel_core::quantized_weights_w(&q));
                s.push(mlxcel_core::quantized_weights_scales(&q));
                b.push(mlxcel_core::quantized_weights_biases(&q));
            }
            weights.insert(
                format!("{prefix}.{leaf}.weight"),
                mlxcel_core::stack_owned(&w, 0),
            );
            weights.insert(
                format!("{prefix}.{leaf}.scales"),
                mlxcel_core::stack_owned(&s, 0),
            );
            weights.insert(
                format!("{prefix}.{leaf}.biases"),
                mlxcel_core::stack_owned(&b, 0),
            );
        }
        SwitchGLU::from_weights_with_mode(&weights, prefix, group, 4, "affine")
            .expect("an honest affine expert plane must load")
    }

    #[test]
    fn switch_gate_up_kernel_matches_the_gather_path() {
        // The kernel is Metal; skip on a CPU-only build (CI has no GPU
        // backend, so the gathers below would not run there either).
        let Some(_device) = metal_kernel_or_skip() else {
            return;
        };
        // k_size % 512 == 0 and n_size % 8 == 0 are the kernel's reduction
        // gate, so the fixture hides 512 and 256.
        let (experts, hidden, dff, group) = (4i32, 512i32, 256i32, 64i32);
        let glu = affine_switch_glu_fixture(experts, dff, hidden, group);

        for (tokens, ids) in [
            (1i32, vec![0i32, 2]),
            // Adjacent tokens sharing expert 0: the route pairing computes
            // token 1's row from token 0's threadgroup and skips its own.
            (3, vec![0, 2, 0, 3, 1, 2]),
        ] {
            let x: Vec<f32> = (0..(tokens * hidden) as usize)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
                .collect();
            let x = mlxcel_core::astype(
                &mlxcel_core::from_slice_f32(&x, &[tokens, hidden]),
                dtype::BFLOAT16,
            );
            let indices = mlxcel_core::astype(
                &mlxcel_core::from_slice_i32(&ids, &[tokens, 2]),
                dtype::UINT32,
            );

            // The gather path the kernel replaces, built by hand so the
            // comparison does not depend on the kill switch.
            let x_exp = mlxcel_core::expand_dims_multi(&x, &[-3, -2]);
            let gi = prepare_gather_indices(&x_exp, &indices);
            let lhs = gi.lhs.as_deref();
            let x_gate = glu.gate_proj.forward_indexed(&x_exp, lhs, &gi.rhs, false);
            let x_up = glu.up_proj.forward_indexed(&x_exp, lhs, &gi.rhs, false);
            let expected = mlxcel_core::squeeze_axis(&glu.activate(&x_gate, &x_up), -2);

            let output = glu
                .forward_switch_gate_up_kernel(&x, &indices)
                .expect("supported fixture must use the Metal kernel");
            assert_eq!(
                mlxcel_core::array_shape(&output),
                vec![tokens, 2, dff],
                "tokens {tokens}: the kernel path must return [tokens, k, dff]"
            );
            assert!(
                mlxcel_core::item_bool(&mlxcel_core::allclose(&output, &expected, 1e-2, 1e-2)),
                "tokens {tokens}: the kernel path must match the gather path"
            );
        }
    }

    #[test]
    fn switch_gate_up_kernel_matches_the_gather_path_with_down() {
        // The kernel is Metal; skip on a CPU-only build (CI has no GPU
        // backend, so the gathers below would not run there either).
        let Some(_device) = metal_kernel_or_skip() else {
            return;
        };
        let (experts, hidden, dff, group) = (4i32, 512i32, 256i32, 64i32);
        let glu = affine_switch_glu_fixture(experts, dff, hidden, group);

        for (tokens, ids) in [
            (1i32, vec![0i32, 2]),
            // Adjacent tokens sharing expert 0: the route pairing computes
            // token 1's row from token 0's threadgroup and skips its own.
            (3, vec![0, 2, 0, 3, 1, 2]),
        ] {
            let x: Vec<f32> = (0..(tokens * hidden) as usize)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
                .collect();
            let x = mlxcel_core::astype(
                &mlxcel_core::from_slice_f32(&x, &[tokens, hidden]),
                dtype::BFLOAT16,
            );
            let indices = mlxcel_core::astype(
                &mlxcel_core::from_slice_i32(&ids, &[tokens, 2]),
                dtype::UINT32,
            );

            // The full gather path `forward` replaces, built by hand so the
            // comparison does not depend on the kill switch: gate/up, the
            // activation, then the down projection on the gather layout.
            let x_exp = mlxcel_core::expand_dims_multi(&x, &[-3, -2]);
            let gi = prepare_gather_indices(&x_exp, &indices);
            let lhs = gi.lhs.as_deref();
            let x_gate = glu.gate_proj.forward_indexed(&x_exp, lhs, &gi.rhs, false);
            let x_up = glu.up_proj.forward_indexed(&x_exp, lhs, &gi.rhs, false);
            let activated = glu.activate(&x_gate, &x_up);
            let expected = mlxcel_core::squeeze_axis(
                &glu.down_proj
                    .forward_indexed(&activated, None, &gi.rhs, false),
                -2,
            );

            assert!(glu.forward_switch_gate_up_kernel(&x, &indices).is_some());
            let output = glu.forward(&x, &indices);
            assert_eq!(
                mlxcel_core::array_shape(&output),
                vec![tokens, 2, hidden],
                "tokens {tokens}: the kernel path must return [tokens, k, hidden]"
            );
            assert!(
                mlxcel_core::item_bool(&mlxcel_core::allclose(&output, &expected, 1e-2, 1e-2)),
                "tokens {tokens}: the kernel path must match the gather path"
            );
        }
    }

    /// Directory of a real OLMoE checkpoint: `MLXCEL_TEST_OLMOE_DIR`, else the
    /// mlxcel store copy of `mlx-community/OLMoE-1B-7B-0125-Instruct-4bit`.
    fn real_olmoe_checkpoint() -> Option<std::path::PathBuf> {
        let dir = std::env::var_os("MLXCEL_TEST_OLMOE_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| {
                    std::path::PathBuf::from(h)
                        .join(".cache/mlxcel/models/mlx-community/OLMoE-1B-7B-0125-Instruct-4bit")
                })
            })?;
        dir.join("config.json").exists().then_some(dir)
    }

    /// On a real (quantized) checkpoint the kernel branch of `forward` must
    /// fire and match the hand-built gather path, so the wire-in's live
    /// coverage holds beyond the synthetic fixture. OLMoE-1B-7B-0125-4bit:
    /// 64 experts, top_k 8, affine q4 group 64, hidden 2048, dff 1024, f16
    /// planes whose scales and biases share the activation dtype.
    #[test]
    #[ignore = "needs an OLMoE checkpoint (mlx-community/OLMoE-1B-7B-0125-Instruct-4bit or MLXCEL_TEST_OLMOE_DIR)"]
    fn switch_gate_up_kernel_matches_the_gather_path_on_a_real_olmoe() {
        // The kernel is Metal; skip on a CPU-only build.
        let Some(_device) = metal_kernel_or_skip() else {
            return;
        };
        let Some(dir) = real_olmoe_checkpoint() else {
            eprintln!("skipping: no OLMoE checkpoint found");
            return;
        };
        let (model, _) = crate::models::olmoe::OlmoeModel::load(&dir).unwrap();
        // One layer's experts drive both paths on the same real planes.
        let glu = &model.layers[0].mlp.experts;

        // Real activations as the input: the embedding forward of a token
        // batch, flattened to decode's [tokens, hidden]. The checkpoint is
        // f16 throughout, so the activation keeps the planes' scales dtype.
        let ids = mlxcel_core::from_slice_i32(&[9707, 11, 1879, 0, 358, 1079, 264], &[1, 7]);
        let hidden_states = model.embed_tokens.forward(&ids);
        let hidden = mlxcel_core::array_shape(&hidden_states)[2];
        let tokens = 7i32;
        let x = mlxcel_core::reshape(&hidden_states, &[tokens, hidden]);

        // Deterministic top_k=8 routes with repeats and adjacent pairs.
        let top_k = 8i32;
        let mut routes = Vec::new();
        for t in 0..tokens {
            for j in 0..top_k {
                routes.push((t * 9 + j * 5) % 64);
            }
        }
        let indices = mlxcel_core::astype(
            &mlxcel_core::from_slice_i32(&routes, &[tokens, top_k]),
            dtype::UINT32,
        );

        // The kernel branch must actually fire: a silent decline would
        // compare gather against gather and validate nothing.
        let activated = glu
            .forward_switch_gate_up_kernel(&x, &indices)
            .expect("the kernel gate must accept an affine q4 OLMoE plane at decode shapes");

        // The gather path the wire-in replaces, built by hand.
        let x_exp = mlxcel_core::expand_dims_multi(&x, &[-3, -2]);
        let gi = prepare_gather_indices(&x_exp, &indices);
        let lhs = gi.lhs.as_deref();
        let x_gate = glu.gate_proj.forward_indexed(&x_exp, lhs, &gi.rhs, false);
        let x_up = glu.up_proj.forward_indexed(&x_exp, lhs, &gi.rhs, false);
        let expected_activated = mlxcel_core::squeeze_axis(&glu.activate(&x_gate, &x_up), -2);
        assert!(
            mlxcel_core::item_bool(&mlxcel_core::allclose(
                &activated,
                &expected_activated,
                1e-2,
                1e-2
            )),
            "the kernel activation must match the gather path on the real planes"
        );

        // The full `forward` (kernel gate/up + indexed down) against the full
        // hand-built gather path, at tokens*top_k = 56, just under the sorted
        // threshold.
        let output = glu.forward(&x, &indices);
        let down = glu.down_proj.forward_indexed(
            &mlxcel_core::expand_dims(&expected_activated, -2),
            None,
            &gi.rhs,
            false,
        );
        let expected = mlxcel_core::squeeze_axis(&down, -2);
        assert_eq!(
            mlxcel_core::array_shape(&output),
            mlxcel_core::array_shape(&expected),
            "forward must return the gather path's shape"
        );
        assert!(
            mlxcel_core::item_bool(&mlxcel_core::allclose(&output, &expected, 1e-2, 1e-2)),
            "forward's kernel path must match the gather path on the real planes"
        );
    }

    #[test]
    fn switch_linear_stacks_individual_quantized_experts() {
        // Per-expert affine 4-bit layout (Qwen1.5-MoE / Qwen2-MoE checkpoints):
        // weight [out, in/8], scales/biases [out, in/group_size], stored under
        // `experts.{idx}.gate_proj.*` instead of a stacked `switch_mlp` tensor.
        let out = 4i32;
        let group = 64i32;
        let in_dim = 64i32; // a single quantization group
        let packed_in = in_dim / 8; // 4-bit packs 8 weights per uint32 column
        let num_groups = in_dim / group;
        let root = "model.layers.0.mlp";

        let mut weights = WeightMap::new();
        for e in 0..3 {
            // Packed codes are uint32, as MLX packs them (issue #4119).
            weights.insert(
                format!("{root}.experts.{e}.gate_proj.weight"),
                mlxcel_core::zeros(&[out, packed_in], dtype::UINT32),
            );
            weights.insert(
                format!("{root}.experts.{e}.gate_proj.scales"),
                mlxcel_core::from_slice_f32(
                    &vec![1.0; (out * num_groups) as usize],
                    &[out, num_groups],
                ),
            );
            weights.insert(
                format!("{root}.experts.{e}.gate_proj.biases"),
                mlxcel_core::from_slice_f32(
                    &vec![0.0; (out * num_groups) as usize],
                    &[out, num_groups],
                ),
            );
        }

        let sl =
            SwitchLinear::from_weights(&weights, &format!("{root}.switch_mlp.gate_proj"), group, 4)
                .expect("per-expert stacking should load through the shared loader");
        let parts = sl
            .quantized_parts()
            .expect("stacked per-expert weights should yield a quantized SwitchLinear");
        assert_eq!(
            mlxcel_core::array_shape(parts.weight),
            vec![3, out, packed_in]
        );
        assert_eq!(
            parts.bits, 4,
            "bits inferred from packed weight/scales shapes"
        );
        assert_eq!(parts.group_size, group);
        assert_eq!(parts.mode, "affine");
    }

    /// Affine 4-bit expert planes in the pre-stacked `switch_mlp` layout that
    /// mlx-community conversions ship, as a standalone map. Thin wrapper over
    /// the module-level [`super::insert_stacked_quantized_expert_plane`], which
    /// the per-family guard tests share.
    fn stacked_quantized_experts(
        prefix: &str,
        experts: i32,
        out: i32,
        packed_in: i32,
        num_groups: i32,
    ) -> WeightMap {
        let mut weights = WeightMap::new();
        super::insert_stacked_quantized_expert_plane(
            &mut weights,
            prefix,
            experts,
            out,
            packed_in,
            num_groups,
        );
        weights
    }

    #[test]
    fn stacked_experts_outlive_the_weight_map_they_were_borrowed_from() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // The per-expert stack is now built from pointers borrowed out of the
        // `WeightMap` rather than from copies (issue #948). That is only sound
        // because the C++ `stack` shim copies each refcounted `mx::array` handle
        // into its own vector, so the stacked graph node keeps its inputs alive
        // on its own. Dropping the map before evaluating anything exercises that
        // ordering end to end. Treat it as a tripwire rather than a proof: a
        // stack that held a borrow would be reading freed memory here, and freed
        // memory often still reads back intact, so a pass is weaker evidence
        // than the by-value `push_back` in the shim.
        let root = "model.layers.0.mlp";
        let prefix = format!("{root}.switch_mlp.gate_proj");
        let mut weights = WeightMap::new();
        for e in 0..3 {
            let base = (e + 1) as f32;
            weights.insert(
                format!("{root}.experts.{e}.gate_proj.weight"),
                mlxcel_core::from_slice_f32(&[base, base + 0.5, base + 1.0, base + 1.5], &[2, 2]),
            );
            weights.insert(
                format!("{root}.experts.{e}.gate_proj.scales"),
                mlxcel_core::from_slice_f32(&[base, base], &[2, 1]),
            );
        }

        let (
            StackedParts {
                weight,
                scales,
                biases,
                ..
            },
            found,
        ) = stack_individual_experts_with_count(&weights, &prefix)
            .unwrap()
            .expect("per-expert layout");
        assert_eq!(found, 3, "the contiguous expert count must be unchanged");
        let scales = scales.expect("expert 0 carries scales, so scales are stacked");
        assert!(biases.is_none(), "expert 0 carries no biases");

        // The whole point: the source map is gone before anything is evaluated.
        drop(weights);
        mlxcel_core::eval(&weight);
        mlxcel_core::eval(&scales);

        assert_eq!(mlxcel_core::array_shape(&weight), vec![3, 2, 2]);
        assert_eq!(mlxcel_core::array_shape(&scales), vec![3, 2, 1]);

        // Values, not just shapes: a stack that silently read the wrong memory
        // would still have the right shape.
        for e in 0..3i32 {
            let first = mlxcel_core::slice(&weight, &[e, 0, 0], &[e + 1, 1, 1]);
            mlxcel_core::eval(&first);
            assert_eq!(
                mlxcel_core::item_f32(&first),
                (e + 1) as f32,
                "expert {e} landed at the wrong plane or read freed memory"
            );
        }
    }

    #[test]
    fn switch_linear_rejects_quantization_params_that_would_abort_gather_qmm() {
        // The MoE loader never calls `reconcile_quantization_layout`, so the
        // shared reconciler guard does not cover it. It reaches MLX through
        // `gather_qmm`, which shares `extract_quantized_matmul_dims` (and its
        // `w.shape(-1) * 32 / bits` division) with the dense path, so a hostile
        // pair aborts the process at the first routed forward pass. If this
        // guard regresses the C++ throw takes this whole test binary down with
        // SIGABRT rather than failing cleanly.
        let group = 64i32;
        let in_dim = 64i32;
        let packed_in = in_dim / 8; // 4-bit packs 8 weights per uint32 column
        let num_groups = in_dim / group;
        let root = "model.layers.0.mlp";
        let stacked_prefix = format!("{root}.switch_mlp.gate_proj");

        let hostile = [
            (64, 0, "bits"),
            (64, -4, "bits"),
            (64, 33, "bits"),
            (0, 4, "group_size"),
            (-64, 4, "group_size"),
        ];

        // Pre-stacked layout.
        let stacked = stacked_quantized_experts(&stacked_prefix, 3, 4, packed_in, num_groups);
        SwitchLinear::from_weights(&stacked, &stacked_prefix, group, 4)
            .expect("the honest pair must still load");
        for (group_size, bits, field) in hostile {
            let err = SwitchLinear::from_weights(&stacked, &stacked_prefix, group_size, bits)
                .err()
                .unwrap_or_else(|| {
                    panic!("stacked experts must reject group_size {group_size} / bits {bits}")
                });
            assert!(err.contains(field), "unhelpful error: {err}");
        }

        // Per-expert layout, which reaches the same constructor through
        // `stack_individual_experts` instead.
        let mut per_expert = WeightMap::new();
        for e in 0..3 {
            // Packed codes are uint32, as MLX packs them (issue #4119).
            per_expert.insert(
                format!("{root}.experts.{e}.gate_proj.weight"),
                mlxcel_core::zeros(&[4, packed_in], dtype::UINT32),
            );
            for (leaf, last, value) in [("scales", num_groups, 1.0), ("biases", num_groups, 0.0)] {
                per_expert.insert(
                    format!("{root}.experts.{e}.gate_proj.{leaf}"),
                    mlxcel_core::from_slice_f32(&vec![value; (4 * last) as usize], &[4, last]),
                );
            }
        }
        SwitchLinear::from_weights(&per_expert, &stacked_prefix, group, 4)
            .expect("the honest pair must still load from the per-expert layout");
        for (group_size, bits, field) in hostile {
            let err = SwitchLinear::from_weights(&per_expert, &stacked_prefix, group_size, bits)
                .err()
                .unwrap_or_else(|| {
                    panic!("per-expert stacking must reject group_size {group_size} / bits {bits}")
                });
            assert!(err.contains(field), "unhelpful error: {err}");
        }

        // A non-quantized expert plane carries no packing at all, so the params
        // are irrelevant there and must not be enforced.
        let mut regular = WeightMap::new();
        regular.insert(
            format!("{stacked_prefix}.weight"),
            mlxcel_core::from_slice_f32(&vec![0.0; 3 * 4 * 8], &[3, 4, 8]),
        );
        SwitchLinear::from_weights(&regular, &stacked_prefix, 0, 0)
            .expect("a non-quantized expert plane must not be gated on quantization params");
    }

    #[test]
    fn switch_linear_rejects_a_mode_that_would_abort_gather_qmm() {
        // `SwitchLinear::from_weights` hardcodes `"affine"`, but
        // `from_weights_with_mode` is `pub` and takes an unbounded `&str`, and
        // the string it is handed is stored verbatim and passed to `gather_qmm`
        // on every routed forward pass (issue #973). A regression here takes the
        // whole test binary down with SIGABRT rather than failing cleanly, which
        // is why the assertions stop at the load `Result`.
        let group = 64i32;
        let in_dim = 64i32;
        let packed_in = in_dim / 8;
        let num_groups = in_dim / group;
        let prefix = "model.layers.0.mlp.switch_mlp.gate_proj";
        let stacked = stacked_quantized_experts(prefix, 3, 4, packed_in, num_groups);

        // Positive control first, so a guard that rejects everything quantized
        // cannot pass this test.
        SwitchLinear::from_weights_with_mode(&stacked, prefix, group, 4, "affine")
            .expect("an honest affine plane must still load");

        for mode in HOSTILE_QUANT_MODES {
            let err = SwitchLinear::from_weights_with_mode(&stacked, prefix, group, 4, mode)
                .err()
                .unwrap_or_else(|| panic!("stacked experts must reject mode {mode:?}"));
            assert!(
                err.contains("mode") && err.contains("gate_proj"),
                "the message must name the field and the prefix: {err}"
            );
        }

        // A parseable mode that contradicts the plane aborts in MLX just as
        // hard: these experts carry zero points, so block-float is a lie.
        for mode in ["mxfp4", "mxfp8", "nvfp4"] {
            let err = SwitchLinear::from_weights_with_mode(&stacked, prefix, group, 4, mode)
                .err()
                .unwrap_or_else(|| panic!("block-float over a .biases plane must be rejected"));
            assert!(err.contains("biases"), "unhelpful error: {err}");
        }

        // And the mirror: an affine declaration over a plane with no zero points
        // is the case that reaches `Biases must be provided for affine
        // quantization`.
        // uint32 codes and uint8 scales, as MLX packs a block-float plane;
        // the loader refuses any other dtype for either (issue #4119).
        let mut no_biases = WeightMap::new();
        for (leaf, last, dt) in [
            ("weight", packed_in, dtype::UINT32),
            ("scales", num_groups, dtype::UINT8),
        ] {
            no_biases.insert(
                format!("{prefix}.{leaf}"),
                mlxcel_core::zeros(&[3, 4, last], dt),
            );
        }
        SwitchLinear::from_weights_with_mode(&no_biases, prefix, group, 4, "mxfp4")
            .expect("an honest block-float plane must still load");
        let err = SwitchLinear::from_weights_with_mode(&no_biases, prefix, group, 4, "affine")
            .err()
            .unwrap_or_else(|| panic!("affine over a plane with no zero points must be rejected"));
        assert!(err.contains("biases"), "unhelpful error: {err}");

        // A non-quantized expert plane carries no mode at all.
        let mut regular = WeightMap::new();
        regular.insert(
            format!("{prefix}.weight"),
            mlxcel_core::from_slice_f32(&vec![0.0; 3 * 4 * 8], &[3, 4, 8]),
        );
        SwitchLinear::from_weights_with_mode(&regular, prefix, group, 4, "optiq")
            .expect("a non-quantized expert plane must not be gated on the declared mode");
    }

    /// Issue #1806: a stacked NVFP4 expert plane on a backend with no NVFP4
    /// kernel fails the load naming the layer, instead of aborting in
    /// `gather_qmm`; where the backend runs NVFP4 it still loads.
    #[test]
    fn switch_linear_refuses_a_mode_the_backend_cannot_run() {
        use mlxcel_core::hardware::{QuantMode, QuantModeSupport, quant_mode_support};
        let prefix = "model.layers.0.mlp.switch_mlp.up_proj";
        let plane = nvfp4_expert_plane(prefix);
        let loaded = SwitchLinear::from_weights_with_mode(&plane, prefix, 16, 4, "nvfp4");
        match quant_mode_support(QuantMode::Nvfp4) {
            QuantModeSupport::Native => {
                loaded.expect("a backend with native NVFP4 must keep loading it");
            }
            _ => {
                let err = loaded
                    .err()
                    .expect("NVFP4 experts must be refused on this backend");
                assert!(err.contains(prefix) && err.contains("nvfp4"), "{err}");
            }
        }
    }

    #[test]
    fn switch_linear_rejects_an_expert_plane_whose_packing_mlx_would_reject() {
        // The bit-width inference falls back to the declared `bits` whenever the
        // shapes solve to something outside the supported widths, which stores a
        // triple MLX rejects in `extract_quantized_matmul_dims`. `packed_in * 32
        // / bits` describes a 64-wide input here while 3 groups at group_size 64
        // describe 192, so the checkpoint must fail at load rather than abort at
        // the first routed forward pass.
        let prefix = "model.layers.0.mlp.switch_mlp.gate_proj";
        let weights = stacked_quantized_experts(prefix, 3, 4, 8, 3);
        let err = SwitchLinear::from_weights(&weights, prefix, 64, 4)
            .err()
            .expect("an expert plane MLX would reject must fail at load");
        assert!(err.contains("input width"), "unhelpful error: {err}");

        // The mixed-precision inference the fallback exists for is untouched: a
        // genuinely 8-bit plane under a 4-bit config default still reconciles.
        let mixed = stacked_quantized_experts(prefix, 3, 4, 16, 1);
        let sl = SwitchLinear::from_weights(&mixed, prefix, 64, 4)
            .expect("a per-tensor bit override must still load");
        let parts = sl.quantized_parts().expect("quantized");
        assert_eq!(parts.bits, 8);
        assert_eq!(parts.group_size, 64);

        // A zero-length packed axis describes no input width. It used to satisfy
        // every arithmetic check here (0 == 0) and then abort inside
        // `extract_quantized_matmul_dims` on the inner-dimension comparison.
        let empty_axis = stacked_quantized_experts(prefix, 3, 4, 0, 0);
        let err = SwitchLinear::from_weights(&empty_axis, prefix, 64, 4)
            .err()
            .expect("a zero-length packed axis must fail at load");
        assert!(err.contains("positive last axis"), "unhelpful error: {err}");

        // MLX also throws when the zero points disagree in shape with the scales,
        // on the same infallible path.
        let mut bad_biases = stacked_quantized_experts(prefix, 3, 4, 8, 1);
        bad_biases.insert(
            format!("{prefix}.biases"),
            mlxcel_core::from_slice_f32(&[0.0; 3 * 4 * 2], &[3, 4, 2]),
        );
        let err = SwitchLinear::from_weights(&bad_biases, prefix, 64, 4)
            .err()
            .expect("mis-shaped expert zero points must fail at load");
        assert!(err.contains("same shape"), "unhelpful error: {err}");
    }

    #[test]
    fn switch_glu_loads_overridden_proj_leaf_names() {
        // Mixtral stores experts under the w1/w2/w3 convention at
        // `{root}.experts.{idx}.{w1,w2,w3}.{weight,scales,biases}`, with
        // gate=w1, up=w3, down=w2. The shared loader must find them when the
        // leaf names are overridden (the `.switch_mlp` virtual prefix keys the
        // per-expert stacker to the `{root}.experts.{idx}` layout, identical to
        // the Qwen2-MoE path).
        let out = 4i32;
        let group = 64i32;
        let in_dim = 64i32; // a single quantization group
        let packed_in = in_dim / 8; // 4-bit packs 8 weights per uint32 column
        let num_groups = in_dim / group;
        let root = "model.layers.0.block_sparse_moe";

        let mut weights = WeightMap::new();
        for e in 0..3 {
            for leaf in ["w1", "w2", "w3"] {
                // Packed codes are uint32, as MLX packs them (issue #4119).
                weights.insert(
                    format!("{root}.experts.{e}.{leaf}.weight"),
                    mlxcel_core::zeros(&[out, packed_in], dtype::UINT32),
                );
                weights.insert(
                    format!("{root}.experts.{e}.{leaf}.scales"),
                    mlxcel_core::from_slice_f32(
                        &vec![1.0; (out * num_groups) as usize],
                        &[out, num_groups],
                    ),
                );
                weights.insert(
                    format!("{root}.experts.{e}.{leaf}.biases"),
                    mlxcel_core::from_slice_f32(
                        &vec![0.0; (out * num_groups) as usize],
                        &[out, num_groups],
                    ),
                );
            }
        }

        let glu = SwitchGLU::from_weights_with_proj_names(
            &weights,
            &format!("{root}.switch_mlp"),
            group,
            4,
            ["w1", "w3", "w2"], // gate=w1, up=w3, down=w2
        )
        .expect("overridden leaf names should load the per-expert experts");

        for proj in [&glu.gate_proj, &glu.up_proj, &glu.down_proj] {
            let parts = proj
                .quantized_parts()
                .expect("stacked per-expert weights should yield a quantized SwitchLinear");
            assert_eq!(
                mlxcel_core::array_shape(parts.weight),
                vec![3, out, packed_in]
            );
            assert_eq!(
                parts.bits, 4,
                "bits inferred from packed weight/scales shapes"
            );
            assert_eq!(parts.group_size, group);
            assert_eq!(parts.mode, "affine");
        }
    }

    #[test]
    fn switch_linear_missing_weight_errors_without_stacked_or_individual() {
        // Neither a stacked `switch_mlp` tensor nor `experts.{idx}` tensors exist.
        // (`SwitchLinear` holds non-Debug MlxArray handles, so match on the Result
        // rather than using `expect_err`.)
        let weights = WeightMap::new();
        let err = match SwitchLinear::from_weights(
            &weights,
            "model.layers.0.mlp.switch_mlp.gate_proj",
            64,
            4,
        ) {
            Ok(_) => panic!("absent experts must not load"),
            Err(e) => e,
        };
        assert!(err.contains("Missing weight"), "unexpected error: {err}");
    }

    // Grouped-expert routing bounds.
    //
    // `group_mask_scores` reads `n_group` and `topk_group` from `config.json` on
    // seven of its eight call sites. Every out-of-range value below used to
    // reach MLX: the small ones through `slice_axis`, whose Python slice
    // semantics turn a negative extent into a *different* selection rather than
    // an error, and the large ones through `argpartition`, which throws across a
    // non-`Result` bridge and aborts the process at the first forward pass.

    /// 16 expert scores in 4 groups of 4. The hand-computed sum of each group's
    /// top two experts is 10, 9, 20, 6, so keeping 2 groups keeps {2, 0} and
    /// keeping 3 keeps {2, 0, 1}. Shared by the in-range pins and by every
    /// out-of-range case, which must return this row unchanged.
    #[rustfmt::skip]
    const GROUPED_SCORES_16: [f32; 16] = [
        5.0, 5.0, 0.0, 0.0,
        9.0, 0.0, 0.0, 0.0,
        20.0, 0.0, 0.0, 0.0,
        3.0, 3.0, 3.0, 3.0,
    ];

    fn grouped_scores_16() -> UniquePtr<MlxArray> {
        mlxcel_core::from_slice_f32(&GROUPED_SCORES_16, &[1, 16])
    }

    /// Every element of a single-row rank-2 array, in order.
    fn row_f32(x: &MlxArray) -> Vec<f32> {
        let shape = mlxcel_core::array_shape(x);
        assert_eq!(shape.len(), 2, "expected a rank-2 array, got {shape:?}");
        assert_eq!(shape[0], 1, "expected a single row, got {shape:?}");
        (0..shape[1])
            .map(|i| mlxcel_core::item_f32(&mlxcel_core::slice(x, &[0, i], &[1, i + 1])))
            .collect()
    }

    /// The masked row for an in-range `(n_group, topk_group)`. Pinned here as
    /// well as in `bailing_moe_tests.rs` because the guard must not perturb the
    /// path it wraps.
    #[test]
    fn group_mask_scores_zeroes_only_the_weakest_groups_in_range() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let scores = grouped_scores_16();

        #[rustfmt::skip]
        let keep_two = vec![
            5.0, 5.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            20.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ];
        assert_eq!(row_f32(&group_mask_scores(&scores, 4, 2)), keep_two);

        #[rustfmt::skip]
        let keep_three = vec![
            5.0, 5.0, 0.0, 0.0,
            9.0, 0.0, 0.0, 0.0,
            20.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ];
        assert_eq!(row_f32(&group_mask_scores(&scores, 4, 3)), keep_three);

        // The narrowest in-range case: 2 groups of 8, keep 1. Group 0 scores
        // 5 + 9 = 14 and group 1 scores 20 + 3 = 23, so the second half wins.
        #[rustfmt::skip]
        let keep_second_half = vec![
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            20.0, 0.0, 0.0, 0.0,
            3.0, 3.0, 3.0, 3.0,
        ];
        assert_eq!(row_f32(&group_mask_scores(&scores, 2, 1)), keep_second_half);
    }

    /// The bounds check itself, exhaustively, without touching MLX.
    #[test]
    fn group_mask_plan_classifies_every_out_of_range_triple() {
        let row = [1, 16];

        // In range: the mask is applied and the group width comes back.
        assert_eq!(group_mask_plan(&row, 4, 2), Ok(4));
        assert_eq!(group_mask_plan(&row, 4, 3), Ok(4));
        assert_eq!(group_mask_plan(&row, 2, 1), Ok(8));
        assert_eq!(group_mask_plan(&row, 8, 4), Ok(2));

        assert_eq!(group_mask_plan(&row, 16, 8), Ok(1));

        // Masks nothing, and says nothing: both are ordinary configurations.
        assert_eq!(group_mask_plan(&row, 1, 1), Err(GroupMaskSkip::NotGrouped));
        assert_eq!(
            group_mask_plan(&row, 4, 4),
            Err(GroupMaskSkip::KeepsEveryGroup)
        );

        // Out of range.
        for n_group in [0, -1, i32::MIN] {
            assert_eq!(
                group_mask_plan(&row, n_group, 1),
                Err(GroupMaskSkip::InvalidGroupCount),
                "n_group = {n_group}"
            );
        }
        for topk_group in [0, 5, 6, 8, -1, i32::MIN, i32::MAX] {
            assert_eq!(
                group_mask_plan(&row, 4, topk_group),
                Err(GroupMaskSkip::TopkGroupOutOfRange),
                "topk_group = {topk_group}"
            );
        }
        assert_eq!(
            group_mask_plan(&row, 3, 2),
            Err(GroupMaskSkip::UnevenGroups)
        );
        assert_eq!(
            group_mask_plan(&[1, 0], 4, 2),
            Err(GroupMaskSkip::EmptyGroup),
            "an empty score row passes divisibility, so only the group width catches it"
        );
        assert_eq!(
            group_mask_plan(&[16], 4, 2),
            Err(GroupMaskSkip::BadScoreShape)
        );
        assert_eq!(
            group_mask_plan(&[1, 4, 4], 4, 2),
            Err(GroupMaskSkip::BadScoreShape)
        );

        // Only the two ordinary reasons stay quiet.
        assert!(!GroupMaskSkip::NotGrouped.is_config_error());
        assert!(!GroupMaskSkip::KeepsEveryGroup.is_config_error());
        for skip in [
            GroupMaskSkip::InvalidGroupCount,
            GroupMaskSkip::TopkGroupOutOfRange,
            GroupMaskSkip::UnevenGroups,
            GroupMaskSkip::EmptyGroup,
            GroupMaskSkip::BadScoreShape,
        ] {
            assert!(skip.is_config_error(), "{skip:?} must be reported");
        }
    }

    /// `topk_group == n_group + 1` gives `k == -1`, and `slice_axis` reads that
    /// as "to the end of the axis", so the bottom-k slice became the *whole*
    /// group axis and every group was zeroed. Nothing threw: the callers gather
    /// their combine weights from an untouched copy of the scores, so an
    /// all-equal selection row silently hands routing to `argpartition`'s
    /// tie-break order while the weights stay plausible.
    #[test]
    fn group_mask_scores_leaves_scores_untouched_when_topk_group_exceeds_n_group() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let scores = grouped_scores_16();
        assert_eq!(
            row_f32(&group_mask_scores(&scores, 4, 5)),
            GROUPED_SCORES_16.to_vec()
        );
    }

    /// `n_group + 2 <= topk_group <= 2 * n_group - 1` resolves `end` to
    /// `n_group + k`, zeroing the wrong *number* of groups. Also silent.
    #[test]
    fn group_mask_scores_leaves_scores_untouched_when_topk_group_is_well_past_n_group() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let scores = grouped_scores_16();
        assert_eq!(
            row_f32(&group_mask_scores(&scores, 4, 6)),
            GROUPED_SCORES_16.to_vec()
        );
    }

    /// `topk_group >= 2 * n_group` drives `argpartition`'s normalized `kth`
    /// below zero. `fn argpartition` is declared non-`Result` in the bridge, so
    /// the MLX throw was an uncatchable abort rather than an error. Reaching the
    /// assertion at all is the point of this test.
    #[test]
    fn group_mask_scores_returns_instead_of_aborting_when_topk_group_is_far_out_of_range() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let scores = grouped_scores_16();
        assert_eq!(
            row_f32(&group_mask_scores(&scores, 4, 8)),
            GROUPED_SCORES_16.to_vec()
        );
    }

    /// `topk_group == 0` gives `k == n_group`, which zeroed every group. Same
    /// silent shape as `n_group + 1`.
    #[test]
    fn group_mask_scores_leaves_scores_untouched_when_topk_group_is_zero() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let scores = grouped_scores_16();
        assert_eq!(
            row_f32(&group_mask_scores(&scores, 4, 0)),
            GROUPED_SCORES_16.to_vec()
        );
    }

    /// Several callers reach the function through `args.topk_group as i32` from
    /// a `usize` config field, so a `usize` above `i32::MAX` arrives already
    /// negative. That made `k > n_group` and put `argpartition` in the abort
    /// regime from the other direction.
    #[test]
    fn group_mask_scores_returns_instead_of_aborting_when_topk_group_is_negative() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let scores = grouped_scores_16();
        assert_eq!(
            row_f32(&group_mask_scores(&scores, 4, -1)),
            GROUPED_SCORES_16.to_vec()
        );
        assert_eq!(
            row_f32(&group_mask_scores(&scores, 4, i32::MIN)),
            GROUPED_SCORES_16.to_vec()
        );
    }

    /// `topk_group == n_group` keeps every group, which is what upstream mlx-lm
    /// means by it and what `k == 0` already produced through an empty slice.
    /// It stays the identity and is not reported as a bad config.
    #[test]
    fn group_mask_scores_is_the_identity_when_topk_group_equals_n_group() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let scores = grouped_scores_16();
        assert_eq!(
            row_f32(&group_mask_scores(&scores, 4, 4)),
            GROUPED_SCORES_16.to_vec()
        );
    }

    /// `n_experts % n_group != 0` truncates `experts_per_group` and the reshape
    /// threw one step before the `topk_group` arithmetic was ever reached.
    #[test]
    fn group_mask_scores_returns_instead_of_aborting_when_experts_do_not_divide_evenly() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let scores = grouped_scores_16();
        assert_eq!(
            row_f32(&group_mask_scores(&scores, 3, 2)),
            GROUPED_SCORES_16.to_vec()
        );
    }

    #[test]
    fn group_mask_scores_drops_two_singleton_groups() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let scores = mlxcel_core::from_slice_f32(&[-3.0, -1.0, -4.0, -2.0], &[1, 4]);
        let masked = group_mask_scores_with_fill(&scores, 4, 2, GroupMaskFill::NegInf);
        assert_eq!(
            row_f32(&masked),
            vec![f32::NEG_INFINITY, -1.0, f32::NEG_INFINITY, -2.0]
        );
    }

    /// All eight call sites gate the call on `self.n_group > 1`, so this regime
    /// is covered by convention rather than by the function. `n_group == 0`
    /// additionally divided by zero in `experts_per_group`.
    #[test]
    fn group_mask_scores_leaves_scores_untouched_when_grouping_is_disabled() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let scores = grouped_scores_16();
        for n_group in [1, 0, -1] {
            assert_eq!(
                row_f32(&group_mask_scores(&scores, n_group, 1)),
                GROUPED_SCORES_16.to_vec(),
                "n_group = {n_group} must mask nothing"
            );
        }
    }
}

// Test the unquantized fallback with a dtype that gather_mm supports.
// Keep exercising bf16 on GPUs; CPU gather_mm only accepts float32.
#[cfg(test)]
pub(crate) fn test_expert_plane_dtype() -> i32 {
    if mlxcel_core::default_device_is_gpu() {
        mlxcel_core::dtype::BFLOAT16
    } else {
        mlxcel_core::dtype::FLOAT32
    }
}

#[cfg(test)]
mod cpu_half_expert_plane_tests {
    use super::cpu_half_expert_plane_refusal;
    use mlxcel_core::dtype::{BFLOAT16, FLOAT16, FLOAT32};

    /// A CPU process refuses both half dtypes by name; f32 and any GPU
    /// process load.
    #[test]
    fn only_half_planes_on_the_cpu_are_refused() {
        for dtype in [FLOAT16, BFLOAT16] {
            let message =
                cpu_half_expert_plane_refusal("m.layers.0.mlp.experts.gate_proj", dtype, false)
                    .expect("a half plane on the CPU is refused");
            assert!(
                message.contains("m.layers.0.mlp.experts.gate_proj")
                    && message.contains("gather_mm")
                    && message.contains("Cast the expert stack to f32"),
                "{message}"
            );
            assert_eq!(cpu_half_expert_plane_refusal("p", dtype, true), None);
        }
        assert_eq!(cpu_half_expert_plane_refusal("p", FLOAT32, false), None);
    }
}
