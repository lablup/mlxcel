// Copyright 2026 Lablup Inc.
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

//! FP4 kernel capabilities and exact CUDA dispatch (issue #4537).
//!
//! A generic CUDA architecture list answers whether a binary can run at all;
//! it does not prove that an architecture-specific FP4 MMA image exists. This
//! module joins three independent facts: the exact FP4 images compiled into
//! the binary, linked optional entry points, and the live device capability.
//! Unknown targets decline until they are explicitly registered.

use std::fmt;
use std::sync::OnceLock;

pub use crate::fp4_policy::{Fp4ActivationScheme, Fp4Format, Fp4Operation};
use crate::hardware::{GpuBackendKind, gpu_backend_kind};

// Shared ABI with fp4_capability.h. Keep each bit tied to one exact image.
pub const NV_DENSE_SM100A: u64 = 1 << 0;
pub const NV_DENSE_SM100F: u64 = 1 << 1;
pub const NV_GATED_SM100A: u64 = 1 << 2;
pub const NV_GATED_SM100F: u64 = 1 << 3;
pub const NV_GROUPED_SM120: u64 = 1 << 4;
pub const NV_GROUPED_SM121: u64 = 1 << 5;
pub const NV_DENSE_SM103A: u64 = 1 << 6;
pub const NV_GATED_SM103A: u64 = 1 << 7;
pub const NV_DENSE_SM110_CUBLAS: u64 = 1 << 8;
pub const NV_GATED_SM110_CUBLAS: u64 = 1 << 9;
pub const NV_DENSE_SM120_CUBLAS: u64 = 1 << 10;
pub const NV_GATED_SM120_CUBLAS: u64 = 1 << 11;
pub const NV_DENSE_SM121_CUBLAS: u64 = 1 << 12;
pub const NV_GATED_SM121_CUBLAS: u64 = 1 << 13;
pub const MX_DENSE_SM100: u64 = 1 << 14;
pub const MX_DENSE_SM103: u64 = 1 << 15;
pub const MX_DENSE_SM110: u64 = 1 << 16;
pub const MX_DENSE_SM120: u64 = 1 << 17;
pub const MX_DENSE_SM121: u64 = 1 << 18;
pub const NV_GROUPED_SM100A: u64 = 1 << 19;
pub const NV_GROUPED_SM103A: u64 = 1 << 20;
pub const NV_GROUPED_SM110A: u64 = 1 << 21;

pub const NV_DENSE_SYMBOL: u64 = 1 << 0;
pub const NV_GATED_SYMBOL: u64 = 1 << 1;
pub const NV_GROUPED_SYMBOL: u64 = 1 << 2;
pub const MX_DENSE_SYMBOL: u64 = 1 << 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Fp4DType {
    Float16,
    Bfloat16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Fp4Layout {
    RowMajorTransposedWeight,
    StackedGateUp,
    ExpertMajor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Fp4Workspace {
    DeviceTemporary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Fp4KernelVariant {
    NvDenseSm100Cutlass,
    NvDenseBlackwellCublasLt,
    NvGatedMlpSm100Cutlass,
    NvGroupedMoeBlackwell,
    MxDenseBlackwellCutlass,
    MxGroupedMoeBlackwellCutlass,
}

impl fmt::Display for Fp4KernelVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NvDenseSm100Cutlass => f.write_str("nvfp4-dense-sm100-cutlass"),
            Self::NvDenseBlackwellCublasLt => f.write_str("nvfp4-dense-blackwell-cublaslt"),
            Self::NvGatedMlpSm100Cutlass => f.write_str("nvfp4-gated-mlp-sm100-cutlass"),
            Self::NvGroupedMoeBlackwell => f.write_str("nvfp4-grouped-moe-blackwell"),
            Self::MxDenseBlackwellCutlass => f.write_str("mxfp4-dense-blackwell-cutlass"),
            Self::MxGroupedMoeBlackwellCutlass => {
                f.write_str("mxfp4-grouped-moe-blackwell-cutlass")
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp4Alignment {
    pub rows: u32,
    pub output_features: u32,
    pub reduction_features: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp4KernelCapability {
    pub variant: Fp4KernelVariant,
    pub format: Fp4Format,
    pub activation: Fp4ActivationScheme,
    pub operation: Fp4Operation,
    pub dtype: Fp4DType,
    pub layout: Fp4Layout,
    pub alignment: Fp4Alignment,
    pub workspace: Fp4Workspace,
    pub capture_supported: bool,
}

impl Fp4KernelCapability {
    /// Policy capability corresponding to this validated device kernel.
    ///
    /// Callers pass this to [`crate::fp4_policy::resolve_fp4_plan`]; device,
    /// layout and shape checks remain represented by this richer descriptor.
    #[must_use]
    pub const fn policy_capability(self) -> crate::fp4_policy::Fp4KernelCapability {
        let (activation_format, activation_kind) = match self.activation {
            Fp4ActivationScheme::Static(format) => {
                (format, crate::fp4_policy::Fp4ActivationKind::Static)
            }
            Fp4ActivationScheme::Dynamic(format) => {
                (format, crate::fp4_policy::Fp4ActivationKind::Dynamic)
            }
            Fp4ActivationScheme::WeightOnly => {
                (self.format, crate::fp4_policy::Fp4ActivationKind::Dynamic)
            }
        };
        crate::fp4_policy::Fp4KernelCapability {
            weight_format: self.format,
            activation_format,
            activation_kind,
            operation: self.operation,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp4DispatchRequest {
    pub format: Fp4Format,
    pub activation: Fp4ActivationScheme,
    pub operation: Fp4Operation,
    pub dtype: Fp4DType,
    pub layout: Fp4Layout,
    pub rows: u32,
    pub output_features: u32,
    pub reduction_features: u32,
    pub workspace_available: bool,
    pub capture_required: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp4BuildCapabilities {
    pub compiled_targets: u64,
    pub kernel_symbols: u64,
}

impl Fp4BuildCapabilities {
    #[must_use]
    pub fn current() -> Self {
        static BUILD: OnceLock<Fp4BuildCapabilities> = OnceLock::new();
        *BUILD.get_or_init(|| Self {
            compiled_targets: crate::ffi::fp4_compiled_target_mask(),
            kernel_symbols: crate::ffi::fp4_kernel_symbol_mask(),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp4DeviceCapabilities {
    pub index: i32,
    pub compute_capability: (u32, u32),
}

/// Capabilities of every visible CUDA device, probed once per process.
///
/// Used by: FP4 projection and expert dispatch, capability diagnostics.
#[must_use]
pub fn cuda_devices() -> &'static [Fp4DeviceCapabilities] {
    static DEVICES: OnceLock<Vec<Fp4DeviceCapabilities>> = OnceLock::new();
    DEVICES.get_or_init(|| {
        if gpu_backend_kind() != GpuBackendKind::Cuda {
            return Vec::new();
        }
        (0..crate::ffi::gpu_device_count())
            .filter_map(|index| {
                let packed = crate::ffi::gpu_compute_capability(index);
                (packed >= 0).then_some(Fp4DeviceCapabilities {
                    index,
                    compute_capability: (packed as u32 / 1000, packed as u32 % 1000),
                })
            })
            .collect()
    })
}

/// Capability snapshot for the current thread's default CUDA device.
///
/// The device index is read per call because a thread may move between GPUs;
/// CUDA attributes come from [`cuda_devices`]' process-wide cache.
#[must_use]
pub fn current_cuda_device() -> Option<Fp4DeviceCapabilities> {
    let index = crate::ffi::default_gpu_device_index();
    cuda_devices().iter().copied().find(|d| d.index == index)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Fp4UnavailableReason {
    NonCuda,
    UnsupportedFormat,
    UnsupportedActivation,
    UnsupportedOperation,
    UnsupportedDType,
    UnsupportedLayout,
    UnsupportedDevice,
    KernelNotCompiled,
    MissingSymbol,
    Misaligned,
    WorkspaceRequired,
    CaptureUnsupported,
}

impl fmt::Display for Fp4UnavailableReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let reason = match self {
            Self::NonCuda => "not a CUDA device",
            Self::UnsupportedFormat => "format has no registered kernel",
            Self::UnsupportedActivation => "activation scheme has no registered kernel",
            Self::UnsupportedOperation => "operation has no registered kernel",
            Self::UnsupportedDType => "dtype is unsupported",
            Self::UnsupportedLayout => "layout is unsupported",
            Self::UnsupportedDevice => "device target is not registered",
            Self::KernelNotCompiled => "compatible target image was not compiled",
            Self::MissingSymbol => "optional kernel entry point is missing",
            Self::Misaligned => "shape does not meet kernel alignment",
            Self::WorkspaceRequired => "device workspace is unavailable",
            Self::CaptureUnsupported => "kernel does not support capture",
        };
        f.write_str(reason)
    }
}

const fn registered_variant(
    format: Fp4Format,
    operation: Fp4Operation,
) -> Option<Fp4KernelVariant> {
    match (format, operation) {
        (Fp4Format::NvFp4, Fp4Operation::Dense) => Some(Fp4KernelVariant::NvDenseSm100Cutlass),
        (Fp4Format::NvFp4, Fp4Operation::GatedMlp) => {
            Some(Fp4KernelVariant::NvGatedMlpSm100Cutlass)
        }
        (Fp4Format::NvFp4, Fp4Operation::RoutedMoe) => {
            Some(Fp4KernelVariant::NvGroupedMoeBlackwell)
        }
        (Fp4Format::MxFp4, Fp4Operation::Dense) => Some(Fp4KernelVariant::MxDenseBlackwellCutlass),
        (Fp4Format::MxFp4, Fp4Operation::RoutedMoe) => {
            Some(Fp4KernelVariant::MxGroupedMoeBlackwellCutlass)
        }
        (Fp4Format::MxFp4, _) => None,
    }
}

const fn device_variant(
    variant: Fp4KernelVariant,
    compute_capability: (u32, u32),
) -> Fp4KernelVariant {
    match (variant, compute_capability) {
        (Fp4KernelVariant::NvDenseSm100Cutlass, (11 | 12, _)) => {
            Fp4KernelVariant::NvDenseBlackwellCublasLt
        }
        _ => variant,
    }
}

const fn compatible_target_mask(variant: Fp4KernelVariant, cc: (u32, u32)) -> Option<u64> {
    match (variant, cc) {
        (Fp4KernelVariant::NvDenseSm100Cutlass, (10, 0)) => Some(NV_DENSE_SM100A | NV_DENSE_SM100F),
        (Fp4KernelVariant::NvDenseSm100Cutlass, (10, 3)) => Some(NV_DENSE_SM100F | NV_DENSE_SM103A),
        (Fp4KernelVariant::NvDenseSm100Cutlass, (10, _)) => Some(NV_DENSE_SM100F),
        (Fp4KernelVariant::NvDenseBlackwellCublasLt, (11, 0)) => Some(NV_DENSE_SM110_CUBLAS),
        (Fp4KernelVariant::NvDenseBlackwellCublasLt, (12, 0)) => Some(NV_DENSE_SM120_CUBLAS),
        (Fp4KernelVariant::NvDenseBlackwellCublasLt, (12, 1)) => Some(NV_DENSE_SM121_CUBLAS),
        (Fp4KernelVariant::NvGatedMlpSm100Cutlass, (10, 0)) => {
            Some(NV_GATED_SM100A | NV_GATED_SM100F)
        }
        (Fp4KernelVariant::NvGatedMlpSm100Cutlass, (10, 3)) => {
            Some(NV_GATED_SM100F | NV_GATED_SM103A)
        }
        (Fp4KernelVariant::NvGatedMlpSm100Cutlass, (10, _)) => Some(NV_GATED_SM100F),
        (Fp4KernelVariant::NvGroupedMoeBlackwell, (10, 0)) => Some(NV_GROUPED_SM100A),
        (Fp4KernelVariant::NvGroupedMoeBlackwell, (10, 3)) => Some(NV_GROUPED_SM103A),
        (Fp4KernelVariant::NvGroupedMoeBlackwell, (11, 0)) => Some(NV_GROUPED_SM110A),
        (Fp4KernelVariant::NvGroupedMoeBlackwell, (12, 0)) => Some(NV_GROUPED_SM120),
        (Fp4KernelVariant::NvGroupedMoeBlackwell, (12, 1)) => Some(NV_GROUPED_SM121),
        (
            Fp4KernelVariant::MxDenseBlackwellCutlass
            | Fp4KernelVariant::MxGroupedMoeBlackwellCutlass,
            (10, 0),
        ) => Some(MX_DENSE_SM100),
        (
            Fp4KernelVariant::MxDenseBlackwellCutlass
            | Fp4KernelVariant::MxGroupedMoeBlackwellCutlass,
            (10, 3),
        ) => Some(MX_DENSE_SM103),
        (
            Fp4KernelVariant::MxDenseBlackwellCutlass
            | Fp4KernelVariant::MxGroupedMoeBlackwellCutlass,
            (11, 0),
        ) => Some(MX_DENSE_SM110),
        (
            Fp4KernelVariant::MxDenseBlackwellCutlass
            | Fp4KernelVariant::MxGroupedMoeBlackwellCutlass,
            (12, 0),
        ) => Some(MX_DENSE_SM120),
        (
            Fp4KernelVariant::MxDenseBlackwellCutlass
            | Fp4KernelVariant::MxGroupedMoeBlackwellCutlass,
            (12, 1),
        ) => Some(MX_DENSE_SM121),
        _ => None,
    }
}

const fn symbol_bit(variant: Fp4KernelVariant) -> u64 {
    match variant {
        Fp4KernelVariant::NvDenseSm100Cutlass => NV_DENSE_SYMBOL,
        Fp4KernelVariant::NvDenseBlackwellCublasLt => NV_DENSE_SYMBOL,
        Fp4KernelVariant::NvGatedMlpSm100Cutlass => NV_GATED_SYMBOL,
        Fp4KernelVariant::NvGroupedMoeBlackwell => NV_GROUPED_SYMBOL,
        Fp4KernelVariant::MxDenseBlackwellCutlass
        | Fp4KernelVariant::MxGroupedMoeBlackwellCutlass => MX_DENSE_SYMBOL,
    }
}

const fn alignment(variant: Fp4KernelVariant) -> Fp4Alignment {
    match variant {
        Fp4KernelVariant::NvDenseSm100Cutlass | Fp4KernelVariant::NvDenseBlackwellCublasLt => {
            Fp4Alignment {
                rows: 1,
                output_features: 1,
                reduction_features: 64,
            }
        }
        Fp4KernelVariant::NvGatedMlpSm100Cutlass => Fp4Alignment {
            rows: 1,
            output_features: 128,
            reduction_features: 256,
        },
        Fp4KernelVariant::NvGroupedMoeBlackwell => Fp4Alignment {
            rows: 1,
            output_features: 64,
            reduction_features: 64,
        },
        Fp4KernelVariant::MxDenseBlackwellCutlass => Fp4Alignment {
            rows: 1,
            output_features: 128,
            reduction_features: 128,
        },
        Fp4KernelVariant::MxGroupedMoeBlackwellCutlass => Fp4Alignment {
            rows: 1,
            output_features: 8,
            reduction_features: 32,
        },
    }
}

const fn layout(variant: Fp4KernelVariant) -> Fp4Layout {
    match variant {
        Fp4KernelVariant::NvDenseSm100Cutlass | Fp4KernelVariant::NvDenseBlackwellCublasLt => {
            Fp4Layout::RowMajorTransposedWeight
        }
        Fp4KernelVariant::NvGatedMlpSm100Cutlass => Fp4Layout::StackedGateUp,
        Fp4KernelVariant::NvGroupedMoeBlackwell => Fp4Layout::ExpertMajor,
        Fp4KernelVariant::MxDenseBlackwellCutlass => Fp4Layout::RowMajorTransposedWeight,
        Fp4KernelVariant::MxGroupedMoeBlackwellCutlass => Fp4Layout::ExpertMajor,
    }
}

const fn activation(variant: Fp4KernelVariant) -> Fp4ActivationScheme {
    match variant {
        Fp4KernelVariant::NvDenseSm100Cutlass | Fp4KernelVariant::NvDenseBlackwellCublasLt => {
            Fp4ActivationScheme::Dynamic(Fp4Format::NvFp4)
        }
        Fp4KernelVariant::NvGatedMlpSm100Cutlass | Fp4KernelVariant::NvGroupedMoeBlackwell => {
            Fp4ActivationScheme::Static(Fp4Format::NvFp4)
        }
        Fp4KernelVariant::MxDenseBlackwellCutlass
        | Fp4KernelVariant::MxGroupedMoeBlackwellCutlass => {
            Fp4ActivationScheme::Dynamic(Fp4Format::MxFp4)
        }
    }
}

/// Resolve an FP4 request without launching or allocating anything.
pub fn resolve(
    request: Fp4DispatchRequest,
    build: Fp4BuildCapabilities,
    device: Option<Fp4DeviceCapabilities>,
) -> Result<Fp4KernelCapability, Fp4UnavailableReason> {
    let Some(mut variant) = registered_variant(request.format, request.operation) else {
        return Err(Fp4UnavailableReason::UnsupportedOperation);
    };
    if request.activation != activation(variant) {
        return Err(Fp4UnavailableReason::UnsupportedActivation);
    }
    if request.layout != layout(variant) {
        return Err(Fp4UnavailableReason::UnsupportedLayout);
    }
    let Some(device) = device else {
        return Err(Fp4UnavailableReason::NonCuda);
    };
    variant = device_variant(variant, device.compute_capability);
    let Some(targets) = compatible_target_mask(variant, device.compute_capability) else {
        return Err(Fp4UnavailableReason::UnsupportedDevice);
    };
    if build.compiled_targets & targets == 0 {
        return Err(Fp4UnavailableReason::KernelNotCompiled);
    }
    if build.kernel_symbols & symbol_bit(variant) == 0 {
        return Err(Fp4UnavailableReason::MissingSymbol);
    }
    let alignment = alignment(variant);
    if request.rows == 0
        || !request.rows.is_multiple_of(alignment.rows)
        || !request
            .output_features
            .is_multiple_of(alignment.output_features)
        || !request
            .reduction_features
            .is_multiple_of(alignment.reduction_features)
    {
        return Err(Fp4UnavailableReason::Misaligned);
    }
    if !request.workspace_available {
        return Err(Fp4UnavailableReason::WorkspaceRequired);
    }
    let capability = Fp4KernelCapability {
        variant,
        format: request.format,
        activation: request.activation,
        operation: request.operation,
        dtype: request.dtype,
        layout: request.layout,
        alignment,
        workspace: Fp4Workspace::DeviceTemporary,
        capture_supported: true,
    };
    if request.capture_required && !capability.capture_supported {
        return Err(Fp4UnavailableReason::CaptureUnsupported);
    }
    Ok(capability)
}

/// Whether the current device has the exact target image and symbol for a
/// kernel variant. Shape validation remains at the operation entry point.
///
/// Used by: dense MXFP4 tests and Gemma 4 dense/routed NVFP4 selection.
#[must_use]
pub fn current_variant_available(variant: Fp4KernelVariant) -> bool {
    let Some(device) = current_cuda_device() else {
        return false;
    };
    let Some(targets) = compatible_target_mask(variant, device.compute_capability) else {
        return false;
    };
    let build = Fp4BuildCapabilities::current();
    build.compiled_targets & targets != 0 && build.kernel_symbols & symbol_bit(variant) != 0
}

const ALL_VARIANTS: [Fp4KernelVariant; 6] = [
    Fp4KernelVariant::NvDenseSm100Cutlass,
    Fp4KernelVariant::NvDenseBlackwellCublasLt,
    Fp4KernelVariant::NvGatedMlpSm100Cutlass,
    Fp4KernelVariant::NvGroupedMoeBlackwell,
    Fp4KernelVariant::MxDenseBlackwellCutlass,
    Fp4KernelVariant::MxGroupedMoeBlackwellCutlass,
];

/// The variants [`current_variant_available`] accepts, in a fixed order.
///
/// Used by: the identity of a precision profile entry.
#[must_use]
pub fn current_available_variants() -> Vec<Fp4KernelVariant> {
    ALL_VARIANTS
        .into_iter()
        .filter(|&variant| current_variant_available(variant))
        .collect()
}

/// One-line build and live-device report for test evidence and diagnostics.
#[must_use]
pub fn current_summary() -> String {
    let build = Fp4BuildCapabilities::current();
    let device = current_cuda_device();
    let device = device.map_or_else(
        || "none".to_string(),
        |d| {
            format!(
                "{}:{}.{}",
                d.index, d.compute_capability.0, d.compute_capability.1
            )
        },
    );
    let available = ALL_VARIANTS
        .map(|variant| format!("{variant}={}", current_variant_available(variant)))
        .join(",");
    format!(
        "device={device} compiled=0x{:x} symbols=0x{:x} {available}",
        build.compiled_targets, build.kernel_symbols
    )
}
