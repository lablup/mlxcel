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

use std::cell::Cell;

use super::fp4_capability::{
    Fp4ActivationScheme, Fp4BuildCapabilities, Fp4DType, Fp4DeviceCapabilities, Fp4DispatchRequest,
    Fp4Format, Fp4KernelVariant, Fp4Layout, Fp4Operation, Fp4UnavailableReason, MX_DENSE_SM100,
    MX_DENSE_SM103, MX_DENSE_SM110, MX_DENSE_SM120, MX_DENSE_SM121, MX_DENSE_SYMBOL,
    NV_DENSE_SM100A, NV_DENSE_SM100F, NV_DENSE_SM103A, NV_DENSE_SM110_CUBLAS,
    NV_DENSE_SM120_CUBLAS, NV_DENSE_SM121_CUBLAS, NV_DENSE_SYMBOL, NV_GATED_SM100A,
    NV_GATED_SM100F, NV_GATED_SM103A, NV_GATED_SM110_CUBLAS, NV_GATED_SM120_CUBLAS,
    NV_GATED_SM121_CUBLAS, NV_GATED_SYMBOL, NV_GROUPED_SM100A, NV_GROUPED_SM103A,
    NV_GROUPED_SM110A, NV_GROUPED_SM120, NV_GROUPED_SM121, NV_GROUPED_SYMBOL, current_summary,
    current_variant_available, resolve,
};

const ALL_TARGETS: u64 = NV_DENSE_SM100A
    | NV_DENSE_SM100F
    | NV_DENSE_SM103A
    | NV_DENSE_SM110_CUBLAS
    | NV_DENSE_SM120_CUBLAS
    | NV_DENSE_SM121_CUBLAS
    | NV_GATED_SM100A
    | NV_GATED_SM100F
    | NV_GATED_SM103A
    | NV_GATED_SM110_CUBLAS
    | NV_GATED_SM120_CUBLAS
    | NV_GATED_SM121_CUBLAS
    | NV_GROUPED_SM120
    | NV_GROUPED_SM121
    | NV_GROUPED_SM100A
    | NV_GROUPED_SM103A
    | NV_GROUPED_SM110A
    | MX_DENSE_SM100
    | MX_DENSE_SM103
    | MX_DENSE_SM110
    | MX_DENSE_SM120
    | MX_DENSE_SM121;
const ALL_SYMBOLS: u64 = NV_DENSE_SYMBOL | NV_GATED_SYMBOL | NV_GROUPED_SYMBOL | MX_DENSE_SYMBOL;

fn build() -> Fp4BuildCapabilities {
    Fp4BuildCapabilities {
        compiled_targets: ALL_TARGETS,
        kernel_symbols: ALL_SYMBOLS,
    }
}

fn device(index: i32, cc: (u32, u32)) -> Option<Fp4DeviceCapabilities> {
    Some(Fp4DeviceCapabilities {
        index,
        compute_capability: cc,
    })
}

fn dense() -> Fp4DispatchRequest {
    Fp4DispatchRequest {
        format: Fp4Format::NvFp4,
        activation: Fp4ActivationScheme::Dynamic(Fp4Format::NvFp4),
        operation: Fp4Operation::Dense,
        dtype: Fp4DType::Bfloat16,
        layout: Fp4Layout::RowMajorTransposedWeight,
        rows: 8,
        output_features: 5376,
        reduction_features: 21504,
        workspace_available: true,
        capture_required: true,
    }
}

fn gated() -> Fp4DispatchRequest {
    Fp4DispatchRequest {
        format: Fp4Format::NvFp4,
        activation: Fp4ActivationScheme::Static(Fp4Format::NvFp4),
        operation: Fp4Operation::GatedMlp,
        dtype: Fp4DType::Float16,
        layout: Fp4Layout::StackedGateUp,
        rows: 1,
        output_features: 5376,
        reduction_features: 21504,
        workspace_available: true,
        capture_required: true,
    }
}

fn grouped() -> Fp4DispatchRequest {
    Fp4DispatchRequest {
        format: Fp4Format::NvFp4,
        activation: Fp4ActivationScheme::Static(Fp4Format::NvFp4),
        operation: Fp4Operation::RoutedMoe,
        dtype: Fp4DType::Bfloat16,
        layout: Fp4Layout::ExpertMajor,
        rows: 17,
        output_features: 3584,
        reduction_features: 2048,
        workspace_available: true,
        capture_required: true,
    }
}

fn mx_dense() -> Fp4DispatchRequest {
    Fp4DispatchRequest {
        format: Fp4Format::MxFp4,
        activation: Fp4ActivationScheme::Dynamic(Fp4Format::MxFp4),
        operation: Fp4Operation::Dense,
        dtype: Fp4DType::Bfloat16,
        layout: Fp4Layout::RowMajorTransposedWeight,
        rows: 33,
        output_features: 512,
        reduction_features: 256,
        workspace_available: true,
        capture_required: true,
    }
}

fn mx_grouped() -> Fp4DispatchRequest {
    Fp4DispatchRequest {
        format: Fp4Format::MxFp4,
        activation: Fp4ActivationScheme::Dynamic(Fp4Format::MxFp4),
        operation: Fp4Operation::RoutedMoe,
        dtype: Fp4DType::Bfloat16,
        layout: Fp4Layout::ExpertMajor,
        rows: 33,
        output_features: 2880,
        reduction_features: 2880,
        workspace_available: true,
        capture_required: true,
    }
}

#[test]
fn exact_registered_targets_choose_only_their_kernel_family() {
    assert_eq!(
        resolve(dense(), build(), device(0, (10, 0)))
            .expect("dense Blackwell target")
            .variant,
        Fp4KernelVariant::NvDenseSm100Cutlass
    );
    assert_eq!(
        resolve(gated(), build(), device(0, (10, 0)))
            .expect("gated Blackwell target")
            .variant,
        Fp4KernelVariant::NvGatedMlpSm100Cutlass
    );
    for cc in [(10, 0), (10, 3), (11, 0)] {
        assert_eq!(
            resolve(grouped(), build(), device(0, cc))
                .expect("grouped Blackwell datacenter target")
                .variant,
            Fp4KernelVariant::NvGroupedMoeBlackwell
        );
    }
    for (cc, expected_dense) in [
        ((11, 0), Fp4KernelVariant::NvDenseBlackwellCublasLt),
        ((12, 0), Fp4KernelVariant::NvDenseBlackwellCublasLt),
        ((12, 1), Fp4KernelVariant::NvDenseBlackwellCublasLt),
    ] {
        assert_eq!(
            resolve(dense(), build(), device(0, cc))
                .expect("cuBLASLt dense Blackwell target")
                .variant,
            expected_dense
        );
        assert_eq!(
            resolve(gated(), build(), device(0, cc)),
            Err(Fp4UnavailableReason::UnsupportedDevice),
            "the experimental static cuBLASLt path is not production-registered"
        );
    }
    for cc in [(12, 0), (12, 1)] {
        assert_eq!(
            resolve(grouped(), build(), device(0, cc))
                .expect("grouped Blackwell target")
                .variant,
            Fp4KernelVariant::NvGroupedMoeBlackwell
        );
    }

    for cc in [(10, 3), (10, 7)] {
        assert_eq!(
            resolve(dense(), build(), device(0, cc))
                .expect("100f-family dense target")
                .variant,
            Fp4KernelVariant::NvDenseSm100Cutlass
        );
    }
}

#[test]
fn mxfp4_dense_resolves_only_exact_native_cutlass_images() {
    for cc in [(10, 0), (10, 3), (11, 0), (12, 0), (12, 1)] {
        let capability = resolve(mx_dense(), build(), device(0, cc)).expect("MXFP4 target");
        assert_eq!(
            capability.variant,
            Fp4KernelVariant::MxDenseBlackwellCutlass
        );
        assert_eq!(capability.format, Fp4Format::MxFp4);
        assert_eq!(
            capability.activation,
            Fp4ActivationScheme::Dynamic(Fp4Format::MxFp4)
        );
        assert_eq!(capability.alignment.output_features, 128);
        assert_eq!(capability.alignment.reduction_features, 128);
    }
    for cc in [(9, 0), (10, 1), (11, 1), (12, 2), (13, 0)] {
        assert_eq!(
            resolve(mx_dense(), build(), device(0, cc)),
            Err(Fp4UnavailableReason::UnsupportedDevice),
            "{cc:?}"
        );
    }
}

#[test]
fn mxfp4_dense_requires_group_compatible_shapes_and_its_own_symbol() {
    let exact = Fp4BuildCapabilities {
        compiled_targets: MX_DENSE_SM121,
        kernel_symbols: MX_DENSE_SYMBOL,
    };
    assert!(resolve(mx_dense(), exact, device(0, (12, 1))).is_ok());

    for reduction_features in [31, 32, 33, 63, 64, 65] {
        let mut partial = mx_dense();
        partial.reduction_features = reduction_features;
        assert_eq!(
            resolve(partial, exact, device(0, (12, 1))),
            Err(Fp4UnavailableReason::Misaligned),
            "K={reduction_features} must decline before launch"
        );
    }

    let mut bad_k = mx_dense();
    bad_k.reduction_features = 384 + 32;
    assert_eq!(
        resolve(bad_k, exact, device(0, (12, 1))),
        Err(Fp4UnavailableReason::Misaligned)
    );
    let mut bad_output = mx_dense();
    bad_output.output_features = 192;
    assert_eq!(
        resolve(bad_output, exact, device(0, (12, 1))),
        Err(Fp4UnavailableReason::Misaligned)
    );
    assert_eq!(
        resolve(
            mx_dense(),
            Fp4BuildCapabilities {
                compiled_targets: MX_DENSE_SM121,
                kernel_symbols: 0,
            },
            device(0, (12, 1)),
        ),
        Err(Fp4UnavailableReason::MissingSymbol)
    );
}

#[test]
fn mxfp4_grouped_uses_routed_alignment_on_exact_images() {
    for cc in [(10, 0), (10, 3), (11, 0), (12, 0), (12, 1)] {
        let capability =
            resolve(mx_grouped(), build(), device(0, cc)).expect("MXFP4 routed target");
        assert_eq!(
            capability.variant,
            Fp4KernelVariant::MxGroupedMoeBlackwellCutlass
        );
        assert_eq!(capability.layout, Fp4Layout::ExpertMajor);
        assert_eq!(capability.alignment.output_features, 8);
        assert_eq!(capability.alignment.reduction_features, 32);
    }
    let mut bad_output = mx_grouped();
    bad_output.output_features = 2879;
    assert_eq!(
        resolve(bad_output, build(), device(0, (12, 1))),
        Err(Fp4UnavailableReason::Misaligned)
    );
    let mut bad_reduction = mx_grouped();
    bad_reduction.reduction_features = 2879;
    assert_eq!(
        resolve(bad_reduction, build(), device(0, (12, 1))),
        Err(Fp4UnavailableReason::Misaligned)
    );
}

#[test]
fn sm90_unregistered_minors_and_unknown_future_targets_never_inherit_a_kernel() {
    for cc in [(9, 0), (11, 1), (12, 2), (13, 0), (99, 9)] {
        for request in [dense(), grouped()] {
            assert_eq!(
                resolve(request, build(), device(0, cc)),
                Err(Fp4UnavailableReason::UnsupportedDevice),
                "{cc:?}"
            );
        }
    }
}

#[test]
fn sm100a_is_exact_but_sm100f_and_sm103a_cover_b300() {
    let a_only = Fp4BuildCapabilities {
        compiled_targets: NV_DENSE_SM100A | NV_GATED_SM100A,
        kernel_symbols: ALL_SYMBOLS,
    };
    assert!(resolve(dense(), a_only, device(0, (10, 0))).is_ok());
    assert_eq!(
        resolve(dense(), a_only, device(0, (10, 3))),
        Err(Fp4UnavailableReason::KernelNotCompiled)
    );

    let f_only = Fp4BuildCapabilities {
        compiled_targets: NV_DENSE_SM100F | NV_GATED_SM100F,
        kernel_symbols: ALL_SYMBOLS,
    };
    for cc in [(10, 0), (10, 3), (10, 7)] {
        assert!(resolve(dense(), f_only, device(0, cc)).is_ok(), "{cc:?}");
    }

    let sm103a_only = Fp4BuildCapabilities {
        compiled_targets: NV_DENSE_SM103A | NV_GATED_SM103A,
        kernel_symbols: ALL_SYMBOLS,
    };
    assert!(resolve(dense(), sm103a_only, device(0, (10, 3))).is_ok());
    assert_eq!(
        resolve(dense(), sm103a_only, device(0, (10, 0))),
        Err(Fp4UnavailableReason::KernelNotCompiled)
    );
}

#[test]
fn grouped_sm100a_sm103a_and_sm110a_are_separate_exact_images() {
    let sm100a_only = Fp4BuildCapabilities {
        compiled_targets: NV_GROUPED_SM100A,
        kernel_symbols: NV_GROUPED_SYMBOL,
    };
    assert!(resolve(grouped(), sm100a_only, device(0, (10, 0))).is_ok());
    assert_eq!(
        resolve(grouped(), sm100a_only, device(0, (10, 3))),
        Err(Fp4UnavailableReason::KernelNotCompiled)
    );

    let sm103a_only = Fp4BuildCapabilities {
        compiled_targets: NV_GROUPED_SM103A,
        kernel_symbols: NV_GROUPED_SYMBOL,
    };
    assert!(resolve(grouped(), sm103a_only, device(0, (10, 3))).is_ok());
    assert_eq!(
        resolve(grouped(), sm103a_only, device(0, (10, 0))),
        Err(Fp4UnavailableReason::KernelNotCompiled)
    );

    let sm110a_only = Fp4BuildCapabilities {
        compiled_targets: NV_GROUPED_SM110A,
        kernel_symbols: NV_GROUPED_SYMBOL,
    };
    assert!(resolve(grouped(), sm110a_only, device(0, (11, 0))).is_ok());
    assert_eq!(
        resolve(grouped(), sm110a_only, device(0, (10, 3))),
        Err(Fp4UnavailableReason::KernelNotCompiled)
    );

    for cc in [(10, 1), (10, 2), (10, 4), (11, 1)] {
        assert_eq!(
            resolve(grouped(), build(), device(0, cc)),
            Err(Fp4UnavailableReason::UnsupportedDevice),
            "{cc:?} must not inherit an exact grouped image"
        );
    }
}

#[test]
fn non_cuda_missing_images_and_missing_symbols_have_distinct_reasons() {
    assert_eq!(
        resolve(dense(), build(), None),
        Err(Fp4UnavailableReason::NonCuda)
    );
    assert_eq!(
        resolve(
            dense(),
            Fp4BuildCapabilities {
                compiled_targets: 0,
                kernel_symbols: ALL_SYMBOLS,
            },
            device(0, (10, 0)),
        ),
        Err(Fp4UnavailableReason::KernelNotCompiled)
    );
    assert_eq!(
        resolve(
            dense(),
            Fp4BuildCapabilities {
                compiled_targets: NV_DENSE_SM100A,
                kernel_symbols: 0,
            },
            device(0, (10, 0)),
        ),
        Err(Fp4UnavailableReason::MissingSymbol)
    );
    assert_eq!(
        resolve(
            dense(),
            Fp4BuildCapabilities {
                compiled_targets: NV_DENSE_SM120_CUBLAS,
                kernel_symbols: ALL_SYMBOLS,
            },
            device(0, (12, 1)),
        ),
        Err(Fp4UnavailableReason::KernelNotCompiled),
        "an SM120 library registration must not leak onto SM121"
    );
}

#[test]
fn mixed_devices_are_resolved_by_index_and_exact_target() {
    let sm100 = device(0, (10, 0));
    let sm121 = device(1, (12, 1));
    assert!(resolve(dense(), build(), sm100).is_ok());
    assert!(resolve(dense(), build(), sm121).is_ok());
    assert!(resolve(grouped(), build(), sm100).is_ok());
    assert!(resolve(grouped(), build(), sm121).is_ok());
}

#[test]
fn format_layout_alignment_workspace_and_capture_are_declared() {
    let capability = resolve(grouped(), build(), device(0, (12, 1))).expect("supported");
    assert_eq!(capability.format, Fp4Format::NvFp4);
    assert_eq!(
        capability.activation,
        Fp4ActivationScheme::Static(Fp4Format::NvFp4)
    );
    assert_eq!(capability.operation, Fp4Operation::RoutedMoe);
    assert_eq!(capability.dtype, Fp4DType::Bfloat16);
    assert_eq!(capability.layout, Fp4Layout::ExpertMajor);
    assert_eq!(capability.alignment.output_features, 64);
    assert_eq!(capability.alignment.reduction_features, 64);
    assert!(capability.capture_supported);
    let policy = capability.policy_capability();
    assert_eq!(policy.weight_format, Fp4Format::NvFp4);
    assert_eq!(policy.activation_format, Fp4Format::NvFp4);
    assert_eq!(
        policy.activation_kind,
        crate::fp4_policy::Fp4ActivationKind::Static
    );
    assert_eq!(policy.operation, Fp4Operation::RoutedMoe);

    let mx = resolve(mx_grouped(), build(), device(0, (12, 1))).expect("supported");
    assert_eq!(mx.operation, Fp4Operation::RoutedMoe);
    assert_eq!(mx.layout, Fp4Layout::ExpertMajor);
    assert_eq!(mx.alignment.output_features, 8);
    assert_eq!(mx.alignment.reduction_features, 32);
    let mut misaligned = grouped();
    misaligned.output_features = 3585;
    assert_eq!(
        resolve(misaligned, build(), device(0, (12, 1))),
        Err(Fp4UnavailableReason::Misaligned)
    );
    let mut dense_misaligned = dense();
    dense_misaligned.reduction_features = 21505;
    assert_eq!(
        resolve(dense_misaligned, build(), device(0, (12, 1))),
        Err(Fp4UnavailableReason::Misaligned)
    );
    let mut no_workspace = grouped();
    no_workspace.workspace_available = false;
    assert_eq!(
        resolve(no_workspace, build(), device(0, (12, 1))),
        Err(Fp4UnavailableReason::WorkspaceRequired)
    );
}

#[test]
fn unavailable_paths_never_reach_the_launch_closure() {
    let launches = Cell::new(0);
    let try_launch = |request, build, device| {
        if resolve(request, build, device).is_ok() {
            launches.set(launches.get() + 1);
        }
    };
    try_launch(dense(), build(), device(0, (9, 0)));
    try_launch(dense(), build(), device(0, (11, 1)));
    try_launch(dense(), build(), device(0, (13, 0)));
    try_launch(
        dense(),
        Fp4BuildCapabilities {
            compiled_targets: NV_DENSE_SM100A,
            kernel_symbols: ALL_SYMBOLS,
        },
        device(0, (10, 3)),
    );
    try_launch(
        dense(),
        Fp4BuildCapabilities {
            compiled_targets: NV_DENSE_SM100A,
            kernel_symbols: 0,
        },
        device(0, (10, 0)),
    );
    try_launch(grouped(), build(), None);
    assert_eq!(launches.get(), 0);
}

#[test]
fn runtime_probe_reports_the_real_build_without_launching() {
    let summary = current_summary();
    assert!(summary.contains("compiled=0x"), "{summary}");
    assert!(summary.contains("symbols=0x"), "{summary}");
    assert_eq!(
        current_variant_available(Fp4KernelVariant::NvGroupedMoeBlackwell),
        crate::fused_moe_nvfp4_available(),
        "the shared registry and the grouped-kernel bridge disagree: {summary}"
    );
    assert_eq!(
        current_variant_available(Fp4KernelVariant::MxGroupedMoeBlackwellCutlass),
        crate::grouped_mxfp4_qmm_available(),
        "the shared registry and grouped MXFP4 bridge disagree: {summary}"
    );
    eprintln!("FP4 capability: {summary}");
}
