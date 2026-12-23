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

//! Tests for the CUDA server startup memory plan (issue #3664).

use super::*;

const GB: u64 = 1024 * 1024 * 1024;

fn inputs() -> MemoryPlanInputs {
    MemoryPlanInputs {
        total_bytes: 180 * GB,
        free_bytes: 0,
        utilization: 0.90,
        active_after_load_bytes: 20 * GB,
        activation_peak_bytes: 4 * GB,
        workspace_bytes: GB / 32,
        cache_limit_bytes: 5 * GB,
        kv_need_bytes: 50 * GB,
        unified: false,
    }
}

#[test]
fn plan_runs_only_on_the_cuda_backend() {
    // The Metal (and ROCm, CPU) startup path must stay structurally unchanged:
    // the plan is unreachable there.
    for kind in GpuBackendKind::ALL {
        assert_eq!(
            startup_memory_plan_applies(kind),
            kind == GpuBackendKind::Cuda,
            "{kind:?}"
        );
    }
}

#[test]
fn utilization_parses_a_fraction_in_zero_one() {
    assert_eq!(parse_gpu_memory_utilization("0.9"), Ok(0.9));
    assert_eq!(parse_gpu_memory_utilization(" 1 "), Ok(1.0));
    for bad in ["0", "-0.1", "1.01", "nan", "inf", "lots", ""] {
        assert!(parse_gpu_memory_utilization(bad).is_err(), "{bad}");
    }
}

#[test]
fn derived_cache_limit_is_kept_between_two_and_eight_gib() {
    assert_eq!(derived_cache_limit_bytes(0), 2 * GB);
    assert_eq!(derived_cache_limit_bytes(GB), 2 * GB);
    assert_eq!(derived_cache_limit_bytes(4 * GB), 5 * GB);
    // Capped at the sweep's best bound.
    assert_eq!(derived_cache_limit_bytes(8 * GB), 8 * GB);
    assert_eq!(derived_cache_limit_bytes(11 * GB), 8 * GB);
}

#[test]
fn unified_memory_devices_are_the_integrated_ones() {
    assert!(is_unified_memory_cuda_device(12001)); // GB10
    assert!(is_unified_memory_cuda_device(11000)); // Thor
    assert!(is_unified_memory_cuda_device(8007)); // Orin
    assert!(!is_unified_memory_cuda_device(10000)); // B200
    assert!(!is_unified_memory_cuda_device(9000)); // H100 / GH200
    assert!(!is_unified_memory_cuda_device(-1));
}

#[test]
fn budget_is_the_utilization_cap_minus_everything_committed() {
    let plan = compute_memory_plan(inputs()).expect("fits");
    let cap = (180.0 * GB as f64 * 0.9).floor() as u64;
    assert_eq!(plan.utilization_cap_bytes, cap);
    // The cache bound (5 GB) and the activation peak (4 GB) share bytes: the
    // larger one is reserved, not their sum.
    let committed = 20 * GB + 5 * GB + GB / 32;
    assert_eq!(plan.kv_budget_bytes, cap - committed);
    assert_eq!(plan.kv_from_free_bytes, None);
    assert_eq!(plan.memory_limit_bytes, cap);
}

#[test]
fn free_memory_bounds_the_budget_on_a_shared_host() {
    // A discrete device whose free figure is already below the utilization cap:
    // the free bound, with the (1 - utilization) * total margin, decides.
    let plan = compute_memory_plan(MemoryPlanInputs {
        total_bytes: 120 * GB,
        free_bytes: 80 * GB,
        kv_need_bytes: 40 * GB,
        unified: false,
        ..inputs()
    })
    .expect("fits");
    let margin = 120 * GB - (120.0 * GB as f64 * 0.9).floor() as u64;
    let from_free = 80 * GB - 5 * GB - GB / 32 - margin;
    assert_eq!(plan.kv_from_free_bytes, Some(from_free));
    assert!(from_free < plan.kv_from_utilization_bytes);
    assert_eq!(plan.kv_budget_bytes, from_free);
    assert!(plan.memory_limit_bytes <= plan.utilization_cap_bytes);
}

#[test]
fn a_plan_that_cannot_fit_the_slabs_is_a_startup_error_naming_the_numbers() {
    let err = compute_memory_plan(MemoryPlanInputs {
        kv_need_bytes: 257 * GB,
        ..inputs()
    })
    .expect_err("257 GB of KV cannot fit a 180 GB device");
    for needle in [
        "257.00 GiB",
        "weights 20.00 GiB",
        "activation peak 4.00 GiB",
        "--parallel",
        "--gpu-memory-utilization",
        "--kv-cache-budget",
    ] {
        assert!(err.contains(needle), "{needle} missing from: {err}");
    }
}

#[test]
fn unified_memory_margin_is_taken_against_reachable_memory() {
    // Shapes from the GB10 log in issue #4312: other processes hold ~68 GiB,
    // so `free` is 34.36 GiB and the old margin (1 - 0.75) * 119.70 GiB
    // double-counted them and left only 2.40 GiB for a 12.82 GiB need.
    let gb = |g: f64| (g * GB as f64) as u64;
    let base = MemoryPlanInputs {
        total_bytes: gb(119.70),
        free_bytes: gb(34.36),
        unified: true,
        active_after_load_bytes: gb(17.66),
        activation_peak_bytes: gb(0.91),
        workspace_bytes: gb(0.04),
        cache_limit_bytes: gb(2.00),
        kv_need_bytes: gb(12.82),
        utilization: 0.75,
    };
    let plan = compute_memory_plan(base).expect("the 0.75 plan fits what is free");
    let plan_090 = compute_memory_plan(MemoryPlanInputs {
        utilization: 0.90,
        ..base
    })
    .expect("the 0.90 plan fits");
    assert!(plan.kv_budget_bytes >= base.kv_need_bytes);
    assert!(plan.kv_budget_bytes < plan_090.kv_budget_bytes);
}

#[test]
fn unified_and_discrete_budgets_agree_when_nothing_else_holds_memory() {
    // Nothing else on the host: free = total - active.
    let total = 120 * GB;
    let active = 20 * GB;
    let shared = MemoryPlanInputs {
        total_bytes: total,
        free_bytes: total - active,
        unified: true,
        utilization: 0.75,
        active_after_load_bytes: active,
        kv_need_bytes: 10 * GB,
        ..inputs()
    };
    let discrete = MemoryPlanInputs {
        unified: false,
        ..shared
    };
    let a = compute_memory_plan(shared).expect("fits");
    let b = compute_memory_plan(discrete).expect("fits");
    assert_eq!(a.kv_budget_bytes, b.kv_budget_bytes);
}

#[test]
fn transient_reserve_is_the_larger_of_peak_and_cache_bound() {
    let base = inputs();
    assert_eq!(base.transient_bytes(), 5 * GB);
    let unbounded = MemoryPlanInputs {
        cache_limit_bytes: 0,
        ..base
    };
    assert_eq!(unbounded.transient_bytes(), 4 * GB);
}
