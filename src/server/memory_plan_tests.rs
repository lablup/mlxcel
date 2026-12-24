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
        kv_budget_cap_bytes: None,
        unified_memory: false,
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
    // A discrete device where other processes already hold memory: the free
    // figure, not the utilization cap, decides.
    let plan = compute_memory_plan(MemoryPlanInputs {
        total_bytes: 120 * GB,
        free_bytes: 80 * GB,
        kv_need_bytes: 40 * GB,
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
fn transient_reserve_is_the_larger_of_peak_and_cache_bound() {
    let base = inputs();
    assert_eq!(base.transient_bytes(), 5 * GB);
    let unbounded = MemoryPlanInputs {
        cache_limit_bytes: 0,
        ..base
    };
    assert_eq!(unbounded.transient_bytes(), 4 * GB);
}

// ---------------------------------------------------------------------------
// An explicit --kv-cache-budget caps the planned budget (issue #4313)
// ---------------------------------------------------------------------------

#[test]
fn an_explicit_kv_cache_budget_keeps_the_plan() {
    assert_eq!(
        startup_plan_kv_cap(Some(PagedBudgetDirective::Auto)),
        Some(None)
    );
    assert_eq!(
        startup_plan_kv_cap(Some(PagedBudgetDirective::Bytes(8 * GB))),
        Some(Some(8 * GB))
    );
    assert_eq!(
        startup_plan_kv_cap(Some(PagedBudgetDirective::Disabled)),
        None
    );
    assert_eq!(startup_plan_kv_cap(None), None);
}

#[test]
fn an_explicit_cap_below_the_planned_budget_becomes_the_budget() {
    let uncapped = compute_memory_plan(inputs()).expect("fits");
    let plan = compute_memory_plan(MemoryPlanInputs {
        kv_budget_cap_bytes: Some(60 * GB),
        ..inputs()
    })
    .expect("50 GiB of KV fits a 60 GiB cap");
    assert_eq!(plan.kv_budget_bytes, 60 * GB);
    assert_eq!(
        plan.memory_limit_bytes,
        uncapped.memory_limit_bytes - (uncapped.kv_budget_bytes - 60 * GB),
        "the allocator limit shrinks with the budget"
    );
    assert!(plan.summary().contains("capped"), "{}", plan.summary());
}

#[test]
fn an_explicit_cap_above_the_planned_budget_changes_nothing() {
    let uncapped = compute_memory_plan(inputs()).expect("fits");
    let plan = compute_memory_plan(MemoryPlanInputs {
        kv_budget_cap_bytes: Some(500 * GB),
        ..inputs()
    })
    .expect("fits");
    assert_eq!(plan.kv_budget_bytes, uncapped.kv_budget_bytes);
    assert_eq!(plan.memory_limit_bytes, uncapped.memory_limit_bytes);
}

#[test]
fn an_explicit_cap_below_the_need_refuses_to_start() {
    let err = compute_memory_plan(MemoryPlanInputs {
        kv_budget_cap_bytes: Some(40 * GB),
        ..inputs()
    })
    .unwrap_err();
    assert!(err.contains("need 50.00 GiB"), "{err}");
    assert!(err.contains("--kv-cache-budget"), "{err}");
}

#[test]
fn the_explicit_cap_keeps_the_pool_size_the_flag_gave_without_the_plan() {
    // Pool = BYTES - workspace without the plan; the plan adds the dense
    // layers back because its budget covers them too.
    assert_eq!(
        explicit_kv_budget_cap_bytes(10 * GB, GB / 32, 0),
        10 * GB - GB / 32
    );
    assert_eq!(
        explicit_kv_budget_cap_bytes(10 * GB, GB / 32, 2 * GB),
        12 * GB - GB / 32
    );
    assert_eq!(explicit_kv_budget_cap_bytes(GB / 64, GB / 32, 0), 0);
}

#[test]
fn the_plan_never_raises_the_operators_memory_limit() {
    assert_eq!(allocator_limit_bytes(60 * GB, None), 60 * GB);
    assert_eq!(allocator_limit_bytes(60 * GB, Some(40 * GB)), 40 * GB);
    assert_eq!(allocator_limit_bytes(60 * GB, Some(90 * GB)), 60 * GB);
}

#[test]
fn an_explicit_cap_at_the_extremes_neither_wraps_nor_starts_unbounded() {
    // Below the workspace reserve the cap is empty, so any KV need refuses
    // instead of resolving to an unbounded pool.
    let tiny = compute_memory_plan(MemoryPlanInputs {
        kv_budget_cap_bytes: Some(explicit_kv_budget_cap_bytes(1, GB / 32, 0)),
        kv_need_bytes: 1,
        ..inputs()
    });
    assert!(tiny.is_err());
    // The largest byte count is no cap at all.
    let huge = compute_memory_plan(MemoryPlanInputs {
        kv_budget_cap_bytes: Some(explicit_kv_budget_cap_bytes(u64::MAX, 0, 2 * GB)),
        ..inputs()
    })
    .expect("fits");
    let uncapped = compute_memory_plan(inputs()).expect("fits");
    assert_eq!(huge.kv_budget_bytes, uncapped.kv_budget_bytes);
}

/// GB10-shaped inputs, rounded from a measured startup: 120 GiB of unified
/// memory, of which the OS and other processes already hold about 68 GiB, so
/// 34 GiB is free after an 18 GiB model loaded.
fn shared_unified_host(utilization: f64) -> MemoryPlanInputs {
    MemoryPlanInputs {
        total_bytes: 120 * GB,
        free_bytes: 34 * GB,
        utilization,
        active_after_load_bytes: 18 * GB,
        activation_peak_bytes: GB,
        workspace_bytes: GB / 32,
        cache_limit_bytes: 2 * GB,
        kv_need_bytes: 13 * GB,
        unified_memory: true,
        kv_budget_cap_bytes: None,
    }
}

#[test]
fn unified_margin_does_not_charge_other_processes_twice() {
    // On unified memory the free figure already leaves out what other
    // processes hold. Keeping a further `(1 - u) * total` margin out of it
    // charged their share twice: at u = 0.75 the 30 GiB margin left under
    // 2 GiB for a 13 GiB KV need and the server refused to start. The margin
    // is `(1 - u)` of the memory this server can reach (free plus its own
    // resident bytes), so it still keeps headroom for the host.
    let plan = compute_memory_plan(shared_unified_host(0.75)).expect("13 GiB of KV fits");
    let reachable = 34 * GB + 18 * GB;
    let margin = reachable - (reachable as f64 * 0.75).floor() as u64;
    let from_free = 34 * GB - 2 * GB - GB / 32 - margin;
    assert_eq!(plan.kv_from_free_bytes, Some(from_free));
    assert_eq!(plan.kv_budget_bytes, from_free);
}

#[test]
fn lowering_utilization_on_unified_memory_shrinks_the_budget_but_still_starts() {
    let low = compute_memory_plan(shared_unified_host(0.75)).expect("fits at 0.75");
    let high = compute_memory_plan(shared_unified_host(0.90)).expect("fits at 0.90");
    assert!(low.kv_budget_bytes < high.kv_budget_bytes);
    assert!(low.kv_budget_bytes >= 13 * GB);
}

#[test]
fn unified_margin_matches_the_device_margin_when_nothing_else_holds_memory() {
    // Free plus this server's resident bytes is the whole device: the
    // unified margin is the same `(1 - u) * total` a discrete device keeps.
    let alone = MemoryPlanInputs {
        free_bytes: 102 * GB,
        ..shared_unified_host(0.90)
    };
    let discrete = MemoryPlanInputs {
        unified_memory: false,
        ..alone
    };
    assert_eq!(
        compute_memory_plan(alone).expect("fits").kv_budget_bytes,
        compute_memory_plan(discrete).expect("fits").kv_budget_bytes
    );
}

#[test]
fn unified_margin_fits_the_measured_gb10_startup_that_was_refused() {
    // The figures of the refused start in issue #4312, not rounded: 34.36 GiB
    // free of 119.70 GiB and a 12.82 GiB need at 0.75.
    let gib = |value: f64| (value * GB as f64) as u64;
    let measured = MemoryPlanInputs {
        total_bytes: gib(119.70),
        free_bytes: gib(34.36),
        utilization: 0.75,
        active_after_load_bytes: gib(17.66),
        activation_peak_bytes: gib(0.91),
        workspace_bytes: gib(0.04),
        cache_limit_bytes: gib(2.0),
        kv_need_bytes: gib(12.82),
        unified_memory: true,
        kv_budget_cap_bytes: None,
    };
    let plan = compute_memory_plan(measured).expect("the 0.75 plan fits what is free");
    assert!(plan.kv_budget_bytes >= measured.kv_need_bytes);
    let refused = compute_memory_plan(MemoryPlanInputs {
        unified_memory: false,
        ..measured
    })
    .unwrap_err();
    assert!(refused.contains("only 2.40 GiB"), "{refused}");
}

#[test]
fn unified_margin_never_exceeds_the_device_margin() {
    // `MemAvailable` can count reclaimable pages the loaded weights are also
    // charged for, so free plus the weights may pass the device total. The
    // reachable memory is capped there: the margin stays the device margin.
    let overlapping = MemoryPlanInputs {
        free_bytes: 130 * GB,
        ..shared_unified_host(0.75)
    };
    let from_free = |inputs| {
        compute_memory_plan(inputs)
            .expect("fits")
            .kv_from_free_bytes
            .expect("free memory is known")
    };
    assert_eq!(
        from_free(overlapping),
        from_free(MemoryPlanInputs {
            unified_memory: false,
            ..overlapping
        })
    );
    // At utilization 1 nothing is held back beyond the plan itself.
    assert_eq!(
        from_free(shared_unified_host(1.0)),
        34 * GB - 2 * GB - GB / 32
    );
}
