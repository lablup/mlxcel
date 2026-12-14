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

//! ROCm serving slot admission. Fixed-width serving tunes have no evidence
//! for changing parallelism. Only a separately validated, explicitly loaded
//! profile can carry that decision to an auto-parallel server.

use std::path::Path;

use mlxcel_core::autotune::catalog::{
    DeviceSignature, ModelSignature, ProfileSource, TUNING_PROFILE_ENV, TuningProfile,
    collect_profiles, select_profile,
};
use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
use mlxcel_core::memory;

use crate::memory_estimate as est;

pub(super) fn is_uma(arch: &str) -> Option<bool> {
    match arch {
        "gfx1150" | "gfx1151" | "gfx1152" | "gfx1103" => Some(true),
        "gfx1200" | "gfx1201" | "gfx1100" | "gfx1101" | "gfx1102" => Some(false),
        _ => None,
    }
}

fn fits(total: u64, free: u64, uma: bool, demand: u64, workspace: u64, cache: u64) -> bool {
    total > 0
        && free > 0
        && free <= total
        && demand > 0
        && demand
            .checked_add(workspace)
            .and_then(|v| v.checked_add(cache))
            .and_then(|v| v.checked_add(total.div_ceil(if uma { 4 } else { 10 })))
            .is_some_and(|v| v <= free)
}

/// Check a ROCm serving candidate before loading its weights. The estimate
/// already includes activation, allocator and in-flight reserves. Also keep
/// space for v2 workspace and the allocator cache. Never combine device and
/// host free-memory counters on an APU.
pub fn rocm_serving_budget(
    path: &Path,
    slots: usize,
    ctx: usize,
    unified: bool,
) -> Result<(), &'static str> {
    if gpu_backend_kind() != GpuBackendKind::Rocm {
        return Ok(());
    }
    let uma = mlxcel_core::rocm_arch::device_gfx_target()
        .and_then(is_uma)
        .ok_or("unknown ROCm memory topology")?;
    if slots == 0 || slots > 32 || ctx > i32::MAX as usize {
        return Err("ROCm serving candidate outside the measured slot or context range");
    }
    let model = ModelSignature::from_model_dir(path).ok_or("missing model config")?;
    // Unified KV may give a single slot the entire explicit context.
    let per_slot = match ctx {
        0 => est::DEFAULT_CTX_LEN,
        _ if unified => ctx as u64,
        _ => ctx.div_ceil(slots) as u64,
    };
    let n = slots as u64;
    let e = est::estimate_total_memory(
        path,
        per_slot,
        n,
        est::QuantHint::Default,
        mlxcel_core::cache::KVCacheMode::default(),
    );
    if !e.fits
        || e.weights_source != est::WeightsSource::ExactSafetensors
        || e.kv_source != est::KvSource::Config
        || e.kv_cache_bytes == 0
        || e.weights_bytes == 0
        || model.num_hidden_layers == 0
    {
        return Err("missing exact weights or KV geometry, or startup estimate exceeds memory");
    }
    let cache = crate::execution::runtime::cache_limit_env_override()
        .unwrap_or(crate::execution::runtime::DEFAULT_CACHE_LIMIT_BYTES)
        .ok_or("unbounded ROCm allocator cache")?;
    let workspace =
        est::paged_v2_workspace_reserve_bytes(path, model.num_hidden_layers as usize, n);
    if !fits(
        memory::device_total_memory(),
        memory::device_free_memory(),
        uma,
        e.total_bytes,
        workspace,
        cache,
    ) {
        return Err("insufficient or unknown free memory after ROCm reserves");
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct Settings {
    ctx: usize,
    unified: bool,
    slab: bool,
    rows: bool,
    scatter: bool,
}

fn candidate(
    p: &TuningProfile,
    d: &DeviceSignature,
    m: &ModelSignature,
    s: Settings,
) -> Option<usize> {
    let slots = p.workload.as_ref()?.parallel? as usize;
    let evidence = p.rocm_slots.as_ref()?;
    let measured = p.measured.as_ref()?;
    (p.match_score(d, m) == Some(6)
        && !d.name.is_empty()
        && !m.model_type.is_empty()
        && !m.quantization.is_empty()
        && m.num_hidden_layers > 0
        && m.hidden_size > 0
        && matches!(slots, 1 | 2 | 4 | 8 | 16 | 32)
        && is_uma(d.arch.as_deref()?)? == evidence.uma
        && measured.mlxcel_version == env!("CARGO_PKG_VERSION")
        && measured.baseline_tok_s > 0.0
        && measured.output_tok_s.is_finite()
        && measured.output_tok_s > measured.baseline_tok_s
        && evidence.greedy_matches
        && evidence.pairs >= 5
        && evidence.ctx_size == s.ctx
        && evidence.kv_unified == s.unified
        && evidence.slab_plan == s.slab
        && evidence.prefill_rows == s.rows
        && evidence.kv_scatter == s.scatter)
        .then_some(slots)
}

pub(super) fn profile_slots(
    path: &Path,
    ctx: usize,
    unified: bool,
) -> Option<Result<usize, &'static str>> {
    let source = std::env::var_os(TUNING_PROFILE_ENV)?;
    if source.is_empty()
        || source == "off"
        || path.as_os_str().is_empty()
        || gpu_backend_kind() != GpuBackendKind::Rocm
        || (std::env::var_os(mlxcel_core::autotune::AUTOTUNE_ENV).is_some()
            && !mlxcel_core::autotune::mode().reads_cache())
    {
        return None;
    }
    let device = DeviceSignature::current();
    let model = ModelSignature::from_model_dir(path)?;
    let (ProfileSource::Explicit(_), p) =
        select_profile(collect_profiles(Some(path)).0, &device, &model)?
    else {
        return None;
    };
    p.rocm_slots.as_ref()?;
    let enabled = |name: &str| std::env::var(name).as_deref() == Ok("1");
    let settings = Settings {
        ctx,
        unified,
        slab: enabled("MLXCEL_ROCM_PAGED_SLAB_PLAN"),
        rows: enabled("MLXCEL_PAGED_PREFILL_ROWS") && mlxcel_core::default_device_is_gpu(),
        scatter: mlxcel_core::cache::hip_decode_scatter_enabled(),
    };
    if std::env::var_os(est::PAGED_SLAB_BLOCKS_ENV).is_some()
        || device.arch.as_deref() != mlxcel_core::rocm_arch::device_gfx_target()
    {
        return Some(Err("explicit slab override or different ROCm target"));
    }
    let Some(n) = candidate(&p, &device, &model, settings) else {
        return Some(Err("stale, incompatible or unconfirmed slot measurement"));
    };
    Some(rocm_serving_budget(path, n, ctx, unified).map(|()| n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rocm_slots_budget_counts_workspace_cache_and_host_reserve() {
        assert!(fits(100, 95, true, 60, 5, 5));
        assert!(!fits(100, 94, true, 60, 5, 5));
        assert!(fits(100, 80, false, 60, 5, 5));
        for (total, free) in [(0, 0), (100, 0), (100, 101)] {
            assert!(!fits(total, free, false, 1, 0, 0));
        }
        assert!(!fits(u64::MAX, u64::MAX, false, u64::MAX, 1, 0));
    }

    #[test]
    fn rocm_slots_only_known_rdna_targets() {
        assert_eq!(is_uma("gfx1151"), Some(true));
        assert_eq!(is_uma("gfx1201"), Some(false));
        for arch in ["gfx942", "gfx9999", "sm_100", "M5", ""] {
            assert_eq!(is_uma(arch), None);
        }
    }

    #[test]
    fn rocm_slots_require_exact_evidence_and_matching_context() {
        let p: TuningProfile = serde_json::from_value(serde_json::json!({
            "schema":1,
            "device":{"arch":"gfx1151","name":"Radeon"},
            "model":{"model_type":"gemma4","quantization":"affine4","hidden_size":1536,"num_hidden_layers":35},
            "workload":{"parallel":8,"concurrency":16},
            "rocm_slots":{"uma":true,"ctx_size":16384,"kv_unified":true,"pairs":5,
                "greedy_matches":true,"slab_plan":false,"prefill_rows":false,"kv_scatter":false},
            "measured":{"mlxcel_version":env!("CARGO_PKG_VERSION"),"output_tok_s":90,"baseline_tok_s":80}
        })).unwrap();
        let d = DeviceSignature {
            name: "Radeon".into(),
            arch: Some("gfx1151".into()),
        };
        let m = ModelSignature {
            model_type: "gemma4".into(),
            quantization: "affine4".into(),
            hidden_size: 1536,
            num_hidden_layers: 35,
        };
        let s = Settings {
            ctx: 16384,
            unified: true,
            slab: false,
            rows: false,
            scatter: false,
        };
        assert_eq!(candidate(&p, &d, &m, s), Some(8));
        for other in [
            Settings { ctx: 8192, ..s },
            Settings {
                unified: false,
                ..s
            },
            Settings { slab: true, ..s },
            Settings { rows: true, ..s },
            Settings { scatter: true, ..s },
        ] {
            assert_eq!(candidate(&p, &d, &m, other), None);
        }
        let reject = |edit: fn(&mut TuningProfile)| {
            let mut altered = p.clone();
            edit(&mut altered);
            assert_eq!(candidate(&altered, &d, &m, s), None);
        };
        reject(|p| p.rocm_slots = None);
        reject(|p| p.model.hidden_size = None);
        reject(|p| p.device.arch = Some("gfx1201".into()));
        reject(|p| p.measured.as_mut().unwrap().mlxcel_version = "stale".into());
        reject(|p| p.measured.as_mut().unwrap().output_tok_s = 80.);
        reject(|p| p.rocm_slots.as_mut().unwrap().pairs = 4);
        reject(|p| p.rocm_slots.as_mut().unwrap().greedy_matches = false);
        reject(|p| p.rocm_slots.as_mut().unwrap().uma = false);
        reject(|p| p.workload.as_mut().unwrap().parallel = Some(64));
    }
}
