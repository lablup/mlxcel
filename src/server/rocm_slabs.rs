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

//! Opt-in ROCm first-slab sizing (#3990). The scheduler still enforces its
//! configured context. A smaller slab means a later spill, never truncation.

use super::memory_plan::WorkerPlanRequest;
use crate::memory_estimate::{self as est, PagedBudgetDirective};
use mlxcel_core::cache::PagedLayerGeometry;
use mlxcel_core::hardware::GpuBackendKind;

pub(super) fn enabled(
    backend: GpuBackendKind,
    directive: Option<PagedBudgetDirective>,
    override_set: bool,
    switch: Option<&str>,
) -> bool {
    backend == GpuBackendKind::Rocm
        && switch == Some("1")
        && !override_set
        && matches!(
            directive,
            Some(PagedBudgetDirective::Auto | PagedBudgetDirective::Bytes(_))
        )
}

/// Existing explicit limits already refer to one slot. Only split an inferred
/// training window, and only when that window is shared.
pub(super) fn context(
    explicit: Option<usize>,
    trained: Option<usize>,
    unified: bool,
    batch: usize,
) -> usize {
    explicit
        .filter(|&n| n > 0)
        .unwrap_or_else(|| match trained.filter(|&n| n > 0) {
            Some(n) if unified => n.div_ceil(batch.max(1)),
            Some(n) => n,
            None => est::DEFAULT_CTX_LEN as usize,
        })
}

#[derive(Debug, Clone, Copy)]
struct Capacity {
    total: u64,
    free: u64,
    transient: u64,
    workspace: u64,
    uma: bool,
}

impl Capacity {
    fn pool_limit(self) -> Option<u64> {
        if self.total == 0 || self.free == 0 || self.free > self.total {
            return None;
        }
        // hipMemGetInfo already excludes loaded weights. Reserve more for
        // concurrent host activity on APUs. Never add Linux MemAvailable to
        // the dedicated carve-out, or count workspace in the block cap twice.
        let reserve = self.total.div_ceil(if self.uma { 4 } else { 10 });
        Some(
            self.free
                .saturating_sub(reserve)
                .saturating_sub(self.transient)
                .saturating_sub(self.workspace),
        )
    }
}

#[derive(Debug)]
pub(super) struct Plan {
    pub blocks: usize,
    pub slabs: Vec<usize>,
    ctx: u64,
    requested: u64,
    allocated: u64,
    cap: u64,
}

fn slab_cost(
    geometry: &[PagedLayerGeometry],
    rows: &[usize],
    block_size: usize,
    one_byte: bool,
) -> Option<u64> {
    est::paged_layer_block_bytes(geometry, block_size, one_byte)
        .into_iter()
        .zip(rows)
        .zip(geometry)
        .filter(|(_, layer)| layer.in_pool())
        .try_fold(0_u64, |sum, ((bytes, &count), _)| {
            sum.checked_add(bytes.checked_mul(count as u64)?)
        })
}

fn fit(r: WorkerPlanRequest<'_>, limit: u64, blocks: usize, mean: u64) -> Result<Plan, String> {
    let overflow = || "ROCm KV geometry exceeds the supported byte range".to_string();
    if r.block_size == 0 || r.batch == 0 || mean == 0 || r.per_slot_ctx == 0 {
        return Err("ROCm KV geometry or context is empty".into());
    }
    let cap = limit.min((blocks as u64).checked_mul(mean).ok_or_else(overflow)?);
    // Dense ring buffers live outside the paged pool. They retain their full
    // configured size even when the first paged slab is made smaller.
    let dense = r
        .geometry
        .iter()
        .filter(|l| !l.pooled)
        .try_fold(0_u64, |sum, layer| {
            sum.checked_add(est::dense_layer_kv_bytes(
                std::slice::from_ref(layer),
                r.batch,
                r.per_slot_ctx,
                false,
            ))
        })
        .ok_or_else(overflow)?;
    let blocks = ((cap.saturating_sub(dense) / mean) as usize).min(blocks);
    let cap = blocks as u64 * mean;
    let cost = |ctx| {
        let slabs = est::planned_layer_slab_blocks(
            r.geometry,
            r.block_size,
            r.batch,
            ctx,
            r.retained_rows,
            r.prefill_piece,
            r.sliding_extra_rows,
        );
        let bytes =
            slab_cost(r.geometry, &slabs, r.block_size, r.pool_one_byte).ok_or_else(overflow)?;
        Ok::<_, String>((slabs, bytes))
    };
    // The pool mints per-layer blocks. A mixture of wide and narrow layers
    // can satisfy the byte cap while still exceeding the admission count.
    let fits = |rows: &[usize], bytes: u64| {
        bytes > 0
            && bytes <= cap
            && r.geometry
                .iter()
                .zip(rows)
                .filter(|(layer, _)| layer.in_pool())
                .try_fold(0usize, |sum, (_, row)| sum.checked_add(*row))
                .is_some_and(|count| count <= blocks)
    };
    let (slabs, requested) = cost(r.per_slot_ctx)?;
    if fits(&slabs, requested) {
        return Ok(Plan {
            blocks,
            slabs,
            ctx: r.per_slot_ctx,
            requested,
            allocated: requested,
            cap,
        });
    }
    // Search whole contexts rather than scaling byte totals. This preserves
    // the existing rounding, pin, rewind and cohort terms exactly once and
    // never rounds a scaled slab back up over the budget.
    let (slabs, allocated) = cost(1)?;
    if !fits(&slabs, allocated) {
        return Err(format!(
            "ROCm KV minimum slabs require {allocated} bytes, pool cap {cap} bytes and {blocks} blocks. Reduce --parallel, prompt cache or prefill caps"
        ));
    }
    let mut plan = Plan {
        blocks,
        slabs,
        ctx: 1,
        requested,
        allocated,
        cap,
    };
    let mut high = r.per_slot_ctx;
    while high - plan.ctx > 1 {
        let mid = plan.ctx + (high - plan.ctx) / 2;
        let (rows, bytes) = cost(mid)?;
        if !fits(&rows, bytes) {
            high = mid;
        } else {
            plan.ctx = mid;
            plan.allocated = bytes;
            plan.slabs = rows;
        }
    }
    Ok(plan)
}

pub(super) fn plan(
    r: WorkerPlanRequest<'_>,
    budget: Option<usize>,
) -> Result<Option<Plan>, String> {
    use mlxcel_core::memory;
    let Some(arch) = mlxcel_core::rocm_arch::device_gfx_target() else {
        return Ok(None);
    };
    let uma = match arch {
        "gfx1150" | "gfx1151" | "gfx1152" | "gfx1103" => true,
        "gfx1200" | "gfx1201" | "gfx1100" | "gfx1101" | "gfx1102" => false,
        _ => return Ok(None),
    };
    let Some(mean) = est::paged_block_bytes_with_geometry(
        r.model_path,
        r.geometry.len(),
        r.block_size,
        r.pool_one_byte,
        Some(r.geometry),
    ) else {
        return Ok(None);
    };
    let estimate = est::estimate_total_memory(
        r.model_path,
        r.profile_tokens as u64,
        r.batch,
        est::QuantHint::Default,
        mlxcel_core::cache::KVCacheMode::default(),
    );
    let cache = crate::execution::runtime::cache_limit_env_override()
        .unwrap_or(crate::execution::runtime::DEFAULT_CACHE_LIMIT_BYTES);
    let Some(cache) = cache else { return Ok(None) };
    let capacity = Capacity {
        total: memory::device_total_memory(),
        free: memory::device_free_memory(),
        transient: cache
            .max(estimate.activation_bytes)
            .saturating_add(estimate.backend_inflight_bytes),
        workspace: est::paged_v2_workspace_reserve_bytes(r.model_path, r.geometry.len(), r.batch),
        uma,
    };
    let Some(limit) = capacity.pool_limit() else {
        tracing::warn!("ROCm memory unavailable, retaining configured slab sizing");
        return Ok(None);
    };
    let budget = budget.unwrap_or(0);
    let p = fit(r, limit, budget, mean)?;
    let reason = if p.requested == p.allocated {
        "fits"
    } else if limit < (budget as u64).saturating_mul(mean) {
        "device headroom"
    } else {
        "KV budget"
    };
    tracing::info!(
        arch,
        uma,
        free_bytes = capacity.free,
        transient_bytes = capacity.transient,
        workspace_bytes = capacity.workspace,
        configured_blocks = budget,
        requested_ctx = r.per_slot_ctx,
        fitted_ctx = p.ctx,
        batch = r.batch,
        requested_bytes = p.requested,
        slab_bytes = p.allocated,
        cap_bytes = p.cap,
        block_budget = p.blocks,
        reason,
        "ROCm paged slab plan"
    );
    Ok(Some(p))
}

#[cfg(test)]
#[path = "rocm_slabs_tests.rs"]
mod tests;
