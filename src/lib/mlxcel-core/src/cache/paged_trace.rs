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

//! Host-side paged decode telemetry (#3982). Sample the final dispatch, never
//! trial launches from autotuning or unsuccessful intermediate cascade plans.
use super::{PagedBlockPool, PagedSequenceState};
use crate::paged_v2::PagedDecodeOutcome;
use std::{cell::RefCell, marker::PhantomData, rc::Rc, sync::LazyLock};

#[derive(Default, Debug)]
struct Stats {
    v1: u64,
    v2: u64,
    cascade: u64,
    cascade_retry: u64,
    multi_slab: u64,
    no_storage: u64,
    unsupported_layout: u64,
    unavailable_port: u64,
    no_visible_tokens: u64,
    below_floor: u64,
    kill_switch: u64,
    plan_rejected: u64,
    view_failed: u64,
    planned_blocks: usize,
    allocated_slabs: usize,
    live_rows: usize,
    peak_blocks: usize,
    first_spill: Option<Spill>,
}

#[derive(Debug, PartialEq)]
struct Spill {
    layer: usize,
    live_rows: usize,
    blocks: usize,
    planned_blocks: usize,
    allocated_slabs: usize,
}

impl Stats {
    fn observe(&mut self, sample: Spill) {
        self.planned_blocks = sample.planned_blocks;
        self.allocated_slabs = sample.allocated_slabs;
        self.live_rows = sample.live_rows;
        self.peak_blocks = self.peak_blocks.max(sample.blocks);
        if self.first_spill.is_none() && sample.allocated_slabs > 1 {
            self.first_spill = Some(sample);
        }
    }

    fn batched(&mut self, outcome: &PagedDecodeOutcome) {
        use PagedDecodeOutcome::*;
        match outcome {
            Fused { .. } => self.v2 += 1,
            FusedCascade { .. } => self.cascade += 1,
            CascadeFailed(_) => {
                // A successful flat launch after a failed cascade is one decode.
                self.cascade_retry += 1;
                self.v2 += 1;
            }
            MultiSlab {
                k_slabs, v_slabs, ..
            } if *k_slabs <= 1 && *v_slabs <= 1 => self.no_storage += 1,
            MultiSlab { .. } => self.multi_slab += 1,
            UnservableGeometry(_) => self.unsupported_layout += 1,
            NoVisibleTokens => self.no_visible_tokens += 1,
            BelowFloor { .. } => self.below_floor += 1,
            KillSwitch => self.kill_switch += 1,
            PlanRejected(_) => self.plan_rejected += 1,
            ViewFailed(_) => self.view_failed += 1,
            // Only the missing port produces NotServable below pool entry.
            NotServable(_) => self.unavailable_port += 1,
        }
    }
}

#[derive(Default, Debug)]
struct Summary {
    full: Stats,
    sliding: Stats,
    // Preflight declines may have no pool at all. Keep separate from
    // completed layer decisions, since a caller can retry a single row.
    preflight: std::collections::BTreeMap<&'static str, u64>,
}

thread_local! {
    static ACTIVE: RefCell<Option<Box<Summary>>> = const { RefCell::new(None) };
}

static ENABLED: LazyLock<bool> =
    LazyLock::new(|| std::env::var("MLXCEL_PAGED_DECODE_TRACE").as_deref() == Ok("1"));

/// A single thread's paged decode report. Nested scopes restore the outer
/// counters on exit, including early returns. Dropping on another thread is forbidden.
#[must_use]
pub struct PagedDecodeTrace {
    source: &'static str,
    previous: Option<Box<Summary>>,
    local: PhantomData<Rc<()>>,
}

impl PagedDecodeTrace {
    pub fn server() -> Option<Self> {
        ENABLED.then(|| Self::start("server"))
    }

    pub(crate) fn direct() -> Option<Self> {
        ENABLED.then(|| Self::start("direct"))
    }

    fn start(source: &'static str) -> Self {
        let previous = ACTIVE.replace(Some(Box::default()));
        Self {
            source,
            previous,
            local: PhantomData,
        }
    }
}

impl Drop for PagedDecodeTrace {
    fn drop(&mut self) {
        if let Some(summary) = ACTIVE.replace(self.previous.take()) {
            // The direct benchmark has no tracing subscriber. Emit one stderr line
            // even there, without touching its machine-readable stdout.
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr(),
                "paged decode trace source={} {summary:?}",
                self.source
            );
        }
    }
}

pub(in crate::cache) fn preflight(reason: &'static str) {
    ACTIVE.with_borrow_mut(|slot| {
        if let Some(summary) = slot {
            *summary.preflight.entry(reason).or_default() += 1;
        }
    });
}

#[inline]
fn record(
    pool: &PagedBlockPool,
    states: &[&PagedSequenceState],
    idx: usize,
    update: impl FnOnce(&mut Stats),
) {
    ACTIVE.with_borrow_mut(|slot| {
        let Some(summary) = slot else { return };
        let Some(first) = states.first().and_then(|s| s.layer(idx)) else {
            return;
        };
        let stats = if first.window.is_some() {
            &mut summary.sliding
        } else {
            &mut summary.full
        };
        stats.observe(Spill {
            layer: idx,
            live_rows: states
                .iter()
                .filter_map(|s| s.layer(idx))
                .map(|l| l.visible_len())
                .sum(),
            blocks: pool.block_rows.get(idx).map_or(0, |rows| rows.len()),
            planned_blocks: pool.layer_slab_blocks(idx),
            allocated_slabs: pool.slab_count(idx),
        });
        update(stats);
    });
}

pub(super) fn batched(
    pool: &PagedBlockPool,
    states: &[&PagedSequenceState],
    idx: usize,
    outcome: &PagedDecodeOutcome,
) {
    record(pool, states, idx, |stats| stats.batched(outcome));
}

pub(super) enum LibraryPath {
    V1,
    V2,
    Unsupported,
    Empty,
    Slabs,
}

pub(super) fn library(
    pool: &PagedBlockPool,
    states: &[&PagedSequenceState],
    idx: usize,
    path: LibraryPath,
) {
    record(pool, states, idx, |stats| match path {
        LibraryPath::V1 => stats.v1 += 1,
        LibraryPath::V2 => stats.v2 += 1,
        LibraryPath::Unsupported => stats.unsupported_layout += 1,
        LibraryPath::Empty => stats.no_visible_tokens += 1,
        LibraryPath::Slabs if stats.allocated_slabs > 1 => stats.multi_slab += 1,
        LibraryPath::Slabs => stats.no_storage += 1,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::PagedKvLayout;

    #[test]
    fn final_decision_counts_once_and_preflight_is_separate() {
        let scope = PagedDecodeTrace::start("server");
        let layout = PagedKvLayout::uniform(2, 32, 8192).unwrap();
        let pool = PagedBlockPool::new(layout.clone());
        let mut state = PagedSequenceState::new(&layout);
        state.layers[1].window = Some(32);
        preflight("empty batch");
        batched(
            &pool,
            &[&state],
            0,
            &PagedDecodeOutcome::CascadeFailed("retry".into()),
        );
        batched(
            &pool,
            &[&state],
            1,
            &PagedDecodeOutcome::NotServable("port"),
        );
        batched(
            &pool,
            &[&state],
            1,
            &PagedDecodeOutcome::UnservableGeometry("layout".into()),
        );
        library(&pool, &[&state], 1, LibraryPath::V1);
        {
            let _nested = PagedDecodeTrace::start("direct");
            ACTIVE.with_borrow(|slot| assert!(slot.as_ref().unwrap().preflight.is_empty()));
            preflight("another request");
        }
        ACTIVE.with_borrow(|slot| {
            let report = slot.as_ref().unwrap();
            assert_eq!(report.full.v2, 1);
            assert_eq!(report.full.cascade_retry, 1);
            assert_eq!(report.full.cascade, 0);
            assert_eq!(report.sliding.v1, 1);
            assert_eq!(report.sliding.v2, 0);
            assert_eq!(report.sliding.unavailable_port, 1);
            assert_eq!(report.sliding.unsupported_layout, 1);
            assert_eq!(report.preflight.len(), 1);
            assert_eq!(report.preflight["empty batch"], 1);
        });
        drop(scope);
        ACTIVE.with_borrow(|slot| assert!(slot.is_none()));
    }

    #[test]
    fn first_spill_and_high_water_survive_rewind_and_pool_reuse() {
        let layout = PagedKvLayout::uniform(1, 32, 8192).unwrap();
        for planned in [1, 2] {
            let _scope = PagedDecodeTrace::start("direct");
            let mut pool = PagedBlockPool::new(layout.clone());
            pool.set_slab_blocks(planned).unwrap();
            let mut state = PagedSequenceState::new(&layout);
            let write = |pool: &mut PagedBlockPool, state: &mut PagedSequenceState, n| {
                let kv = crate::ffi::zeros(&[1, 2, n, 64], crate::dtype::FLOAT16);
                pool.write_prefill(state, 0, &kv, &kv).unwrap();
                record(pool, &[state], 0, |_| {});
            };
            write(&mut pool, &mut state, 32);
            ACTIVE.with_borrow(|slot| assert!(slot.as_ref().unwrap().full.first_spill.is_none()));
            write(&mut pool, &mut state, 1);
            pool.rewind_tokens(&mut state, 0, 1).unwrap();
            pool.release_sequence(&mut state).unwrap();
            write(&mut pool, &mut state, 4);
            ACTIVE.with_borrow(|slot| {
                let stats = &slot.as_ref().unwrap().full;
                assert_eq!(stats.live_rows, 4);
                assert_eq!(stats.peak_blocks, 2);
                assert_eq!(stats.planned_blocks, planned);
                assert_eq!(
                    stats.first_spill.as_ref().map(|s| s.live_rows),
                    (planned == 1).then_some(33)
                );
            });
        }
    }
}
