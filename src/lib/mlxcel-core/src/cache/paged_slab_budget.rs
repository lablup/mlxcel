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

//! Byte budget of planned pool slabs, and the demand the scheduler checks
//! against it (issue #4314).
//!
//! A startup plan gives every layer one slab. A layer that outgrows it appends
//! another whole slab, hundreds of MiB on a large model. The block budget does
//! not bound that: it counts blocks, and one appended slab holds many. So a
//! planned pool also holds the bytes of its slabs, written or not, to a budget
//! and refuses a slab that would pass it.
//!
//! A refusal inside a model forward is fatal, so it must be predictable. The
//! scheduler describes what a forward will write as a [`PagedBlockNeed`] and
//! asks [`PagedBlockPool::slab_rows_fit`] first. That check is never looser
//! than the one an append makes ([`PagedBlockPool::check_slab_append`]): it
//! uses the same slab arithmetic, and a block cost at least as high.

use std::collections::HashSet;
use std::ops::{Add, AddAssign, Deref};

use super::window::REWIND_RESERVE_BLOCKS;
use super::{PagedBlockPool, PagedLayerState, PagedSequenceState};

/// Pool demand of a write that has not run yet.
///
/// `blocks` is what the pool-wide block budget is charged. `rows` is the same
/// demand per layer, counting only blocks that need a slab row beyond those in
/// use; it stays empty for a pool without a slab budget, which leaves the
/// block count as the only limit.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PagedBlockNeed {
    /// Blocks summed over the layers.
    pub blocks: usize,
    rows: Vec<usize>,
}

impl PagedBlockNeed {
    /// Rows needed on `layer_idx`; `0` when the pool has no slab budget.
    #[must_use]
    pub fn rows(&self, layer_idx: usize) -> usize {
        self.rows.get(layer_idx).copied().unwrap_or(0)
    }

    /// The need of a write that takes `per_layer[i]` blocks on layer `i`.
    #[must_use]
    pub fn from_layers(per_layer: Vec<usize>) -> Self {
        Self {
            blocks: per_layer.iter().sum(),
            rows: per_layer,
        }
    }

    /// The per-layer rows alone, charging nothing to the block budget.
    #[must_use]
    pub fn rows_only(self) -> Self {
        Self { blocks: 0, ..self }
    }

    /// The larger of the two needs, layer by layer.
    #[must_use]
    pub fn at_least(mut self, other: Self) -> Self {
        self.blocks = self.blocks.max(other.blocks);
        if self.rows.len() < other.rows.len() {
            self.rows.resize(other.rows.len(), 0);
        }
        for (rows, least) in self.rows.iter_mut().zip(other.rows) {
            *rows = (*rows).max(least);
        }
        self
    }

    /// Whether the write needs a slab row on some layer.
    #[must_use]
    pub fn needs_rows(&self) -> bool {
        self.rows.iter().any(|&rows| rows > 0)
    }

    /// Whether the write takes nothing from the pool.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.blocks == 0 && !self.needs_rows()
    }
}

impl From<usize> for PagedBlockNeed {
    fn from(blocks: usize) -> Self {
        Self {
            blocks,
            rows: Vec::new(),
        }
    }
}

impl AddAssign<&PagedBlockNeed> for PagedBlockNeed {
    fn add_assign(&mut self, other: &PagedBlockNeed) {
        self.blocks = self.blocks.saturating_add(other.blocks);
        if self.rows.len() < other.rows.len() {
            self.rows.resize(other.rows.len(), 0);
        }
        for (rows, more) in self.rows.iter_mut().zip(&other.rows) {
            *rows = rows.saturating_add(*more);
        }
    }
}

impl Add for PagedBlockNeed {
    type Output = Self;

    fn add(mut self, other: Self) -> Self {
        self += &other;
        self
    }
}

impl std::iter::Sum for PagedBlockNeed {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), Add::add)
    }
}

/// Block costs and byte cap of a planned pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedSlabBudget {
    /// Bytes one block of each layer takes; `0` for a layer that never writes
    /// to the pool, whose slab is never allocated.
    pub layer_block_bytes: Vec<u64>,
    /// Most bytes the slabs of all layers may take together. The planned
    /// slabs themselves are always allowed.
    pub max_bytes: u64,
}

impl PagedBlockPool {
    /// Hold the planned slabs to a byte budget (issue #4314).
    ///
    /// Without one, a planned pool with a block budget counts every slab row
    /// as one block of that budget. Has no effect on unplanned slabs.
    ///
    /// # Errors
    ///
    /// `layer_block_bytes` does not have one entry per layer.
    pub fn set_slab_budget(&mut self, budget: Option<PagedSlabBudget>) -> Result<(), String> {
        if let Some(budget) = budget.as_ref()
            && budget.layer_block_bytes.len() != self.layout.num_layers
        {
            return Err(format!(
                "PagedBlockPool::set_slab_budget: got {} entries for {} layers",
                budget.layer_block_bytes.len(),
                self.layout.num_layers
            ));
        }
        self.slab_budget = budget;
        Ok(())
    }

    /// Bytes the slabs may take together (rows, when no byte budget was
    /// given), or `None` when nothing limits slab growth.
    pub(in crate::cache) fn slab_limit(&self) -> Option<u64> {
        if !self.planned_slabs {
            return None;
        }
        match self.slab_budget.as_ref() {
            Some(budget) => Some(budget.max_bytes),
            None => self.block_budget.map(|blocks| blocks as u64),
        }
    }

    /// Cost of one row of `layer_idx`, in the unit of [`Self::slab_limit`].
    fn planned_row_cost(&self, layer_idx: usize) -> u64 {
        match self.slab_budget.as_ref() {
            Some(budget) => budget
                .layer_block_bytes
                .get(layer_idx)
                .copied()
                .unwrap_or(0),
            None => 1,
        }
    }

    /// [`Self::planned_row_cost`], raised to what the layer's slabs really
    /// take when a checkpoint stores wider keys than the plan assumed.
    fn checked_row_cost(&self, layer_idx: usize) -> u64 {
        let planned = self.planned_row_cost(layer_idx);
        if self.slab_budget.is_none() || planned == 0 {
            return planned;
        }
        planned.max(self.real_block_bytes(layer_idx).unwrap_or(0) as u64)
    }

    /// Cost of all slabs once each layer has `slabs(layer)` of them. A layer
    /// that has none yet is charged its planned slab: its first write
    /// allocates it.
    fn slabs_cost(&self, slabs: impl Fn(usize) -> usize, cost: impl Fn(usize) -> u64) -> u64 {
        (0..self.layout.num_layers)
            .map(|layer| {
                cost(layer)
                    .saturating_mul(self.layer_slab_blocks(layer) as u64)
                    .saturating_mul(slabs(layer).max(1) as u64)
            })
            .fold(0, u64::saturating_add)
    }

    /// Refuse to bring `layer_idx` to `slabs` slabs when the budget cannot
    /// hold them. One slab, the planned one, is always allowed.
    pub(super) fn check_slab_append(&self, layer_idx: usize, slabs: usize) -> Result<(), String> {
        let Some(limit) = self.slab_limit().filter(|_| slabs > 1) else {
            return Ok(());
        };
        let allocated = |layer: usize| self.pool_k[layer].len();
        let cost = |layer| self.planned_row_cost(layer);
        let total = self.slabs_cost(
            |layer| {
                if layer == layer_idx {
                    slabs
                } else {
                    allocated(layer)
                }
            },
            cost,
        );
        if total <= limit {
            return Ok(());
        }
        let unit = if self.slab_budget.is_some() {
            "bytes"
        } else {
            "rows"
        };
        Err(format!(
            "PagedBlockPool: block budget exhausted (layer {layer_idx} outgrew its planned \
             {}-block slab; {} more slab(s) would take the planned and appended slabs to \
             {total} {unit}, past the {limit} budgeted)",
            self.layer_slab_blocks(layer_idx),
            slabs - allocated(layer_idx).min(slabs),
        ))
    }

    /// Blocks of `layer_idx` some sequence or cache entry holds. Each has a
    /// slab row or gets one at its first write.
    pub(super) fn live_layer_blocks(&self, layer_idx: usize) -> usize {
        self.minted_blocks[layer_idx].saturating_sub(self.free_lists[layer_idx].len())
    }

    /// Whether the slabs can hold `need` on top of the live blocks, appending
    /// within the budget where a layer outgrows its slab.
    ///
    /// After `true`, a write that stays within `need` is not refused a slab.
    /// Always `true` without a slab budget.
    #[must_use]
    pub fn slab_rows_fit(&self, need: &PagedBlockNeed) -> bool {
        self.slab_rows_fit_over(need, |layer| self.live_layer_blocks(layer))
    }

    /// Whether the slabs could hold `need` with no block live. `false` means
    /// that no amount of waiting or reclaim makes room: appended slabs are
    /// never freed, so what other layers already took stays taken.
    #[must_use]
    pub fn slab_rows_can_ever_fit(&self, need: &PagedBlockNeed) -> bool {
        self.slab_rows_fit_over(need, |_| 0)
    }

    fn slab_rows_fit_over(&self, need: &PagedBlockNeed, live: impl Fn(usize) -> usize) -> bool {
        let Some(limit) = self.slab_limit().filter(|_| !need.rows.is_empty()) else {
            return true;
        };
        let have = |layer: usize| self.pool_k[layer].len().max(1);
        let want = |layer: usize| {
            if self.planned_row_cost(layer) == 0 {
                return have(layer);
            }
            live(layer)
                .saturating_add(need.rows(layer))
                .div_ceil(self.layer_slab_blocks(layer))
                .max(have(layer))
        };
        let appends = |layer: usize| need.rows(layer) > 0 && want(layer) > have(layer);
        if !(0..self.layout.num_layers).any(appends) {
            return true;
        }
        // An append is charged next to every layer's slabs, those included
        // that live blocks without a row yet (a handoff import's) will take.
        self.slabs_cost(want, |layer| self.checked_row_cost(layer)) <= limit
    }

    /// Whether `need` would fit if nothing but `states` held blocks and their
    /// sliding windows kept no history: whether evicting cached prefixes for
    /// it can succeed. The block budget still counts the history, because a
    /// reclaim releases it only when slab rows are short.
    #[must_use]
    pub fn need_fits_beside<'a>(
        &self,
        states: impl IntoIterator<Item = impl Deref<Target = PagedSequenceState> + 'a>,
        need: &PagedBlockNeed,
    ) -> bool {
        let num_layers = self.layout.num_layers;
        let mut held = vec![HashSet::new(); num_layers];
        let mut history = vec![HashSet::new(); num_layers];
        for state in states {
            for (layer_idx, layer) in state.layers.iter().enumerate().take(num_layers) {
                let passed = self.passed_window_blocks(layer);
                let retired = layer.retired.iter().map(|(_, block)| *block);
                let mut old: Vec<_> = retired
                    .chain(layer.block_ids[..passed].iter().copied())
                    .collect();
                let kept = old.split_off(old.len().saturating_sub(REWIND_RESERVE_BLOCKS));
                history[layer_idx].extend(old);
                held[layer_idx].extend(kept);
                held[layer_idx].extend(layer.block_ids[passed..].iter().copied());
            }
        }
        let with_history = |layer: usize| held[layer].union(&history[layer]).count();
        self.free_block_budget_over(with_history)
            .is_none_or(|free| free >= need.blocks)
            && self.slab_rows_fit_over(need, |layer| held[layer].len())
    }

    /// What appending `token_count` tokens to every layer of `state` in one
    /// forward takes: [`Self::blocks_to_append`] plus the per-layer rows.
    #[must_use]
    pub fn need_to_append(&self, state: &PagedSequenceState, token_count: usize) -> PagedBlockNeed {
        PagedBlockNeed {
            blocks: self.blocks_to_append(state, token_count),
            rows: self.layer_rows(state, |layer| self.rows_to_append(layer, token_count)),
        }
    }

    /// What growing every layer of `state` to `total_len` positions takes
    /// when no forward writes more than `max_piece` of them.
    ///
    /// A sliding layer is charged the most it holds at once, its window and
    /// one piece, because the blocks behind the window can be released
    /// between forwards ([`Self::release_window_history`]). With `max_piece`
    /// at `total_len` or above this is the need of a single forward.
    #[must_use]
    pub fn need_to_reach(
        &self,
        state: &PagedSequenceState,
        total_len: usize,
        max_piece: usize,
    ) -> PagedBlockNeed {
        self.need_in_pieces(
            state,
            |layer| total_len.saturating_sub(layer.len),
            max_piece,
        )
    }

    /// [`Self::need_to_reach`] for `token_count` more tokens on every layer.
    #[must_use]
    pub fn need_to_append_in_pieces(
        &self,
        state: &PagedSequenceState,
        token_count: usize,
        max_piece: usize,
    ) -> PagedBlockNeed {
        self.need_in_pieces(state, |_| token_count, max_piece)
    }

    fn need_in_pieces(
        &self,
        state: &PagedSequenceState,
        remaining: impl Fn(&PagedLayerState) -> usize,
        max_piece: usize,
    ) -> PagedBlockNeed {
        PagedBlockNeed {
            blocks: state
                .layers
                .iter()
                .map(|layer| self.layer_blocks_to_append(layer, remaining(layer)))
                .sum(),
            rows: self.layer_rows(state, |layer| {
                let remaining = remaining(layer);
                let fresh = self.layer_blocks_to_append(layer, remaining);
                match self.window_peak_blocks(layer, max_piece.min(remaining)) {
                    Some(peak) => fresh.min(peak.saturating_sub(self.exclusive_blocks(layer))),
                    None => fresh,
                }
            }),
        }
    }

    /// [`Self::need_to_reach`] for a sequence shaped like `state` that holds
    /// nothing yet: the most the request takes once every cached prefix is
    /// given back.
    #[must_use]
    pub fn cold_need_to_reach(
        &self,
        state: &PagedSequenceState,
        total_len: usize,
        max_piece: usize,
    ) -> PagedBlockNeed {
        let layers = state.layers.iter().map(|layer| PagedLayerState {
            window: layer.window,
            ..PagedLayerState::default()
        });
        let cold = PagedSequenceState {
            block_size: state.block_size,
            layers: layers.collect(),
        };
        self.need_to_reach(&cold, total_len, max_piece)
    }

    fn layer_rows(
        &self,
        state: &PagedSequenceState,
        rows: impl Fn(&PagedLayerState) -> usize,
    ) -> Vec<usize> {
        if self.slab_limit().is_none() {
            return Vec::new();
        }
        state.layers.iter().map(rows).collect()
    }

    /// Rows one append of `token_count` tokens adds to `layer`, net of the
    /// blocks the settle before it releases.
    fn rows_to_append(&self, layer: &PagedLayerState, token_count: usize) -> usize {
        let fresh = self.layer_blocks_to_append(layer, token_count);
        if fresh == 0 || self.retain_retired {
            return fresh;
        }
        // `settle_window_before_append` retires the blocks before the new
        // window start and releases all but the newest retired ones. A shared
        // block keeps its row.
        let retire = self.passed_window_blocks(layer);
        if retire == 0 {
            return fresh;
        }
        let released = (layer.retired.len() + retire).saturating_sub(REWIND_RESERVE_BLOCKS);
        let exclusive = layer
            .retired
            .iter()
            .map(|(_, block)| *block)
            .chain(layer.block_ids[..retire].iter().copied())
            .take(released)
            .filter(|block| self.refcount(*block) == 1)
            .count();
        fresh.saturating_sub(exclusive)
    }

    /// Live blocks at the head of `layer` that the settle before its next
    /// append retires.
    fn passed_window_blocks(&self, layer: &PagedLayerState) -> usize {
        let Some(window) = layer.window.filter(|_| !self.swa_full) else {
            return 0;
        };
        let start = layer
            .logical_start
            .max(layer.len.saturating_sub(window.saturating_sub(1)));
        (start / self.layout.block_size.max(1))
            .saturating_sub(layer.block_base)
            .min(layer.block_ids.len())
    }

    /// Most blocks a sliding layer holds while it appends `piece` tokens: the
    /// window, a block straddled at each end, the rewind reserve and the
    /// piece. `None` for a layer that keeps every block.
    fn window_peak_blocks(&self, layer: &PagedLayerState, piece: usize) -> Option<usize> {
        let window = layer.window.filter(|_| !self.swa_full)?;
        let block_size = self.layout.block_size.max(1);
        Some(window.div_ceil(block_size) + piece.div_ceil(block_size) + 2 + REWIND_RESERVE_BLOCKS)
    }

    /// Blocks of `layer` no other sequence or cache entry holds.
    fn exclusive_blocks(&self, layer: &PagedLayerState) -> usize {
        layer
            .retired
            .iter()
            .map(|(_, block)| *block)
            .chain(layer.block_ids.iter().copied())
            .filter(|block| self.refcount(*block) == 1)
            .count()
    }

    /// Release the blocks of `state` its sliding windows have passed, as if
    /// retention were off. They are kept only for prompt-cache donation, so
    /// this costs a later cache hit and nothing else. Returns the number of
    /// blocks this sequence let go of.
    ///
    /// Call it between forwards, where the next append would settle the
    /// windows at the same position.
    pub fn release_window_history(
        &mut self,
        state: &mut PagedSequenceState,
    ) -> Result<usize, String> {
        let mut released = 0;
        for layer in state.layers.iter_mut().filter(|l| l.window.is_some()) {
            let held = layer.retired.len() + layer.block_ids.len();
            self.settle_window_before_append(layer)?;
            let excess = layer.retired.len().saturating_sub(REWIND_RESERVE_BLOCKS);
            for (_, block) in layer.retired.drain(..excess).collect::<Vec<_>>() {
                self.release_block(block)?;
            }
            released += held - layer.retired.len() - layer.block_ids.len();
        }
        if released > 0 {
            self.bump_block_epoch();
        }
        Ok(released)
    }

    /// Slabs appended past the planned one, over all layers, and their bytes
    /// (issue #4314). Zero for unplanned slabs, which grow by design.
    pub(super) fn appended_slabs(&self) -> (usize, usize) {
        if !self.planned_slabs {
            return (0, 0);
        }
        (0..self.layout.num_layers).fold((0, 0), |(slabs, bytes), layer| {
            let extra = self.pool_k[layer].len().saturating_sub(1);
            let slab = self.layer_slab_blocks(layer) * self.real_block_bytes(layer).unwrap_or(0);
            (slabs + extra, bytes + extra * slab)
        })
    }
}

#[cfg(test)]
#[path = "paged_slab_budget_tests.rs"]
mod tests;
