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

use std::collections::HashMap;

use cxx::UniquePtr;

use crate::ffi;
use crate::ffi::MlxArray;

use super::KVCacheMode;

/// Opaque identifier for one physical paged-KV block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PagedBlockId(u64);

/// Hasher for maps keyed by [`PagedBlockId`]: one multiply by the 64-bit
/// golden ratio, whose high bits (the ones `HashMap` buckets and tags by) mix
/// every bit of the sequential ids. Releasing a finished Gemma 4 31B sequence
/// touches about 2500 blocks, and with SipHash that cost 0.2 ms a sequence on
/// the scheduler thread, 13 ms when 64 rows finished on one step (Gemma 4
/// sm_100 report, Step 99).
#[derive(Default, Clone, Copy)]
pub(crate) struct BlockIdHasher(u64);

impl std::hash::Hasher for BlockIdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

/// A `HashMap` keyed by block id, hashed with [`BlockIdHasher`].
pub(crate) type BlockIdMap<V> =
    HashMap<PagedBlockId, V, std::hash::BuildHasherDefault<BlockIdHasher>>;

impl PagedBlockId {
    pub fn from_raw(id: u64) -> Self {
        Self(id)
    }

    pub fn as_u64(self) -> u64 {
        self.0
    }
}

impl std::fmt::Display for PagedBlockId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "block-{}", self.0)
    }
}

/// Static paged-KV layout shared by every sequence in one cache pool.
///
/// The layout doubles as a contract between the scheduler and the underlying
/// [`PagedBlockPool`]: it carries the per-block byte budget for the FP16/INT8
/// main K and V buffers (`bytes_per_block`) and, when the cache mode is one of
/// the Turbo4 variants, the per-block byte budget for the packed sidecars
/// (`turbo_sidecar_bytes_per_block`). The dense `KVCache::nbytes` accounting
/// in turbo modes always reflects packed storage; see B10.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedKvLayout {
    pub num_layers: usize,
    pub block_size: usize,
    pub bytes_per_block: Vec<usize>,
    /// Cache mode under which this layout was built. Controls per-page sidecar
    /// allocation and accounting in `PagedBlockPool`.
    ///
    /// `KVCacheMode::Fp16` and `KVCacheMode::Int8` keep the historical
    /// behavior (no sidecars, `bytes_per_block` only).
    pub cache_mode: KVCacheMode,
    /// Optional per-layer sidecar byte budget. Populated only when
    /// `cache_mode` is one of the Turbo4 variants. Used by `nbytes` accounting
    /// so paged Turbo4 caches reflect packed storage instead of FP16.
    pub turbo_sidecar_bytes_per_block: Vec<usize>,
}

impl PagedKvLayout {
    pub fn new(block_size: usize, bytes_per_block: Vec<usize>) -> Result<Self, String> {
        Self::new_with_mode(block_size, bytes_per_block, KVCacheMode::Fp16, Vec::new())
    }

    /// Construct a paged-KV layout with an explicit cache mode and optional
    /// per-layer sidecar byte budget.
    ///
    /// `turbo_sidecar_bytes_per_block` is required (length == bytes_per_block.len())
    /// when `cache_mode` is one of the Turbo4 variants and forbidden otherwise.
    pub fn new_with_mode(
        block_size: usize,
        bytes_per_block: Vec<usize>,
        cache_mode: KVCacheMode,
        turbo_sidecar_bytes_per_block: Vec<usize>,
    ) -> Result<Self, String> {
        if block_size == 0 {
            return Err("PagedKvLayout: block_size must be > 0".to_string());
        }
        if bytes_per_block.is_empty() {
            return Err("PagedKvLayout: bytes_per_block must not be empty".to_string());
        }
        if let Some((layer_idx, bytes)) = bytes_per_block
            .iter()
            .copied()
            .enumerate()
            .find(|(_, bytes)| *bytes == 0 || *bytes % block_size != 0)
        {
            return Err(format!(
                "PagedKvLayout: layer {layer_idx} bytes_per_block ({bytes}) must be a positive multiple of block_size ({block_size})"
            ));
        }

        let turbo = matches!(
            cache_mode,
            KVCacheMode::Turbo4Asym | KVCacheMode::Turbo4 | KVCacheMode::Turbo4Delegated
        );
        if turbo {
            if turbo_sidecar_bytes_per_block.len() != bytes_per_block.len() {
                return Err(format!(
                    "PagedKvLayout: turbo_sidecar_bytes_per_block length {} must match bytes_per_block length {} for cache_mode {:?}",
                    turbo_sidecar_bytes_per_block.len(),
                    bytes_per_block.len(),
                    cache_mode
                ));
            }
            if let Some((layer_idx, bytes)) = turbo_sidecar_bytes_per_block
                .iter()
                .copied()
                .enumerate()
                .find(|(_, bytes)| *bytes != 0 && *bytes % block_size != 0)
            {
                return Err(format!(
                    "PagedKvLayout: layer {layer_idx} turbo_sidecar_bytes_per_block ({bytes}) must be a multiple of block_size ({block_size})"
                ));
            }
        } else if !turbo_sidecar_bytes_per_block.is_empty() {
            return Err(format!(
                "PagedKvLayout: turbo_sidecar_bytes_per_block must be empty for cache_mode {cache_mode:?}"
            ));
        }

        Ok(Self {
            num_layers: bytes_per_block.len(),
            block_size,
            bytes_per_block,
            cache_mode,
            turbo_sidecar_bytes_per_block,
        })
    }

    pub fn uniform(
        num_layers: usize,
        block_size: usize,
        bytes_per_block: usize,
    ) -> Result<Self, String> {
        if num_layers == 0 {
            return Err("PagedKvLayout: num_layers must be > 0".to_string());
        }
        Self::new(block_size, vec![bytes_per_block; num_layers])
    }

    /// Build a Turbo4-aware uniform layout. `sidecar_bytes_per_block` is
    /// applied to every layer; pass `0` for layers that should not allocate
    /// per-page sidecars.
    pub fn uniform_with_mode(
        num_layers: usize,
        block_size: usize,
        bytes_per_block: usize,
        cache_mode: KVCacheMode,
        sidecar_bytes_per_block: usize,
    ) -> Result<Self, String> {
        if num_layers == 0 {
            return Err("PagedKvLayout: num_layers must be > 0".to_string());
        }
        let turbo = matches!(
            cache_mode,
            KVCacheMode::Turbo4Asym | KVCacheMode::Turbo4 | KVCacheMode::Turbo4Delegated
        );
        let sidecar = if turbo {
            vec![sidecar_bytes_per_block; num_layers]
        } else {
            Vec::new()
        };
        Self::new_with_mode(
            block_size,
            vec![bytes_per_block; num_layers],
            cache_mode,
            sidecar,
        )
    }

    pub fn bytes_per_token(&self, layer_idx: usize) -> Option<usize> {
        self.bytes_per_block
            .get(layer_idx)
            .map(|bytes| bytes / self.block_size)
    }

    pub fn bytes_per_block_for_layer(&self, layer_idx: usize) -> Option<usize> {
        self.bytes_per_block.get(layer_idx).copied()
    }

    /// Per-layer Turbo4 sidecar byte budget. Returns `0` for `Fp16`/`Int8`
    /// modes or for layers that did not opt into sidecar storage.
    pub fn turbo_sidecar_bytes_per_block_for_layer(&self, layer_idx: usize) -> usize {
        self.turbo_sidecar_bytes_per_block
            .get(layer_idx)
            .copied()
            .unwrap_or(0)
    }

    /// Whether the underlying cache mode requires per-page Turbo4 sidecar
    /// buffers.
    pub fn is_turbo_mode(&self) -> bool {
        matches!(
            self.cache_mode,
            KVCacheMode::Turbo4Asym | KVCacheMode::Turbo4 | KVCacheMode::Turbo4Delegated
        )
    }
}

/// Per-layer logical-to-physical mapping for paged KV storage.
///
/// `block_ids[i]` holds absolute positions `[(block_base + i) * block_size,
/// (block_base + i + 1) * block_size)`. A full-attention layer keeps
/// `block_base == 0`. A window-bounded sliding layer (`window: Some`, issue
/// #3256) drops head blocks once `logical_start` passes them: each one moves
/// to `retired` (pinned, for the prompt cache) or back to the pool, and
/// `block_base` advances. Index the table through [`Self::block_at`] and
/// [`Self::end_block`], never with `abs / block_size` directly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedLayerState {
    pub block_ids: Vec<PagedBlockId>,
    pub len: usize,
    pub logical_start: usize,
    /// Absolute block index of `block_ids[0]`.
    pub block_base: usize,
    /// The sliding window of a window-bounded layer, `None` for full
    /// attention. Set at allocation; the pool advances `logical_start` before
    /// every append so the step sees at most `window - 1` earlier keys.
    pub window: Option<usize>,
    /// Blocks that left the window and are still pinned by this sequence,
    /// as `(absolute block index, id)` in ascending block order. Kept for
    /// prompt-cache donation, or as the rewind reserve when retention is off.
    pub retired: Vec<(usize, PagedBlockId)>,
    /// Prefix lengths a later request is expected to reuse (the history
    /// boundary and the system-prompt root). Retired blocks covering
    /// `[anchor - window, anchor)` are evicted last (issue #3256).
    pub anchors: Vec<usize>,
}

impl PagedLayerState {
    pub fn new() -> Self {
        Self {
            block_ids: Vec::new(),
            len: 0,
            logical_start: 0,
            block_base: 0,
            window: None,
            retired: Vec::new(),
            anchors: Vec::new(),
        }
    }

    /// A fresh window-bounded sliding layer (issue #3256).
    pub fn sliding(window: usize) -> Self {
        Self {
            window: Some(window.max(1)),
            ..Self::new()
        }
    }

    /// The block holding absolute block index `abs_block`, `None` when it is
    /// before `block_base` (retired) or past the table.
    #[inline]
    pub fn block_at(&self, abs_block: usize) -> Option<PagedBlockId> {
        abs_block
            .checked_sub(self.block_base)
            .and_then(|i| self.block_ids.get(i).copied())
    }

    /// Absolute block index one past the last live block.
    #[inline]
    pub fn end_block(&self) -> usize {
        self.block_base + self.block_ids.len()
    }

    /// Retired blocks this layer still pins.
    pub fn retired_blocks(&self) -> usize {
        self.retired.len()
    }

    pub fn visible_len(&self) -> usize {
        self.len.saturating_sub(self.logical_start)
    }

    pub fn reserved_blocks(&self) -> usize {
        self.block_ids.len()
    }

    pub fn reserved_bytes(&self, layout: &PagedKvLayout, layer_idx: usize) -> usize {
        let main = self.reserved_blocks()
            * layout
                .bytes_per_block_for_layer(layer_idx)
                .unwrap_or_default();
        let sidecar =
            self.reserved_blocks() * layout.turbo_sidecar_bytes_per_block_for_layer(layer_idx);
        main + sidecar
    }

    pub fn used_bytes(&self, layout: &PagedKvLayout, layer_idx: usize) -> usize {
        let main = self.visible_len() * layout.bytes_per_token(layer_idx).unwrap_or_default();
        // Sidecar bytes are charged per allocated block, not per token, since
        // the packed buffer is allocated whole-block at write time.
        let sidecar_bytes_per_block = layout.turbo_sidecar_bytes_per_block_for_layer(layer_idx);
        let sidecar = if sidecar_bytes_per_block > 0 {
            // Pages that wholly contain visible tokens carry their full
            // sidecar; the partially-filled tail page also carries its full
            // sidecar because it is allocated up-front.
            self.visible_len().div_ceil(layout.block_size) * sidecar_bytes_per_block
        } else {
            0
        };
        main + sidecar
    }
}

#[path = "paged_trace.rs"]
pub(super) mod trace;

#[path = "paged_window.rs"]
pub(super) mod window;
pub use window::REWIND_RESERVE_BLOCKS;

#[path = "paged_slab_budget.rs"]
mod slab_budget;
pub use slab_budget::{PagedBlockNeed, PagedSlabBudget};

#[path = "paged_batch_write.rs"]
mod batch_write;
pub(super) use batch_write::hip_decode_scatter_enabled;

#[path = "paged_prefill_rows.rs"]
mod prefill_rows;

#[path = "paged_block_runs.rs"]
mod block_runs;

#[path = "paged_fp8.rs"]
pub(super) mod paged_fp8;
pub use paged_fp8::{PagedKvDtype, PagedKvScale, validate_paged_kv_scales};

impl Default for PagedLayerState {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-sequence paged cache state spanning all transformer layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedSequenceState {
    pub block_size: usize,
    pub layers: Vec<PagedLayerState>,
}

impl PagedSequenceState {
    pub fn new(layout: &PagedKvLayout) -> Self {
        Self {
            block_size: layout.block_size,
            layers: vec![PagedLayerState::default(); layout.num_layers],
        }
    }

    pub fn layer(&self, layer_idx: usize) -> Option<&PagedLayerState> {
        self.layers.get(layer_idx)
    }

    pub fn layer_mut(&mut self, layer_idx: usize) -> Option<&mut PagedLayerState> {
        self.layers.get_mut(layer_idx)
    }

    pub fn reserved_blocks(&self) -> usize {
        self.layers
            .iter()
            .map(PagedLayerState::reserved_blocks)
            .sum()
    }

    /// Retired sliding blocks every layer still pins (issue #3256).
    pub fn retired_blocks(&self) -> usize {
        self.layers
            .iter()
            .map(PagedLayerState::retired_blocks)
            .sum()
    }

    pub fn reserved_bytes(&self, layout: &PagedKvLayout) -> usize {
        self.layers
            .iter()
            .enumerate()
            .map(|(layer_idx, layer)| layer.reserved_bytes(layout, layer_idx))
            .sum()
    }

    pub fn used_bytes(&self, layout: &PagedKvLayout) -> usize {
        self.layers
            .iter()
            .enumerate()
            .map(|(layer_idx, layer)| layer.used_bytes(layout, layer_idx))
            .sum()
    }
}

/// Book-keeping for a single physical block owned by [`PagedBlockPool`].
///
/// `refcount` counts every live logical reference to the block: each
/// `PagedSequenceState::block_ids` entry and each detached cache handle that
/// retains the block contributes `1`. A block is considered free when
/// `refcount == 0` and is not eligible for recycling as long as `refcount > 0`.
///
/// `in_use` is retained as a derived mirror of `refcount > 0` so the existing
/// `stats` and internal debug assertions stay backwards compatible with call
/// sites that inspected the flag directly before refcounts were introduced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PagedBlockRecord {
    layer_idx: usize,
    refcount: u32,
}

impl PagedBlockRecord {
    fn new(layer_idx: usize) -> Self {
        Self {
            layer_idx,
            refcount: 1,
        }
    }

    fn is_in_use(&self) -> bool {
        self.refcount > 0
    }
}

/// Aggregated allocator/storage counters for paged KV state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PagedCacheStats {
    pub allocated_blocks: usize,
    pub live_blocks: usize,
    pub free_blocks: usize,
    pub bytes_reserved: usize,
    pub bytes_in_use: usize,
    /// Slabs appended past the startup plan's one per layer (issue #4314).
    pub appended_slabs: usize,
    /// Bytes of `appended_slabs`, which `bytes_reserved` includes.
    pub appended_slab_bytes: usize,
}

/// Per-page Turbo4 sidecar storage. Each field is keyed by [`PagedBlockId`]
/// and lazily populated when a sequence using a Turbo4 cache mode allocates
/// the page. Pages allocated for `Fp16`/`Int8` sequences leave every entry
/// `None`, preserving bit-identical accounting for the legacy paths.
///
/// The fields mirror the dense [`super::detach::DetachedKVCache`] sidecar
/// surface so a sequence can round-trip through detach/adopt without losing
/// any quantization state.
#[derive(Default)]
pub(crate) struct PagedTurboPageSidecars {
    pub v_packed: HashMap<PagedBlockId, UniquePtr<MlxArray>>,
    pub v_norms: HashMap<PagedBlockId, UniquePtr<MlxArray>>,
    pub k_packed: HashMap<PagedBlockId, UniquePtr<MlxArray>>,
    pub k_norms: HashMap<PagedBlockId, UniquePtr<MlxArray>>,
    pub cold_keys: HashMap<PagedBlockId, UniquePtr<MlxArray>>,
}

impl std::fmt::Debug for PagedTurboPageSidecars {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PagedTurboPageSidecars")
            .field("v_packed_pages", &self.v_packed.len())
            .field("v_norms_pages", &self.v_norms.len())
            .field("k_packed_pages", &self.k_packed.len())
            .field("k_norms_pages", &self.k_norms.len())
            .field("cold_keys_pages", &self.cold_keys.len())
            .finish()
    }
}

impl PagedTurboPageSidecars {
    /// Total bytes of every MLX sidecar tensor currently held.
    pub fn nbytes(&self) -> usize {
        let sum_map = |m: &HashMap<PagedBlockId, UniquePtr<MlxArray>>| -> usize {
            m.values().map(|a| ffi::array_nbytes(a)).sum()
        };
        sum_map(&self.v_packed)
            + sum_map(&self.v_norms)
            + sum_map(&self.k_packed)
            + sum_map(&self.k_norms)
            + sum_map(&self.cold_keys)
    }

    /// Drop all sidecar tensors for a specific block id.
    pub fn forget(&mut self, block_id: PagedBlockId) {
        // Outside the Turbo4 modes every map is empty; skip the five hashes.
        if self.v_packed.is_empty()
            && self.v_norms.is_empty()
            && self.k_packed.is_empty()
            && self.k_norms.is_empty()
            && self.cold_keys.is_empty()
        {
            return;
        }
        self.v_packed.remove(&block_id);
        self.v_norms.remove(&block_id);
        self.k_packed.remove(&block_id);
        self.k_norms.remove(&block_id);
        self.cold_keys.remove(&block_id);
    }
}

/// Inferred per-layer geometry of a physical main-K/V pool tensor.
///
/// `PagedKvLayout` only carries the per-block byte budget; the head count,
/// head dim, and element dtype are not known until the first block is written.
/// They are captured here on the first [`PagedBlockPool::write_block`] for the
/// layer and then validated against on every subsequent write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PagedPoolMeta {
    n_kv_heads: i32,
    head_dim: i32,
    /// MLX dtype code of the stored K/V (e.g. `dtype::FLOAT16`, `dtype::INT8`).
    dtype: i32,
    /// Number of physical block rows the current pool tensor can hold along
    /// axis 0. Grown in chunks as new rows are assigned.
    capacity_blocks: usize,
}

/// Physical block allocator shared across every active paged sequence.
///
/// The pool can own the physical main K and V tensors (layout A from
/// ADR 0001: each block occupies `[block_size, n_kv_heads, head_dim]` and a
/// layer's pool tensor is `[capacity_blocks, block_size, n_kv_heads, head_dim]`,
/// separate tensors for K and V per layer). Storage is lazily allocated on the
/// first [`PagedBlockPool::write_block`] for a layer, so an `Fp16`/`Int8`
/// sequence that never writes (the current live flow, where dense
/// [`super::KVCache`] placeholders still carry live K/V) adds zero tensor or
/// row overhead. Removal of the dense placeholders from the live flow lands
/// with the decode-read (#119) / prefill-write (#120) reader/writer switch;
/// until then the pool storage added here is exercised only by unit tests.
///
/// In Turbo4 modes the pool also owns per-page sidecar MLX arrays (`v_packed`,
/// `v_norms`, optionally `k_packed`, `k_norms`, `cold_keys`) so packed
/// quantization state survives across detach/adopt round-trips and
/// prefix-cache handoffs. INT8 quantization scales stay in the dense
/// `DetachedKVCache` path; only the INT8 main K/V int-typed array flows
/// through the pool.
pub struct PagedBlockPool {
    layout: PagedKvLayout,
    next_block_id: u64,
    blocks: BlockIdMap<PagedBlockRecord>,
    free_lists: Vec<Vec<PagedBlockId>>,
    /// Per-page Turbo4 sidecar tensors, keyed by `PagedBlockId`. Empty for
    /// `Fp16`/`Int8` cache modes; populated by Turbo4 sequences via
    /// [`PagedBlockPool::install_turbo_sidecar`].
    turbo_sidecars: PagedTurboPageSidecars,
    /// Per-layer physical K storage as a list of fixed-size slab tensors
    /// (layout A; each slab is `[POOL_SLAB_BLOCKS, block_size, n_kv_heads,
    /// head_dim]`). Empty until the first write to that layer lazily
    /// allocates it. Growth APPENDS a slab; existing slabs are never
    /// reallocated or copied (#235), so the allocator high-water tracks the
    /// live capacity instead of accumulating a ladder of freed slabs.
    pool_k: Vec<Vec<UniquePtr<MlxArray>>>,
    /// Per-layer physical V slab list. Same shape discipline as `pool_k`.
    pool_v: Vec<Vec<UniquePtr<MlxArray>>>,
    /// Per-layer inferred geometry/capacity of the pool slabs. `None` until
    /// first write. `capacity_blocks` is always `slab_count *
    /// POOL_SLAB_BLOCKS`.
    pool_meta: Vec<Option<PagedPoolMeta>>,
    /// Per-layer `block_id -> physical row` map keeping the pool tensors
    /// compact. Global `PagedBlockId`s remain unique across layers; rows are
    /// layer-local and assigned lazily on first write to a block.
    block_rows: Vec<BlockIdMap<usize>>,
    /// Per-layer free row list. A row is pushed here when its block hits
    /// refcount 0 and is reused by the next first-write to a fresh block.
    free_rows: Vec<Vec<usize>>,
    /// Per-layer monotonic next-row cursor for rows never yet handed out.
    next_row: Vec<usize>,
    /// Device copies of the most recent cohort prefill write pairs, reused
    /// while the next layer writes the same rows (see
    /// `PagedBlockPool::write_prefill_rows`).
    prefill_pairs_cache: Vec<(Vec<i32>, cxx::UniquePtr<MlxArray>)>,
    /// Optional cap on the total number of distinct physical blocks the pool
    /// may allocate (summed across all layers). `None` = unbounded (the pool
    /// lazily grows on demand, the historical behaviour). When `Some(max)`,
    /// [`PagedBlockPool::acquire_block`] refuses to mint a NEW block once
    /// `blocks.len() >= max` (reusing a freed block is always allowed, since it
    /// adds no memory). This is the global KV block budget #122 admits and
    /// evicts against; the scheduler sets it from the configured / estimated KV
    /// byte budget divided by the per-block byte size.
    block_budget: Option<usize>,
    /// Number of growth episodes (an [`Self::ensure_layer_capacity`] call
    /// that appended at least one slab) since construction. With chunked
    /// slabs (#235) growth never copies; the counter remains so tests can pin
    /// "presize allocates once, incremental growth appends once" and
    /// observability can surface growth churn.
    grow_events: u64,
    /// Monotonic counter bumped by every mutation that can move a block: which
    /// blocks a sequence holds, and which physical row a block occupies. It is
    /// the invalidation signal for [`Self::decode_v2_cache`] (issue #899); see
    /// [`crate::paged_v2::plan_cache`] for the reuse argument it underwrites.
    ///
    /// Deliberately **not** bumped by a plain token append that fits in the
    /// current block, because that is the decode hot path and it changes no
    /// page list.
    block_epoch: u64,
    /// Cached CSR page tables (per layer) and chunk plan for the active decode
    /// batch (issue #899). Purely derived state: dropping it is always safe and
    /// only costs a rebuild.
    decode_v2_cache: crate::paged_v2::PagedDecodeV2Cache,
    /// Physical block rows per pool slab tensor (issue #899).
    ///
    /// Defaults to [`POOL_SLAB_BLOCKS`], which is byte-for-byte the pre-#899
    /// behaviour. The fused decode kernels read **one contiguous pool buffer
    /// per side**, so they can only serve a layer whose rows all live in the
    /// first slab; with the 32-row default that caps the fused path at 1024
    /// tokens across the whole batch at `block_size` 32, which is below every
    /// context the production dispatch would choose it for. Raising this to the
    /// working set the server was configured for is what makes the fused path
    /// reachable in production. See [`Self::set_slab_blocks`].
    ///
    /// Since issue #3664 this is per layer: a sliding-window layer only ever
    /// holds its window, so its slab is sized for that instead of for the
    /// full context. [`Self::set_slab_blocks`] sets every layer to one value;
    /// [`Self::set_layer_slab_blocks`] sets them individually.
    layer_slab_blocks: Vec<usize>,
    /// Whether the slab sizes came from a startup memory plan
    /// ([`Self::set_layer_slab_blocks`]). A planned layer that still has to
    /// append a second slab is a planning miss and is logged once per layer.
    planned_slabs: bool,
    /// Byte budget of the planned slabs ([`Self::set_slab_budget`], issue
    /// #4314). `None` holds the slab rows to `block_budget` instead.
    slab_budget: Option<PagedSlabBudget>,
    /// Per-layer count of the entries of `blocks`, live and free.
    minted_blocks: Vec<usize>,
    /// Per-layer "planning miss already logged" latch for `planned_slabs`.
    slab_miss_logged: Vec<bool>,
    /// Whether blocks leaving a sliding window stay pinned on their sequence
    /// (in `PagedLayerState::retired`) for prompt-cache donation (#3256).
    /// Off: only the rewind reserve is kept and older ones are released.
    retain_retired: bool,
    /// Most retired blocks one sliding layer keeps while retention is on;
    /// past it the oldest unanchored ones go back to the pool.
    retired_cap_blocks: usize,
    /// Opt-in full-size SWA retention (`--swa-full`, issue #3257): when true,
    /// sliding layers advance `logical_start` as usual so attention numerics
    /// stay windowed, but never move head blocks to `retired` or release them
    /// while the sequence is live.
    swa_full: bool,
    /// Storage dtype of the main K/V slabs (issue #3666). Set before the
    /// first write through [`Self::set_kv_dtype`].
    pub(super) kv_dtype: paged_fp8::PagedKvDtype,
    /// Per-layer dequantization scales of an FP8 pool (1.0 by default).
    pub(super) kv_scales: Vec<paged_fp8::PagedKvScale>,
    /// Per-layer dtype of the first float write, which the FP8 gather path
    /// decodes back to. `None` until a float write reaches the layer.
    pub(super) kv_compute_dtype: Vec<Option<i32>>,
}

/// Default number of physical block rows per pool slab tensor. Growth appends
/// whole slabs of this size (#235), so a freshly assigned row never triggers a
/// reallocation or copy of existing storage; this also keeps the allocation
/// granularity of the previous single-tensor chunked growth (32 blocks).
///
/// Since issue #899 this is a *default* rather than a fixed constant: the pool
/// carries its own [`PagedBlockPool::slab_blocks`], because the fused decode
/// kernels can only serve a layer whose rows live in one slab. See
/// [`PagedBlockPool::set_slab_blocks`].
pub const POOL_SLAB_BLOCKS: usize = 32;

/// Gathered visible K and V tensors for one layer, each shaped
/// `[1, n_kv_heads, visible_len, head_dim]` (SDPA-ready). Returned by
/// [`PagedBlockPool::gather_visible`].
pub type GatheredKv = (UniquePtr<MlxArray>, UniquePtr<MlxArray>);

/// A normalized layout-A slot update (`[1, n_slots, n_kv_heads, head_dim]`)
/// paired with its `(n_slots, n_kv_heads, head_dim)` geometry.
type NormalizedBlock = (UniquePtr<MlxArray>, (i32, i32, i32));

/// Run a resolved v2 plan and return the result in `q`'s dtype.
///
/// The partial kernel converts each Q element to f32 as it stages it, exactly
/// as it converts K and V, and both kernels emit f32; the result is cast back.
/// Converting a 16-bit float to f32 is exact, so handing the kernel Q in its
/// own dtype gives the same bytes as the f32 round trip
/// [`PagedBlockPool::paged_decode_fused`] performs (v1, v2, and gather stay
/// byte-comparable) without a cast kernel per layer per decode step
/// (lablup/mlxcel#3256).
fn launch_v2(
    q: &MlxArray,
    pool_k: &MlxArray,
    pool_v: &MlxArray,
    view: &super::paged_csr::PagedCsrView,
    plan: &crate::paged_v2::PagedDecodePlan,
    scale: f32,
) -> Result<UniquePtr<MlxArray>, String> {
    let q_dtype = ffi::array_dtype(q);
    let ctx = crate::paged_v2::V2Context::build(q, pool_k, pool_v, view, plan.geometry, scale)?;
    // On CUDA a single-query step at head dim 256 or 512 takes the paged
    // split/combine kernels, which return q's dtype directly; the v2
    // partial kernel walked each page's keys one at a time on two warps and
    // took 12 to 27 us a Gemma 4 31B layer on a B200 against about 9 us here
    // (`MLXCEL_PAGED_DECODE_SPLIT=0` keeps v2).
    if ffi::paged_decode_split_eligible(q, pool_k, pool_v) {
        return ffi::paged_decode_split(
            q,
            pool_k,
            pool_v,
            &ctx.indices,
            &ctx.indptr,
            &ctx.last_page_len,
            &ctx.first_page_offset,
            scale,
        )
        .map_err(|e| format!("paged decode split: launch failed: {e}"));
    }
    let out_f32 = ctx.launch(plan)?;
    Ok(if q_dtype == crate::dtype::FLOAT32 {
        out_f32
    } else {
        ffi::astype(&out_f32, q_dtype)
    })
}

/// The cascade plan for this batch, or `None` when the feature is off or no
/// subgroup clears the thresholds (issue #903).
///
/// One `OnceLock` load when the feature is off, so a build with
/// `MLXCEL_CASCADE_ATTENTION` unset does no page-table scanning at all and the
/// flat path is byte-identical to pre-#903.
fn cascade_candidate(
    view: &super::paged_csr::PagedCsrView,
    geometry: crate::paged_v2::PagedDecodeGeometry,
) -> Option<crate::paged_v2::CascadePlan> {
    if !crate::paged_v2::cascade_enabled() {
        return None;
    }
    // A stacked level-0 launch multiplies the query-head axis by the member
    // count; refuse here rather than inside the launch so the flat path is
    // chosen with its own outcome instead of a cascade failure.
    let group = crate::paged_v2::detect_shared_prefix(
        view,
        crate::paged_v2::min_shared_pages(),
        crate::paged_v2::min_members(),
    )?;
    if crate::paged_v2::prefix_geometry(geometry, group.members.len())
        .and_then(|g| g.check())
        .is_err()
    {
        return None;
    }
    match crate::paged_v2::build_cascade_plan(view, group) {
        Ok(plan) => Some(plan),
        Err(reason) => {
            // Detection accepted a group the builder rejected, which means the
            // two disagree about the view's invariants. Say so once rather than
            // dropping to flat in silence.
            tracing::warn!(
                "paged decode cascade: plan build failed, using the flat path: {reason}"
            );
            None
        }
    }
}

/// Cast into and out of f32 around a cascade launch, exactly as [`launch_v2`]
/// does for the flat launch.
fn launch_cascade(
    q: &MlxArray,
    pool_k: &MlxArray,
    pool_v: &MlxArray,
    plan: &crate::paged_v2::CascadePlan,
    geometry: crate::paged_v2::PagedDecodeGeometry,
    scale: f32,
    target_ctas: usize,
) -> Result<(UniquePtr<MlxArray>, crate::paged_v2::CascadeLaunchStats), String> {
    let q_dtype = ffi::array_dtype(q);
    let q_f32 = if q_dtype == crate::dtype::FLOAT32 {
        None
    } else {
        Some(ffi::astype(q, crate::dtype::FLOAT32))
    };
    let q_in: &MlxArray = q_f32.as_deref().unwrap_or(q);
    let (out_f32, stats) = crate::paged_v2::run_cascade_decode(
        q_in,
        pool_k,
        pool_v,
        plan,
        geometry,
        scale,
        target_ctas,
    )?;
    Ok((
        if q_dtype == crate::dtype::FLOAT32 {
            out_f32
        } else {
            ffi::astype(&out_f32, q_dtype)
        },
        stats,
    ))
}

impl PagedBlockPool {
    pub fn new(layout: PagedKvLayout) -> Self {
        let num_layers = layout.num_layers;
        Self {
            free_lists: vec![Vec::new(); num_layers],
            layout,
            next_block_id: 0,
            blocks: BlockIdMap::default(),
            turbo_sidecars: PagedTurboPageSidecars::default(),
            pool_k: (0..num_layers).map(|_| Vec::new()).collect(),
            pool_v: (0..num_layers).map(|_| Vec::new()).collect(),
            pool_meta: vec![None; num_layers],
            block_rows: vec![BlockIdMap::default(); num_layers],
            free_rows: vec![Vec::new(); num_layers],
            prefill_pairs_cache: Vec::new(),
            next_row: vec![0; num_layers],
            block_budget: None,
            grow_events: 0,
            block_epoch: 0,
            decode_v2_cache: crate::paged_v2::PagedDecodeV2Cache::new(),
            layer_slab_blocks: vec![POOL_SLAB_BLOCKS; num_layers],
            planned_slabs: false,
            slab_budget: None,
            minted_blocks: vec![0; num_layers],
            slab_miss_logged: vec![false; num_layers],
            retain_retired: false,
            retired_cap_blocks: usize::MAX,
            swa_full: false,
            kv_dtype: paged_fp8::PagedKvDtype::Native,
            kv_scales: vec![paged_fp8::PagedKvScale::default(); num_layers],
            kv_compute_dtype: vec![None; num_layers],
        }
    }

    /// Physical block rows per pool slab tensor of the largest layer (the
    /// uniform value when every layer shares one, which is the case unless
    /// [`Self::set_layer_slab_blocks`] gave them different sizes).
    #[must_use]
    pub fn slab_blocks(&self) -> usize {
        self.layer_slab_blocks
            .iter()
            .copied()
            .max()
            .unwrap_or(POOL_SLAB_BLOCKS)
    }

    /// Physical block rows per pool slab tensor of `layer_idx` (issue #3664).
    #[must_use]
    pub fn layer_slab_blocks(&self, layer_idx: usize) -> usize {
        self.layer_slab_blocks
            .get(layer_idx)
            .copied()
            .unwrap_or(POOL_SLAB_BLOCKS)
            .max(1)
    }

    /// Set each layer's slab size, in physical block rows (issue #3664).
    ///
    /// `per_layer` must carry one positive entry per layer. The same
    /// before-first-write rule as [`Self::set_slab_blocks`] applies. Marks the
    /// sizes as planned: a layer that later has to append a second slab logs
    /// one planning-miss warning, because the fused decode path then declines
    /// that layer.
    pub fn set_layer_slab_blocks(&mut self, per_layer: &[usize]) -> Result<(), String> {
        if per_layer.len() != self.layout.num_layers {
            return Err(format!(
                "PagedBlockPool::set_layer_slab_blocks: got {} entries for {} layers",
                per_layer.len(),
                self.layout.num_layers
            ));
        }
        if per_layer.contains(&0) {
            return Err(
                "PagedBlockPool::set_layer_slab_blocks: every entry must be > 0".to_string(),
            );
        }
        if self.pool_meta.iter().any(Option::is_some) {
            return Err(
                "PagedBlockPool::set_layer_slab_blocks: pool storage is already allocated"
                    .to_string(),
            );
        }
        self.layer_slab_blocks = per_layer.to_vec();
        self.planned_slabs = true;
        Ok(())
    }

    /// Set the slab size, in physical block rows (issue #899).
    ///
    /// Must be called before any layer's pool storage is allocated (that is,
    /// before the first write), because the slab shape is baked into every
    /// tensor the layer owns and into the row-to-slab arithmetic
    /// [`Self::slab_coords`] performs. Returns an error rather than silently
    /// corrupting the row mapping if storage already exists.
    ///
    /// ## What it costs and what it buys
    ///
    /// Slabs are allocated lazily, one layer at a time, on that layer's first
    /// write, and each allocation is `slab_blocks` whole rows. Raising this
    /// therefore front-loads memory: a layer's first token allocates the whole
    /// slab instead of growing into it. In exchange, every row of that layer
    /// lives in one contiguous buffer, which is the precondition for the fused
    /// decode kernels; a layer that outgrows its first slab appends a second
    /// one exactly as before (no copy, #235) and simply stops being eligible
    /// for the fused path, falling back to gather.
    ///
    /// The server sizes this from the configuration it already reserved KV
    /// memory for (context length times batch size, clamped by the block
    /// budget), so the front-loaded bytes are bytes the budget already
    /// promised. Callers with no such figure should leave the default alone.
    pub fn set_slab_blocks(&mut self, slab_blocks: usize) -> Result<(), String> {
        if slab_blocks == 0 {
            return Err("PagedBlockPool::set_slab_blocks: slab_blocks must be > 0".to_string());
        }
        if self.pool_meta.iter().any(Option::is_some) {
            return Err(
                "PagedBlockPool::set_slab_blocks: pool storage is already allocated".to_string(),
            );
        }
        self.layer_slab_blocks = vec![slab_blocks; self.layout.num_layers];
        self.planned_slabs = false;
        Ok(())
    }

    /// Number of pool growth episodes since construction (see
    /// [`Self::ensure_layer_capacity`]). A long prefill should presize into
    /// one episode instead of accumulating these.
    pub fn pool_grow_events(&self) -> u64 {
        self.grow_events
    }

    /// Current block-topology epoch (issue #899).
    ///
    /// Bumped by every mutation that can change which blocks a sequence holds
    /// or which physical row a block occupies. Stable across a decode step that
    /// only appends tokens inside already-allocated blocks, which is what makes
    /// the CSR page table cacheable. See [`crate::paged_v2::plan_cache`].
    #[must_use]
    pub fn block_epoch(&self) -> u64 {
        self.block_epoch
    }

    /// Invalidate every cached CSR page table and chunk plan.
    ///
    /// Called internally on any block-topology change. Public so a caller that
    /// mutates block tables through a path this pool cannot see (there is none
    /// today) can still force a rebuild, and so tests can assert the
    /// invalidation is what makes a stale plan impossible rather than luck.
    pub fn invalidate_decode_plan_cache(&mut self) {
        self.block_epoch = self.block_epoch.wrapping_add(1);
        self.decode_v2_cache.clear();
    }

    /// Bump the topology epoch without dropping the cached views.
    ///
    /// The views carry the epoch they were built at, so a bump alone is enough
    /// to make every one of them unusable; keeping the allocations lets the
    /// next rebuild reuse their `Vec` capacity.
    #[inline]
    fn bump_block_epoch(&mut self) {
        self.block_epoch = self.block_epoch.wrapping_add(1);
    }

    /// Counters for the decode plan cache (issue #899), for tests and tracing.
    #[must_use]
    pub fn decode_plan_cache_stats(&self) -> crate::paged_v2::PlanCacheStats {
        self.decode_v2_cache.stats()
    }

    /// Map a physical row index to its slab and the row within that slab.
    #[inline]
    fn slab_coords(&self, layer_idx: usize, row: usize) -> (usize, i32) {
        let per_slab = self.layer_slab_blocks(layer_idx);
        (row / per_slab, (row % per_slab) as i32)
    }

    /// Physical row currently assigned to `block_id` on `layer_idx`, if any.
    /// Test support for pinning row-placement behavior (e.g. the #235
    /// fragmented-gather case).
    #[cfg(test)]
    pub(crate) fn debug_row_of(&self, block_id: PagedBlockId, layer_idx: usize) -> Option<usize> {
        self.block_rows[layer_idx].get(&block_id).copied()
    }

    pub fn layout(&self) -> &PagedKvLayout {
        &self.layout
    }

    /// Total distinct physical blocks the pool has ever allocated (live +
    /// freed-but-retained rows). This is the figure the [`block_budget`] caps
    /// and the proxy for the pool tensors' peak row count.
    ///
    /// [`block_budget`]: PagedBlockPool::block_budget
    pub fn allocated_block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Number of blocks currently held by at least one sequence / detached set
    /// (refcount > 0).
    pub fn live_block_count(&self) -> usize {
        self.blocks.values().filter(|r| r.is_in_use()).count()
    }

    /// The current global block budget, or `None` when unbounded.
    pub fn block_budget(&self) -> Option<usize> {
        self.block_budget
    }

    /// Set (or clear, with `None`) the global cap on distinct physical blocks.
    ///
    /// Opt-in: the default is `None` (unbounded, the historical lazy-grow
    /// behaviour). When set below the number already allocated the pool does not
    /// shrink — it simply refuses to mint further new blocks until eviction
    /// brings `allocated_block_count` back under the cap (freed rows are reused
    /// without minting). The scheduler owns deriving the value from the KV byte
    /// budget and reacting to the resulting allocation failures.
    pub fn set_block_budget(&mut self, max_blocks: Option<usize>) {
        self.block_budget = max_blocks;
    }

    /// Physical blocks still **acquirable** before the budget is hit, or `None`
    /// when unbounded, counted the way the scheduler spends them: the same
    /// number of blocks on every layer (issue #2088).
    ///
    /// A freed block keeps its layer: [`Self::release_block`] pushes it onto
    /// that layer's free list, and [`Self::acquire_block`] for layer `L` reuses
    /// only `free_lists[L]` before minting a new block, which the budget caps
    /// pool-wide. The pool-wide `budget - live` figure therefore over-reports
    /// as soon as the free lists diverge: with every free block on layer 0 and
    /// nothing left to mint, a layer-1 acquire fails while `budget - live` is
    /// positive. Re-tagging a free block to another layer is not an option,
    /// because pool rows are per-layer slabs and the moved block would need a
    /// new row on its new layer, so the budget would stop bounding memory.
    ///
    /// Every scheduler demand is uniform across layers (an admission charges
    /// `ceil(len / block_size) * num_layers`, a decode tick sums
    /// [`Self::blocks_to_append`] over equal-length layers), so this returns
    /// `n * num_layers` for the largest `n` such that every layer can acquire
    /// `n` blocks: the free blocks a layer already owns, plus a share of the
    /// mint headroom `budget - allocated`. With uniform free lists it equals
    /// `budget - live` rounded down to a multiple of `num_layers`, which
    /// changes no uniform comparison. Layers that have never minted a block
    /// (none yet, or a layer the model never writes) are left out of the
    /// per-layer constraint, and the result never exceeds `budget - live`.
    ///
    /// Eviction / preemption that drops a block's refcount to 0 raises this
    /// figure even though `allocated_block_count` is unchanged (the freed row
    /// is retained for reuse). The scheduler gates prefill admission and the
    /// decode reservation on this value and reclaims (evict cold prefixes, then
    /// preempt) until it covers the need. `Some(0)` means no further uniform
    /// step fits; admission must reclaim or defer.
    pub fn free_block_budget(&self) -> Option<usize> {
        let max = self.block_budget?;
        let num_layers = self.layout.num_layers;
        let mut minted = vec![false; num_layers];
        let mut live = 0usize;
        for record in self.blocks.values() {
            if let Some(flag) = minted.get_mut(record.layer_idx) {
                *flag = true;
            }
            if record.is_in_use() {
                live += 1;
            }
        }
        debug_assert_eq!(
            live + self.free_lists.iter().map(Vec::len).sum::<usize>(),
            self.blocks.len(),
            "every refcount-0 block sits on exactly one layer free list"
        );
        let pool_wide = max.saturating_sub(live);
        let free_per_layer: Vec<usize> = (0..num_layers)
            .filter(|&layer| minted[layer])
            .map(|layer| self.free_lists[layer].len())
            .collect();
        let headroom = max.saturating_sub(self.blocks.len());
        Some(uniform_acquirable_blocks(&free_per_layer, headroom, num_layers).min(pool_wide))
    }

    /// Blocks appending `token_count` tokens to every layer of `state` would
    /// acquire from this pool (issue #1982).
    ///
    /// Per layer this is the new tail blocks [`Self::append_tokens`] pushes
    /// (`(len + token_count).div_ceil(block_size) - block_ids.len()`), plus one
    /// when the first new token lands in an existing partial tail block that
    /// another owner still shares, because [`Self::write_prefill`] forks that
    /// block with a copy-on-write before writing. The scheduler sums this over
    /// a decode tick's rows and reclaims budget before the forward runs, since
    /// a failed acquire inside the forward is fatal.
    pub fn blocks_to_append(&self, state: &PagedSequenceState, token_count: usize) -> usize {
        state
            .layers
            .iter()
            .map(|layer| self.layer_blocks_to_append(layer, token_count))
            .sum()
    }

    /// Blocks growing every layer of `state` to `total_len` positions would
    /// acquire (issue #2088): [`Self::blocks_to_append`] with each layer's own
    /// remaining count. Prefill admission charges this instead of the whole
    /// prompt, because a sequence that adopted a cached prefix already holds
    /// those blocks (they are live) and only mints the suffix.
    pub fn blocks_to_reach(&self, state: &PagedSequenceState, total_len: usize) -> usize {
        state
            .layers
            .iter()
            .map(|layer| self.layer_blocks_to_append(layer, total_len.saturating_sub(layer.len)))
            .sum()
    }

    fn layer_blocks_to_append(&self, layer: &PagedLayerState, token_count: usize) -> usize {
        if token_count == 0 {
            return 0;
        }
        let block_size = self.layout.block_size.max(1);
        let required = (layer.len + token_count).div_ceil(block_size);
        let fresh = required.saturating_sub(layer.end_block());
        let cow = layer
            .block_at(layer.len / block_size)
            .is_some_and(|tail| self.refcount(tail) > 1);
        fresh + usize::from(cow)
    }

    /// Whether the pool's cache mode requires Turbo4 sidecar storage.
    ///
    /// Used by: paged detach/adopt to decide whether to round-trip sidecars,
    /// nbytes accounting, and unit tests asserting the FP16/INT8 dispatch
    /// stays bit-identical.
    pub fn is_turbo_mode(&self) -> bool {
        self.layout.is_turbo_mode()
    }

    pub fn append_tokens(
        &mut self,
        state: &mut PagedSequenceState,
        layer_idx: usize,
        token_count: usize,
    ) -> Result<(), String> {
        let num_layers = state.layers.len();
        let layer = state.layer_mut(layer_idx).ok_or_else(|| {
            format!(
                "PagedBlockPool: layer {layer_idx} out of range for {} layers",
                num_layers
            )
        })?;
        if token_count == 0 {
            return Ok(());
        }

        // `block_ids` is indexed by ABSOLUTE position (`abs / block_size`),
        // the convention `write_prefill` and `gather_visible` use, so the
        // block count must cover the absolute length. With
        // `logical_start == 0` this is identical to the old visible-length
        // sizing; with `logical_start > 0` (a sliding-window owner,
        // issue #196) visible-length sizing under-allocated and the next
        // write indexed past the table.
        let new_len = layer.len + token_count;
        let required_blocks = new_len.div_ceil(self.layout.block_size);
        while layer.end_block() < required_blocks {
            layer.block_ids.push(self.acquire_block(layer_idx)?);
        }
        layer.len = new_len;
        Ok(())
    }

    pub fn trim_tokens(
        &mut self,
        state: &mut PagedSequenceState,
        layer_idx: usize,
        token_count: usize,
    ) -> Result<usize, String> {
        let num_layers = state.layers.len();
        let layer = state.layer_mut(layer_idx).ok_or_else(|| {
            format!(
                "PagedBlockPool: layer {layer_idx} out of range for {} layers",
                num_layers
            )
        })?;
        if token_count == 0 || layer.len == 0 {
            return Ok(0);
        }
        if layer.window.is_some() {
            return self.trim_window_tokens(layer, token_count);
        }

        let min_len = layer.logical_start.min(layer.len);
        let trimmed = token_count.min(layer.len - min_len);
        if trimmed == 0 {
            return Ok(0);
        }

        layer.len -= trimmed;
        if layer.len == layer.logical_start {
            // The back-trim consumed the whole visible window: the layer is
            // logically empty, so reset to the origin and release everything
            // (the old code only reset `logical_start`, which resurrected the
            // slid-away prefix as visible, issue #196).
            layer.len = 0;
            layer.logical_start = 0;
        }

        // `block_ids` is indexed by ABSOLUTE position; release only the tail
        // blocks past the absolute length. Sizing by visible length here
        // released tail blocks that still held visible tokens once
        // `logical_start` crossed a block boundary (issue #196). Head blocks
        // wholly before `logical_start` stay allocated; reclaiming them needs
        // a block-base offset and is deferred until a sliding-window paged
        // path exists.
        let required_blocks = layer.len.div_ceil(self.layout.block_size);
        while layer.end_block() > required_blocks {
            if let Some(block_id) = layer.block_ids.pop() {
                self.release_block(block_id)?;
            }
        }
        // A back-trim moves `len` (and may reset `logical_start`), which moves
        // the visible page range even when no block was released (#899).
        self.bump_block_epoch();
        Ok(trimmed)
    }

    pub fn rewind_tokens(
        &mut self,
        state: &mut PagedSequenceState,
        layer_idx: usize,
        token_count: usize,
    ) -> Result<usize, String> {
        self.trim_tokens(state, layer_idx, token_count)
    }

    pub fn release_sequence(&mut self, state: &mut PagedSequenceState) -> Result<(), String> {
        for layer in &mut state.layers {
            while let Some(block_id) = layer.block_ids.pop() {
                self.release_block(block_id)?;
            }
            for (_, block_id) in layer.retired.drain(..) {
                self.release_block(block_id)?;
            }
            layer.len = 0;
            layer.logical_start = 0;
            layer.block_base = 0;
        }
        // A sequence leaving the batch (finish, eviction, preemption) is one of
        // the invalidation events issue #899 names for the decode plan cache.
        self.bump_block_epoch();
        Ok(())
    }

    /// Register an externally restored paged sequence state with this pool.
    ///
    /// Used by: distributed cache deserialization on decode nodes.
    pub fn restore_sequence(&mut self, state: &PagedSequenceState) -> Result<(), String> {
        if state.block_size != self.layout.block_size {
            return Err(format!(
                "PagedBlockPool: restored block size {} does not match pool block size {}",
                state.block_size, self.layout.block_size
            ));
        }
        if state.layers.len() != self.layout.num_layers {
            return Err(format!(
                "PagedBlockPool: restored layer count {} does not match pool layer count {}",
                state.layers.len(),
                self.layout.num_layers
            ));
        }

        for (layer_idx, layer) in state.layers.iter().enumerate() {
            // Absolute-position indexing: the block table must cover the full
            // absolute length, not just the visible window (issue #196).
            let required_blocks = layer.len.div_ceil(self.layout.block_size);
            if layer.end_block() < required_blocks {
                return Err(format!(
                    "PagedBlockPool: restored layer {layer_idx} has {} blocks for length {}, requires at least {}",
                    layer.end_block(),
                    layer.len,
                    required_blocks
                ));
            }

            for &block_id in &layer.block_ids {
                self.restore_block(block_id, layer_idx)?;
            }
        }
        Ok(())
    }

    pub fn stats(&self) -> PagedCacheStats {
        let allocated_blocks = self.blocks.len();
        let free_blocks = self
            .blocks
            .values()
            .filter(|record| !record.is_in_use())
            .count();
        let live_blocks = allocated_blocks.saturating_sub(free_blocks);
        // Real pool memory, not the layout's nominal scheduling placeholder
        // (#226): reserved = every allocated slab byte (capacity, including
        // grow slack); in use = bytes of the rows mapped to a live block,
        // which covers ACTIVE sequences and PARKED prompt-cache pins alike
        // (release_block unmaps a row at refcount 0). The per-sequence
        // nominal sums these replaced systematically under-reported
        // (32 B/block) and missed parked retention entirely.
        let bytes_reserved = self.pool_tensor_bytes();
        let bytes_in_use = (0..self.block_rows.len())
            .map(|layer_idx| {
                let per_block = self.real_block_bytes(layer_idx);
                // A layer with mapped rows must have written geometry; an
                // unknown dtype silently zeroing its bytes would be a future
                // regression, so surface it in debug builds.
                debug_assert!(
                    per_block.is_some() || self.block_rows[layer_idx].is_empty(),
                    "layer {layer_idx} has mapped rows but no real block size"
                );
                self.block_rows[layer_idx].len() * per_block.unwrap_or_default()
            })
            .sum();

        let (appended_slabs, appended_slab_bytes) = self.appended_slabs();

        PagedCacheStats {
            allocated_blocks,
            live_blocks,
            free_blocks,
            bytes_reserved,
            bytes_in_use,
            appended_slabs,
            appended_slab_bytes,
        }
    }

    /// REAL bytes one physical block of `layer_idx` occupies in the pool's K
    /// and V slabs combined: `block_size x n_kv_heads x head_dim x
    /// element_size x 2`. `None` until the layer's first write captures its
    /// geometry (or for an unknown dtype). This is the actual memory cost a
    /// pinned block imposes, unlike the layout's nominal `bytes_per_block`
    /// scheduling placeholder (#226).
    pub fn real_block_bytes(&self, layer_idx: usize) -> Option<usize> {
        let meta = self.pool_meta.get(layer_idx).copied().flatten()?;
        let esize = crate::dtype::size_bytes(meta.dtype)?;
        Some(self.layout.block_size * meta.n_kv_heads as usize * meta.head_dim as usize * esize * 2)
    }

    /// Current refcount of `block_id`, or `0` if the block is free or unknown.
    ///
    /// Used by: paged detach/adopt invariants, diagnostics.
    pub fn refcount(&self, block_id: PagedBlockId) -> u32 {
        self.blocks
            .get(&block_id)
            .map(|record| record.refcount)
            .unwrap_or(0)
    }

    /// Increment the refcount on an existing block so additional logical owners
    /// (e.g. a detached cache handle) keep the underlying block alive.
    ///
    /// Fails if `block_id` is unknown or is currently on the free list (i.e.
    /// `refcount == 0`), because pinning a freshly-reusable block would let
    /// callers observe stale contents.
    ///
    /// Used by: `DetachedPagedCacheSet` construction in `cache/paged_detach.rs`.
    pub fn retain_block(&mut self, block_id: PagedBlockId) -> Result<(), String> {
        let record = self
            .blocks
            .get_mut(&block_id)
            .ok_or_else(|| format!("PagedBlockPool: unknown block {block_id}"))?;
        if record.refcount == 0 {
            return Err(format!(
                "PagedBlockPool: cannot retain released block {block_id}"
            ));
        }
        record.refcount = record.refcount.saturating_add(1);
        self.bump_block_epoch();
        Ok(())
    }

    /// Drop one logical reference to `block_id`. The block returns to the free
    /// list (and becomes eligible for recycling) only once the refcount
    /// reaches zero. Per-page Turbo4 sidecars (if any) and the block's main
    /// K/V pool row (if assigned) are released at the same moment so a recycled
    /// block can never serve stale data to a new sequence. The recycled row is
    /// overwritten before any read, so it needs no zeroing — only to become
    /// reusable.
    ///
    /// Used by: paged detach/adopt cleanup, internal sequence tear-down.
    pub fn release_block(&mut self, block_id: PagedBlockId) -> Result<(), String> {
        let layer_idx = {
            let record = self
                .blocks
                .get_mut(&block_id)
                .ok_or_else(|| format!("PagedBlockPool: unknown block {block_id}"))?;
            if record.refcount == 0 {
                return Err(format!(
                    "PagedBlockPool: block {block_id} was already released"
                ));
            }
            record.refcount -= 1;
            if record.refcount > 0 {
                return Ok(());
            }
            record.layer_idx
        };
        // Block has hit refcount 0 — drop any associated Turbo4 sidecars so
        // recycle-time aliasing cannot leak old packed contents.
        self.turbo_sidecars.forget(block_id);
        // Free the main-K/V pool row, if one was assigned, so it can be reused.
        if let Some(row) = self.block_rows[layer_idx].remove(&block_id) {
            self.free_rows[layer_idx].push(row);
        }
        self.free_lists[layer_idx].push(block_id);
        self.bump_block_epoch();
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Turbo4 sidecar installation API
    // -----------------------------------------------------------------------

    /// Install or replace the per-page packed-V tensor for `block_id`.
    ///
    /// Fails if the pool was not built with a Turbo4 cache mode or if
    /// `block_id` is unknown.
    pub fn install_v_packed(
        &mut self,
        block_id: PagedBlockId,
        v_packed: UniquePtr<MlxArray>,
    ) -> Result<(), String> {
        self.assert_turbo_mode("install_v_packed")?;
        if !self.blocks.contains_key(&block_id) {
            return Err(format!("PagedBlockPool: unknown block {block_id}"));
        }
        self.turbo_sidecars.v_packed.insert(block_id, v_packed);
        Ok(())
    }

    /// Install or replace the per-page V-norms tensor for `block_id`.
    pub fn install_v_norms(
        &mut self,
        block_id: PagedBlockId,
        v_norms: UniquePtr<MlxArray>,
    ) -> Result<(), String> {
        self.assert_turbo_mode("install_v_norms")?;
        if !self.blocks.contains_key(&block_id) {
            return Err(format!("PagedBlockPool: unknown block {block_id}"));
        }
        self.turbo_sidecars.v_norms.insert(block_id, v_norms);
        Ok(())
    }

    /// Install or replace the per-page packed-K tensor for `block_id`
    /// (symmetric Turbo4 only).
    pub fn install_k_packed(
        &mut self,
        block_id: PagedBlockId,
        k_packed: UniquePtr<MlxArray>,
    ) -> Result<(), String> {
        self.assert_turbo_mode("install_k_packed")?;
        if self.layout.cache_mode != KVCacheMode::Turbo4 {
            return Err(format!(
                "PagedBlockPool::install_k_packed: cache_mode {:?} does not store packed K",
                self.layout.cache_mode
            ));
        }
        if !self.blocks.contains_key(&block_id) {
            return Err(format!("PagedBlockPool: unknown block {block_id}"));
        }
        self.turbo_sidecars.k_packed.insert(block_id, k_packed);
        Ok(())
    }

    /// Install or replace the per-page K-norms tensor for `block_id`
    /// (symmetric Turbo4 only).
    pub fn install_k_norms(
        &mut self,
        block_id: PagedBlockId,
        k_norms: UniquePtr<MlxArray>,
    ) -> Result<(), String> {
        self.assert_turbo_mode("install_k_norms")?;
        if self.layout.cache_mode != KVCacheMode::Turbo4 {
            return Err(format!(
                "PagedBlockPool::install_k_norms: cache_mode {:?} does not store K norms",
                self.layout.cache_mode
            ));
        }
        if !self.blocks.contains_key(&block_id) {
            return Err(format!("PagedBlockPool: unknown block {block_id}"));
        }
        self.turbo_sidecars.k_norms.insert(block_id, k_norms);
        Ok(())
    }

    /// Install or replace the per-page cold-K FP16 tensor for `block_id`
    /// (delegated mode only).
    pub fn install_cold_keys(
        &mut self,
        block_id: PagedBlockId,
        cold_keys: UniquePtr<MlxArray>,
    ) -> Result<(), String> {
        self.assert_turbo_mode("install_cold_keys")?;
        if self.layout.cache_mode != KVCacheMode::Turbo4Delegated {
            return Err(format!(
                "PagedBlockPool::install_cold_keys: cache_mode {:?} does not store cold keys",
                self.layout.cache_mode
            ));
        }
        if !self.blocks.contains_key(&block_id) {
            return Err(format!("PagedBlockPool: unknown block {block_id}"));
        }
        self.turbo_sidecars.cold_keys.insert(block_id, cold_keys);
        Ok(())
    }

    /// Read-only access to the per-page packed-V tensor for `block_id`.
    pub fn v_packed_for(&self, block_id: PagedBlockId) -> Option<&MlxArray> {
        self.turbo_sidecars.v_packed.get(&block_id).map(|u| &**u)
    }

    /// Read-only access to the per-page V-norms tensor for `block_id`.
    pub fn v_norms_for(&self, block_id: PagedBlockId) -> Option<&MlxArray> {
        self.turbo_sidecars.v_norms.get(&block_id).map(|u| &**u)
    }

    /// Read-only access to the per-page packed-K tensor for `block_id`.
    pub fn k_packed_for(&self, block_id: PagedBlockId) -> Option<&MlxArray> {
        self.turbo_sidecars.k_packed.get(&block_id).map(|u| &**u)
    }

    /// Read-only access to the per-page K-norms tensor for `block_id`.
    pub fn k_norms_for(&self, block_id: PagedBlockId) -> Option<&MlxArray> {
        self.turbo_sidecars.k_norms.get(&block_id).map(|u| &**u)
    }

    /// Read-only access to the per-page cold-K tensor for `block_id`.
    pub fn cold_keys_for(&self, block_id: PagedBlockId) -> Option<&MlxArray> {
        self.turbo_sidecars.cold_keys.get(&block_id).map(|u| &**u)
    }

    /// Move the per-page packed-V tensor out of the pool. Called by paged
    /// detach to transfer Turbo4 sidecar ownership into a `DetachedPagedCacheSet`.
    pub fn take_v_packed(&mut self, block_id: PagedBlockId) -> Option<UniquePtr<MlxArray>> {
        self.turbo_sidecars.v_packed.remove(&block_id)
    }

    /// Move the per-page V-norms tensor out of the pool.
    pub fn take_v_norms(&mut self, block_id: PagedBlockId) -> Option<UniquePtr<MlxArray>> {
        self.turbo_sidecars.v_norms.remove(&block_id)
    }

    /// Move the per-page packed-K tensor out of the pool.
    pub fn take_k_packed(&mut self, block_id: PagedBlockId) -> Option<UniquePtr<MlxArray>> {
        self.turbo_sidecars.k_packed.remove(&block_id)
    }

    /// Move the per-page K-norms tensor out of the pool.
    pub fn take_k_norms(&mut self, block_id: PagedBlockId) -> Option<UniquePtr<MlxArray>> {
        self.turbo_sidecars.k_norms.remove(&block_id)
    }

    /// Move the per-page cold-K tensor out of the pool.
    pub fn take_cold_keys(&mut self, block_id: PagedBlockId) -> Option<UniquePtr<MlxArray>> {
        self.turbo_sidecars.cold_keys.remove(&block_id)
    }

    /// Sum of every per-page Turbo4 sidecar tensor currently held by the pool.
    /// Used by: nbytes accounting in `CachePool::memory_usage_bytes`.
    pub fn turbo_sidecar_bytes(&self) -> usize {
        self.turbo_sidecars.nbytes()
    }

    /// Whether any per-page sidecar tensor is installed for `block_id`.
    pub fn has_turbo_sidecar(&self, block_id: PagedBlockId) -> bool {
        self.turbo_sidecars.v_packed.contains_key(&block_id)
            || self.turbo_sidecars.v_norms.contains_key(&block_id)
            || self.turbo_sidecars.k_packed.contains_key(&block_id)
            || self.turbo_sidecars.k_norms.contains_key(&block_id)
            || self.turbo_sidecars.cold_keys.contains_key(&block_id)
    }

    // -----------------------------------------------------------------------
    // Physical main K/V pool storage (layout A)
    // -----------------------------------------------------------------------

    /// Write one block's worth of K/V into the layer's physical pool tensors.
    ///
    /// Routes both `Fp16` and `Int8` main K/V through pool storage (INT8 is
    /// just an int-typed array to `slice_update`; quantization scales stay in
    /// the dense path and are not touched here). The row for `block_id` is
    /// assigned lazily on the first write (reusing a freed row when available),
    /// and the pool tensor is grown in [`POOL_GROW_CHUNK_BLOCKS`] chunks when a
    /// fresh row exceeds capacity. The write reassigns the pool tensor via
    /// `slice_update` so MLX donates the buffer (O(block), per ADR 0001's
    /// append discipline).
    ///
    /// Accepted `k_block` / `v_block` shapes (the same for both):
    /// - `[1, n_kv_heads, n_slots, head_dim]` — the SDPA-style layout the
    ///   attention path produces (primary convention), or
    /// - `[n_slots, n_kv_heads, head_dim]` — the bare layout-A row slab.
    ///
    /// `slot_start` is the first slot within the block; `slot_start + n_slots`
    /// must not exceed `block_size`. dtype/geometry are validated against the
    /// layer's `PagedPoolMeta` (captured on the first write) on every call.
    pub fn write_block(
        &mut self,
        block_id: PagedBlockId,
        layer_idx: usize,
        slot_start: usize,
        k_block: &MlxArray,
        v_block: &MlxArray,
    ) -> Result<(), String> {
        self.validate_layer(layer_idx)?;
        if !self.blocks.contains_key(&block_id) {
            return Err(format!("PagedBlockPool: unknown block {block_id}"));
        }
        // An FP8 pool stores E4M3 bytes: a float block is encoded here, bytes
        // (a copy-on-write fork, a transferred block) pass through (#3666).
        let (k_enc, v_enc) = self.encode_kv_pair(layer_idx, k_block, v_block)?;
        let k_block: &MlxArray = k_enc.as_deref().unwrap_or(k_block);
        let v_block: &MlxArray = v_enc.as_deref().unwrap_or(v_block);

        // Normalize both inputs to a `[1, n_slots, n_kv_heads, head_dim]` slot
        // update matching layout A, and extract (n_slots, n_kv_heads, head_dim).
        let (k_slot, k_geom) = normalize_block_for_layout_a(k_block, "k_block")?;
        let (v_slot, v_geom) = normalize_block_for_layout_a(v_block, "v_block")?;
        if k_geom != v_geom {
            return Err(format!(
                "PagedBlockPool::write_block: K geometry {k_geom:?} does not match V geometry {v_geom:?}"
            ));
        }
        let (n_slots, n_kv_heads, head_dim) = k_geom;
        let k_dtype = ffi::array_dtype(k_block);
        let v_dtype = ffi::array_dtype(v_block);
        if k_dtype != v_dtype {
            return Err(format!(
                "PagedBlockPool::write_block: K dtype {k_dtype} does not match V dtype {v_dtype}"
            ));
        }

        let block_size = self.layout.block_size as i32;
        if n_slots <= 0 || slot_start as i32 + n_slots > block_size {
            return Err(format!(
                "PagedBlockPool::write_block: slot range [{slot_start}, {}) out of bounds for block_size {block_size}",
                slot_start as i32 + n_slots
            ));
        }

        // Capture or validate the layer's pool geometry.
        match self.pool_meta[layer_idx] {
            Some(meta) => {
                if meta.n_kv_heads != n_kv_heads
                    || meta.head_dim != head_dim
                    || meta.dtype != k_dtype
                {
                    return Err(format!(
                        "PagedBlockPool::write_block: layer {layer_idx} expects (n_kv_heads={}, head_dim={}, dtype={}); got (n_kv_heads={n_kv_heads}, head_dim={head_dim}, dtype={k_dtype})",
                        meta.n_kv_heads, meta.head_dim, meta.dtype
                    ));
                }
            }
            None => {
                let initial = self.layer_slab_blocks(layer_idx);
                self.create_layer_pool(layer_idx, initial, n_kv_heads, head_dim, k_dtype)?;
            }
        }

        // In-place write proof (see below), taken before `assign_row` can
        // give the block a row.
        let row_already_owned = self.block_rows[layer_idx].contains_key(&block_id);
        let exclusive = self.blocks.get(&block_id).is_some_and(|b| b.refcount == 1);

        // Resolve (and grow for) the physical row for this block.
        let row = self.assign_row(block_id, layer_idx)?;
        let (slab_i, row_in_slab) = self.slab_coords(layer_idx, row);

        // Reassign the row's slab with the slot update so MLX donates the
        // buffer (in-place append, O(block)). The null placeholder makes the
        // moved-out slab the buffer's sole owner for the donation; the slot
        // is reassigned on the very next line, so the null never escapes a
        // non-panicking path.
        let starts = [row_in_slab, slot_start as i32, 0, 0];
        let stops = [
            row_in_slab + 1,
            slot_start as i32 + n_slots,
            n_kv_heads,
            head_dim,
        ];
        //
        // That donation fails whenever a previous pipelined (lookahead) step
        // is still in flight: its command buffer holds the slab, so
        // `slice_update` copies the whole slab, K and V, every layer, every
        // write. On Llama 3.1 8B, M1 Ultra, server concurrency 1 that halved
        // decode (#1964). So a write goes in place, touching only its rows,
        // when no one else can see them: the block is held by exactly one
        // sequence (a shared block is copied to a fresh one before any write)
        // and it already owned its row before this call (a fresh or recycled
        // row keeps the copying path, so a row a finished request may still be
        // reading is never rewritten in place).
        // The slice offsets below are host values the write takes by value:
        // a decode-graph step that reaches this path must not match a graph
        // captured for other offsets (issue #3668).
        crate::step_graph::note(0x77b1);
        crate::step_graph::note(layer_idx as u64);
        crate::step_graph::note(row as u64);
        crate::step_graph::note(slot_start as u64);
        let old_k = std::mem::replace(&mut self.pool_k[layer_idx][slab_i], UniquePtr::null());
        let old_v = std::mem::replace(&mut self.pool_v[layer_idx][slab_i], UniquePtr::null());
        if row_already_owned
            && exclusive
            && super::kv_inplace_write_enabled()
            && ffi::default_device_is_gpu()
        {
            self.pool_k[layer_idx][slab_i] = ffi::inplace_slice_write(&old_k, &k_slot, &starts);
            self.pool_v[layer_idx][slab_i] = ffi::inplace_slice_write(&old_v, &v_slot, &starts);
        } else {
            self.pool_k[layer_idx][slab_i] = ffi::slice_update(&old_k, &k_slot, &starts, &stops);
            self.pool_v[layer_idx][slab_i] = ffi::slice_update(&old_v, &v_slot, &starts, &stops);
        }
        Ok(())
    }

    /// Allocate the FIRST slabs for a layer, capturing its geometry. The
    /// capacity is rounded up to whole [`POOL_SLAB_BLOCKS`] slabs. Creation is
    /// not a growth episode (`grow_events` unchanged). A first write larger
    /// than the planned slab needs further slabs, which
    /// [`Self::check_slab_append`] may refuse; nothing is allocated then.
    fn create_layer_pool(
        &mut self,
        layer_idx: usize,
        min_capacity_blocks: usize,
        n_kv_heads: i32,
        head_dim: i32,
        dtype: i32,
    ) -> Result<(), String> {
        debug_assert!(self.pool_meta[layer_idx].is_none());
        let per_slab = self.layer_slab_blocks(layer_idx);
        let slabs = min_capacity_blocks.div_ceil(per_slab).max(1);
        self.check_slab_append(layer_idx, slabs)?;
        if slabs > 1 {
            self.log_planning_miss(layer_idx, min_capacity_blocks);
        }
        let block_size = self.layout.block_size as i32;
        let shape = [per_slab as i32, block_size, n_kv_heads, head_dim];
        for _ in 0..slabs {
            self.pool_k[layer_idx].push(ffi::zeros(&shape, dtype));
            self.pool_v[layer_idx].push(ffi::zeros(&shape, dtype));
        }
        self.pool_meta[layer_idx] = Some(PagedPoolMeta {
            n_kv_heads,
            head_dim,
            dtype,
            capacity_blocks: slabs * per_slab,
        });
        Ok(())
    }

    /// Say once per layer that it outgrew the slab the startup plan gave it.
    ///
    /// The plan sized the slab for the configured batch and context (issue
    /// #3664); outgrowing it means the plan under-counted something (an
    /// over-long sequence, retained prompt cache blocks). Serving continues on
    /// the appended slab, but the fused decode path declines this layer from
    /// now on.
    fn log_planning_miss(&mut self, layer_idx: usize, needed_blocks: usize) {
        if !self.planned_slabs || self.slab_miss_logged[layer_idx] {
            return;
        }
        self.slab_miss_logged[layer_idx] = true;
        tracing::warn!(
            layer_idx,
            planned_blocks = self.layer_slab_blocks(layer_idx),
            needed_blocks,
            "paged KV planning miss: layer outgrew its planned slab and appends a \
             second one (fused decode declines this layer from now on)"
        );
    }

    /// Write a whole prefill's worth of K/V for one layer into the pool.
    ///
    /// `k_prefill` / `v_prefill` are `[1, n_kv_heads, n_new_tokens, head_dim]`
    /// (the SDPA layout the attention path produces, identical to the primary
    /// convention [`write_block`] accepts). The `n_new_tokens` tokens are
    /// written starting at the sequence's current absolute tail (`layer.len`),
    /// so this also serves the shared-prefix SUFFIX case: when called on a
    /// sequence that already references a shared prefix, it appends only the new
    /// (divergent) tokens.
    ///
    /// Steps:
    /// 1. Validate shapes/dtype/geometry against the layer's pool metadata.
    /// 2. [`append_tokens`] to grow the logical length and allocate the trailing
    ///    blocks the new tokens need (these are always fresh, refcount 1).
    /// 3. For every physical block the new tokens span, slice the matching
    ///    `[.., tok_start..tok_end, ..]` window out of `k_prefill`/`v_prefill`
    ///    and [`write_block`] it at the right `slot_start`. A partial first
    ///    block (the prefix ended mid-block) and a partial last block are both
    ///    handled by the per-block slot arithmetic.
    ///
    /// ## Copy-on-write of a shared partial tail block
    ///
    /// Block sharing in this pool is *not* always block-granular: a shared
    /// prefix can end mid-block (e.g. a 6-token prefix with `block_size == 4`
    /// leaves the second block half-full), and `CachePool::detach_paged`
    /// captures that partially-filled tail block and shares it. Writing the
    /// suffix's first tokens into that block would corrupt every sibling
    /// sequence that still references it. So before writing into any spanned
    /// block whose `refcount > 1`, this method performs a real copy-on-write:
    /// it copies the block's current contents into a freshly acquired block,
    /// repoints `state.block_ids[block_index]` at the copy, and drops this
    /// sequence's reference to the shared original (leaving the sibling's
    /// reference intact). Block-aligned prefixes start the suffix on a fresh
    /// `append_tokens` block (refcount 1), so the COW check is a no-op there.
    ///
    /// The stored bytes are byte-identical to the dense prefill path: each
    /// token lands at the same absolute `[.., abs, ..]` slot a dense
    /// `slice_update` from `[0, 0, prev, 0]` would target, so a later
    /// [`gather_visible`] returns the same bytes as the equivalent dense buffer.
    pub fn write_prefill(
        &mut self,
        state: &mut PagedSequenceState,
        layer_idx: usize,
        k_prefill: &MlxArray,
        v_prefill: &MlxArray,
    ) -> Result<(), String> {
        self.validate_layer(layer_idx)?;

        // Both inputs must be the 4D SDPA layout [1, n_kv_heads, n_new, head_dim].
        let k_shape = ffi::array_shape(k_prefill);
        let v_shape = ffi::array_shape(v_prefill);
        let (n_kv_heads, n_new, head_dim) = match k_shape.as_slice() {
            [batch, n_kv_heads, n_new, head_dim] => {
                if *batch != 1 {
                    return Err(format!(
                        "PagedBlockPool::write_prefill: k_prefill batch dim must be 1, got {batch} (shape {k_shape:?})"
                    ));
                }
                (*n_kv_heads, *n_new, *head_dim)
            }
            _ => {
                return Err(format!(
                    "PagedBlockPool::write_prefill: k_prefill must be [1, n_kv_heads, n_new_tokens, head_dim], got shape {k_shape:?}"
                ));
            }
        };
        if v_shape != k_shape {
            return Err(format!(
                "PagedBlockPool::write_prefill: k_prefill shape {k_shape:?} does not match v_prefill shape {v_shape:?}"
            ));
        }
        let k_dtype = ffi::array_dtype(k_prefill);
        let v_dtype = ffi::array_dtype(v_prefill);
        if k_dtype != v_dtype {
            return Err(format!(
                "PagedBlockPool::write_prefill: K dtype {k_dtype} does not match V dtype {v_dtype}"
            ));
        }
        if n_new <= 0 {
            return Ok(());
        }
        // Encode the whole span once for an FP8 pool (issue #3666), so the
        // per-block writes below move bytes and never re-encode.
        let (k_enc, v_enc) = self.encode_kv_pair(layer_idx, k_prefill, v_prefill)?;
        let k_prefill: &MlxArray = k_enc.as_deref().unwrap_or(k_prefill);
        let v_prefill: &MlxArray = v_enc.as_deref().unwrap_or(v_prefill);
        let k_dtype = ffi::array_dtype(k_prefill);

        let block_size = self.layout.block_size as i32;
        // A window-bounded sliding layer drops the keys this append can no
        // longer attend before writing (issue #3256).
        if let Some(layer) = state.layers.get_mut(layer_idx)
            && layer.window.is_some()
        {
            self.settle_window_before_append(layer)?;
        }
        // Absolute tail before the append — the first new token lands here.
        let first_abs = {
            let layer = state.layer(layer_idx).ok_or_else(|| {
                format!(
                    "PagedBlockPool::write_prefill: layer {layer_idx} out of range for {} layers",
                    state.layers.len()
                )
            })?;
            layer.len as i32
        };
        let last_abs = first_abs + n_new; // exclusive

        // Allocate the trailing blocks the new tokens need (and bump len). The
        // existing partial tail block, if any, is left untouched by append.
        self.append_tokens(state, layer_idx, n_new as usize)?;

        // Walk every block the new tokens span and write its slice.
        let first_block = (first_abs / block_size) as usize;
        let last_block = ((last_abs - 1) / block_size) as usize;

        // Size the layer's pool once for the whole span before any block
        // write. Without this, assign_row grows the slab in
        // POOL_GROW_CHUNK_BLOCKS steps and every step reallocates and copies
        // the entire layer tensor, transiently holding each step's old+new
        // slab pair in one lazy graph on long prefills (#224).
        self.presize_for_span(
            state,
            layer_idx,
            first_block,
            last_block,
            n_kv_heads,
            head_dim,
            k_dtype,
        )?;

        // A span of two or more blocks goes in as contiguous runs, one write
        // per run and side, instead of one write per block: a 417-token prompt on a
        // 60-layer model made 1680 slab writes, evaluated in the first decode
        // step after the prefill, and their host cost (about 30 command
        // buffer commits) made that step 45 ms on a B200 (Report Step 49).
        // An MLX `scatter` per slab measured 19 ms worse TTFT in serving, so
        // the writes stay `slice_update`s.
        // Decode-graph steps keep the per-block writes and their structure
        // notes.
        if last_block > first_block
            && !crate::step_graph::structure_active()
            && self.pool_meta[layer_idx].is_some_and(|meta| {
                meta.n_kv_heads == n_kv_heads && meta.head_dim == head_dim && meta.dtype == k_dtype
            })
        {
            return self
                .write_prefill_runs(state, layer_idx, k_prefill, v_prefill, first_abs, last_abs);
        }

        for block_index in first_block..=last_block {
            let block_start_abs = block_index as i32 * block_size;
            let slot_start = (first_abs.max(block_start_abs) - block_start_abs) as usize;
            let abs_begin = first_abs.max(block_start_abs);
            let abs_end = last_abs.min(block_start_abs + block_size);
            let n_slots = abs_end - abs_begin;
            if n_slots <= 0 {
                continue;
            }
            let tok_start = abs_begin - first_abs;
            let tok_end = tok_start + n_slots;

            // Copy-on-write the target block if a sibling sequence still shares
            // it (only ever the partial prefix tail; fresh append blocks have
            // refcount 1 and skip this).
            let layer = &mut state.layers[layer_idx];
            let slot = block_index.checked_sub(layer.block_base).ok_or_else(|| {
                format!(
                    "PagedBlockPool::write_prefill: block {block_index} on layer {layer_idx} is before the live table"
                )
            })?;
            let block_id = layer.block_ids[slot];
            let target_id = if self.refcount(block_id) > 1 {
                let fresh = self.copy_on_write_block(layer_idx, block_id)?;
                state.layers[layer_idx].block_ids[slot] = fresh;
                fresh
            } else {
                block_id
            };

            // Slice the [1, H, n_slots, D] window out of the prefill tensors.
            let starts = [0, 0, tok_start, 0];
            let stops = [1, n_kv_heads, tok_end, head_dim];
            let k_slice = ffi::slice(k_prefill, &starts, &stops);
            let v_slice = ffi::slice(v_prefill, &starts, &stops);

            self.write_block(target_id, layer_idx, slot_start, &k_slice, &v_slice)?;
        }
        Ok(())
    }

    /// Queue every pool slab for evaluation. A prefill's slab writes are not
    /// inputs of its logits, so evaluating the logits leaves them lazy and
    /// the next decode step would evaluate them: that step then walks a
    /// graph no captured decode graph matches and runs eagerly (46 ms on a
    /// B200 serving Gemma 4 31B, against 7.3 ms replayed; Report Step 49).
    /// Slabs already evaluated cost nothing.
    ///
    /// Used by: `Engine::prefill`.
    pub fn schedule_slab_writes(&self) {
        let slabs: Vec<*const MlxArray> = self
            .pool_k
            .iter()
            .chain(self.pool_v.iter())
            .flatten()
            .filter(|slab| !slab.is_null())
            .map(|slab| slab.as_ref().expect("checked non-null") as *const MlxArray)
            .collect();
        if !slabs.is_empty() {
            // SAFETY: every pointer refers to a slab owned by `self`, which
            // outlives the call; `async_eval_all` only reads them.
            unsafe { ffi::async_eval_all(&slabs) };
        }
    }

    /// Evaluate the slabs of `layers` and wait for them, reporting a failure
    /// instead of aborting.
    ///
    /// This first waits for the work already submitted, such as a decode step.
    /// While that runs it holds every slab it reads, so each pending
    /// `slice_update` would copy a whole slab (#4374). Afterwards MLX writes a
    /// slab in place exactly when nothing else refers to it, and an unevaluated
    /// reader still gets its copy: the wait changes the cost, never a value.
    /// It takes no extra time, because the writes would queue behind that work.
    /// MLX reports a failure of that work here, and only once. A caller that
    /// must tell it from a failure of the writes waits for the work first.
    ///
    /// Used by: the decode role's handoff import
    /// (`BatchScheduler::step_handoff_import`)
    pub fn try_eval_layers(&self, layers: std::ops::RangeInclusive<usize>) -> Result<(), String> {
        let slabs: Vec<&MlxArray> = [&self.pool_k, &self.pool_v]
            .into_iter()
            .flat_map(|side| side.get(layers.clone()).unwrap_or_default())
            .flatten()
            .filter_map(|slab| slab.as_ref())
            .collect();
        ffi::try_synchronize_default().map_err(|e| e.what().to_string())?;
        crate::try_eval_all(&slabs).map_err(|e| e.what().to_string())
    }

    /// [`Self::write_prefill`]'s multi-block span written as runs: blocks
    /// whose rows follow each other in one slab form one contiguous range of
    /// the slab's token-row view (`[slab_blocks * block_size, Hkv, D]`), and
    /// each range takes one `slice_update` per side. A fresh prefill's blocks
    /// usually get consecutive rows, so a layer costs one or two writes
    /// rather than one per block. The bookkeeping per block (copy-on-write of
    /// a shared block, the row assignment) is the per-block path's, and so
    /// are the stored bytes and the copying semantics. Expects the span sized
    /// by `presize_for_span` and the pool geometry checked by the caller.
    fn write_prefill_runs(
        &mut self,
        state: &mut PagedSequenceState,
        layer_idx: usize,
        k_prefill: &MlxArray,
        v_prefill: &MlxArray,
        first_abs: i32,
        last_abs: i32,
    ) -> Result<(), String> {
        let block_size = self.layout.block_size as i32;
        let n_new = last_abs - first_abs;
        let first_block = (first_abs / block_size) as usize;
        let last_block = ((last_abs - 1) / block_size) as usize;
        self.sort_free_rows(layer_idx);
        // (slab, first token row in the slab, first prefill token, length)
        let mut runs: Vec<(usize, i32, i32, i32)> = Vec::new();
        for block_index in first_block..=last_block {
            let block_start_abs = block_index as i32 * block_size;
            let abs_begin = first_abs.max(block_start_abs);
            let abs_end = last_abs.min(block_start_abs + block_size);
            if abs_end <= abs_begin {
                continue;
            }
            let layer = &mut state.layers[layer_idx];
            let slot = block_index.checked_sub(layer.block_base).ok_or_else(|| {
                format!(
                    "PagedBlockPool::write_prefill: block {block_index} on layer {layer_idx} is before the live table"
                )
            })?;
            let block_id = layer.block_ids[slot];
            let target_id = if self.refcount(block_id) > 1 {
                let fresh = self.copy_on_write_block(layer_idx, block_id)?;
                state.layers[layer_idx].block_ids[slot] = fresh;
                fresh
            } else {
                block_id
            };
            let row = self.assign_row(target_id, layer_idx)?;
            let (slab, row_in_slab) = self.slab_coords(layer_idx, row);
            let dst = row_in_slab * block_size + (abs_begin - block_start_abs);
            let src = abs_begin - first_abs;
            let len = abs_end - abs_begin;
            match runs.last_mut() {
                Some(run) if run.0 == slab && run.1 + run.3 == dst && run.2 + run.3 == src => {
                    run.3 += len;
                }
                _ => runs.push((slab, dst, src, len)),
            }
        }
        // `[n_new, Hkv, D]`: one token row per prefill token.
        let k_shape = ffi::array_shape(k_prefill);
        let (n_kv_heads, head_dim) = (k_shape[1], k_shape[3]);
        let rows_of = |a: &MlxArray| {
            ffi::reshape(
                &ffi::transpose_axes(a, &[0, 2, 1, 3]),
                &[n_new, n_kv_heads, head_dim],
            )
        };
        let (k_rows, v_rows) = (rows_of(k_prefill), rows_of(v_prefill));
        for (slab, dst, src, len) in runs {
            for (pool, rows) in [(&mut self.pool_k, &k_rows), (&mut self.pool_v, &v_rows)] {
                let upd = if len == n_new {
                    None
                } else {
                    Some(ffi::slice(
                        rows,
                        &[src, 0, 0],
                        &[src + len, n_kv_heads, head_dim],
                    ))
                };
                let upd: &MlxArray = upd.as_deref().unwrap_or(rows);
                let old = std::mem::replace(&mut pool[layer_idx][slab], UniquePtr::null());
                let shape = ffi::array_shape(&old);
                let flat = ffi::reshape(&old, &[shape[0] * shape[1], shape[2], shape[3]]);
                drop(old);
                let written =
                    ffi::slice_update(&flat, upd, &[dst, 0, 0], &[dst + len, n_kv_heads, head_dim]);
                drop(flat);
                // A run that covers the whole slab makes MLX's `slice_update`
                // return the update itself, here a transposed view of the
                // prefill keys or values. The slab must own row-contiguous
                // storage: the in-place decode writes (`inplace_scatter_rows`,
                // `inplace_slice_write`) adopt its buffer and index it by row.
                let written = if len == shape[0] * shape[1] {
                    ffi::contiguous(&written, false)
                } else {
                    written
                };
                pool[layer_idx][slab] = ffi::reshape(&written, &shape);
            }
        }
        Ok(())
    }

    /// Ensure the layer's pool tensors can hold every span block in
    /// `first_block..=last_block` of `state` without incremental growth.
    ///
    /// Counts the span blocks that still need a physical row, nets out the
    /// reusable free rows, and either allocates the pool at the right size
    /// (first write to the layer) or grows it once. [`Self::assign_row`]
    /// keeps its grow fallback for rows minted outside the span (e.g. a
    /// copy-on-write fork), so undershooting here stays correct.
    #[allow(clippy::too_many_arguments)]
    fn presize_for_span(
        &mut self,
        state: &PagedSequenceState,
        layer_idx: usize,
        first_block: usize,
        last_block: usize,
        n_kv_heads: i32,
        head_dim: i32,
        dtype: i32,
    ) -> Result<(), String> {
        let mut unassigned = 0usize;
        for block_index in first_block..=last_block {
            let Some(block_id) = state.layers[layer_idx].block_at(block_index) else {
                continue;
            };
            if !self.block_rows[layer_idx].contains_key(&block_id) {
                unassigned += 1;
            }
        }
        let minted = unassigned.saturating_sub(self.free_rows[layer_idx].len());
        if minted == 0 {
            return Ok(());
        }
        let target = self.next_row[layer_idx].saturating_add(minted);
        match self.pool_meta[layer_idx] {
            Some(meta) if target <= meta.capacity_blocks => Ok(()),
            Some(_) => self.ensure_layer_capacity(layer_idx, target),
            None => self.create_layer_pool(layer_idx, target, n_kv_heads, head_dim, dtype),
        }
    }

    /// Copy the current contents of `src_block_id` into a freshly acquired block
    /// on the same layer and return the new block id. Used by [`write_prefill`]
    /// to fork a shared partial tail block before mutating it (copy-on-write).
    ///
    /// The source's full `[block_size, n_kv_heads, head_dim]` K and V slabs are
    /// sliced out of the layer's pool tensors and written into the fresh block
    /// at `slot_start = 0`, so the new block is a byte-identical copy (the
    /// caller then overwrites only the divergent suffix slots). The new block
    /// starts at refcount 1; the caller is responsible for releasing the
    /// reference to the shared original.
    fn copy_on_write_block(
        &mut self,
        layer_idx: usize,
        src_block_id: PagedBlockId,
    ) -> Result<PagedBlockId, String> {
        let meta = self.pool_meta[layer_idx].ok_or_else(|| {
            format!(
                "PagedBlockPool::copy_on_write_block: layer {layer_idx} has no pool tensors to copy from"
            )
        })?;
        let src_row = *self.block_rows[layer_idx]
            .get(&src_block_id)
            .ok_or_else(|| {
                format!(
                    "PagedBlockPool::copy_on_write_block: shared block {src_block_id} on layer {layer_idx} has no pool row (was it written?)"
                )
            })?;
        let (slab_i, row_in_slab) = self.slab_coords(layer_idx, src_row);
        let block_size = self.layout.block_size as i32;

        // Slice the source row's [block_size, H, D] slab out of K and V (the
        // bare layout-A slab write_block accepts via its 3D convention).
        let slab = |pool: &MlxArray| -> UniquePtr<MlxArray> {
            let row = ffi::slice(
                pool,
                &[row_in_slab, 0, 0, 0],
                &[row_in_slab + 1, block_size, meta.n_kv_heads, meta.head_dim],
            );
            ffi::reshape(&row, &[block_size, meta.n_kv_heads, meta.head_dim])
        };
        let k_slab = slab(&self.pool_k[layer_idx][slab_i]);
        let v_slab = slab(&self.pool_v[layer_idx][slab_i]);

        let fresh = self.acquire_block(layer_idx)?;
        self.write_block(fresh, layer_idx, 0, &k_slab, &v_slab)?;
        // Drop this sequence's reference to the shared original; the sibling
        // that still owns it keeps it alive.
        self.release_block(src_block_id)?;
        Ok(fresh)
    }

    /// Read one block's full `[block_size, n_kv_heads, head_dim]` K and V slabs
    /// out of the layer's physical pool tensors, for distributed transfer (#125).
    ///
    /// Mirrors the slab-read in [`Self::copy_on_write_block`]: it resolves the
    /// block's physical row, slices the `[1, block_size, n_kv_heads, head_dim]`
    /// window out of `pool_k`/`pool_v`, and reshapes each to the bare layout-A
    /// `[block_size, n_kv_heads, head_dim]` slab that [`Self::write_block`]
    /// accepts. The WHOLE block (including any trailing padding slots) is
    /// returned, so a decode node can reconstruct a byte-identical block via
    /// [`Self::write_block`].
    pub fn read_block_contents(
        &self,
        block_id: PagedBlockId,
        layer_idx: usize,
    ) -> Result<(UniquePtr<MlxArray>, UniquePtr<MlxArray>), String> {
        self.validate_layer(layer_idx)?;
        let meta = self.pool_meta[layer_idx].ok_or_else(|| {
            format!(
                "PagedBlockPool::read_block_contents: layer {layer_idx} has no pool tensors to read from"
            )
        })?;
        let src_row = *self.block_rows[layer_idx].get(&block_id).ok_or_else(|| {
            format!(
                "PagedBlockPool::read_block_contents: block {block_id} on layer {layer_idx} has no pool row (never written)"
            )
        })?;
        let (slab_i, row_in_slab) = self.slab_coords(layer_idx, src_row);
        let block_size = self.layout.block_size as i32;

        // Slice the source row's [block_size, H, D] slab out of K and V (the bare
        // layout-A slab convention `write_block` accepts).
        let slab = |pool: &MlxArray| -> UniquePtr<MlxArray> {
            let window = ffi::slice(
                pool,
                &[row_in_slab, 0, 0, 0],
                &[row_in_slab + 1, block_size, meta.n_kv_heads, meta.head_dim],
            );
            ffi::reshape(&window, &[block_size, meta.n_kv_heads, meta.head_dim])
        };
        let k_slab = slab(&self.pool_k[layer_idx][slab_i]);
        let v_slab = slab(&self.pool_v[layer_idx][slab_i]);
        Ok((k_slab, v_slab))
    }

    /// Acquire a fresh block on `layer_idx` and write `k_block`/`v_block` (bare
    /// layout-A `[block_size, n_kv_heads, head_dim]` slabs, as produced by
    /// [`Self::read_block_contents`]) into it at slot 0. The returned block
    /// starts at refcount 1. Only for tests: a decode node takes all blocks of a
    /// transfer first (`CachePool::begin_paged_restore`).
    #[cfg(test)]
    pub fn acquire_and_write_block(
        &mut self,
        layer_idx: usize,
        k_block: &MlxArray,
        v_block: &MlxArray,
    ) -> Result<PagedBlockId, String> {
        let id = self.acquire_block(layer_idx)?;
        if let Err(e) = self.write_block(id, layer_idx, 0, k_block, v_block) {
            // `acquire_block` already minted the block; if the write fails (e.g.
            // a malformed or oversized transferred slab on the #125 restore
            // path), release it so a failed write never leaks a pool block.
            let _ = self.release_block(id);
            return Err(e);
        }
        Ok(id)
    }

    /// Gather the visible K/V window for one layer of a sequence into the
    /// SDPA-ready shape `[1, n_kv_heads, visible_len, head_dim]`.
    ///
    /// Builds the physical-row index array from the layer's `block_ids` (in
    /// block-table order — works for fragmented / out-of-order rows), takes
    /// those rows out of the pool on axis 0, flattens the block dimension,
    /// slices the visible window `[logical_start, len)` (dropping any trimmed
    /// prefix and trailing padding), and transposes into the fused-SDPA layout.
    /// The result is byte-identical to the equivalent dense contiguous buffer's
    /// visible slice. Returns `Ok(None)` when the layer has no visible tokens
    /// or no pool storage yet.
    pub fn gather_visible(
        &self,
        state: &PagedSequenceState,
        layer_idx: usize,
    ) -> Result<Option<GatheredKv>, String> {
        let layer = state.layer(layer_idx).ok_or_else(|| {
            format!(
                "PagedBlockPool::gather_visible: layer {layer_idx} out of range for {} layers",
                state.layers.len()
            )
        })?;
        let visible_len = layer.visible_len();
        if visible_len == 0 || layer.block_ids.is_empty() {
            return Ok(None);
        }

        if self.pool_meta.get(layer_idx).copied().flatten().is_none()
            || self.pool_k[layer_idx].is_empty()
            || self.pool_v[layer_idx].is_empty()
        {
            return Ok(None);
        }
        let meta =
            self.pool_meta[layer_idx].expect("pool_meta present whenever pool slabs are allocated");

        // Map each block id (in block-table order) to its physical row.
        let mut rows = Vec::with_capacity(layer.block_ids.len());
        for block_id in &layer.block_ids {
            let row = *self.block_rows[layer_idx].get(block_id).ok_or_else(|| {
                format!(
                    "PagedBlockPool::gather_visible: block {block_id} on layer {layer_idx} has no pool row (was it written?)"
                )
            })?;
            rows.push(row);
        }

        let block_size = self.layout.block_size as i32;
        let n_blocks = rows.len() as i32;
        // Positions relative to the first live block (`block_base`): a
        // window-bounded layer no longer holds the blocks before it.
        let base = (layer.block_base * self.layout.block_size) as i32;
        let logical_start = layer.logical_start as i32 - base;
        let len = layer.len as i32 - base;
        if logical_start < 0 || len > n_blocks * block_size {
            return Err(format!(
                "PagedBlockPool::gather_visible: layer {layer_idx} window [{}, {}) is outside its live blocks [{base}, {})",
                layer.logical_start,
                layer.len,
                base + n_blocks * block_size
            ));
        }

        // Gather the block rows in block-table order. With one slab this is a
        // single `take`; across slabs (#235) the row list is split into
        // maximal same-slab runs, each run gathered from its slab, and the
        // per-run results concatenated in order. Rows are assigned mostly
        // monotonically, so a sequence spans about one run per slab; the
        // concat output copy is the same magnitude as the gather copy this
        // path always materialized.
        let per_slab = self.layer_slab_blocks(layer_idx);
        let gather_rows = |slabs: &[UniquePtr<MlxArray>]| -> UniquePtr<MlxArray> {
            let mut parts: Vec<UniquePtr<MlxArray>> = Vec::new();
            let mut i = 0usize;
            while i < rows.len() {
                let slab_i = rows[i] / per_slab;
                let mut local: Vec<i32> = Vec::new();
                let mut j = i;
                while j < rows.len() && rows[j] / per_slab == slab_i {
                    local.push((rows[j] % per_slab) as i32);
                    j += 1;
                }
                let idx = crate::step_inputs::stage_i32_tail(&local, &[local.len() as i32]);
                parts.push(ffi::take(&slabs[slab_i], &idx, 0));
                i = j;
            }
            if parts.len() == 1 {
                parts.pop().expect("non-empty rows imply one part")
            } else {
                let ptrs: Vec<*const MlxArray> =
                    parts.iter().map(|p| &**p as *const MlxArray).collect();
                unsafe { ffi::concatenate(&ptrs, 0) }
            }
        };

        let gather = |slabs: &[UniquePtr<MlxArray>]| -> UniquePtr<MlxArray> {
            // [n_blocks, block_size, H, D]
            let gathered = gather_rows(slabs);
            // [n_blocks * block_size, H, D]
            let flat = ffi::reshape(
                &gathered,
                &[n_blocks * block_size, meta.n_kv_heads, meta.head_dim],
            );
            // [visible_len, H, D] — drop trimmed prefix and trailing padding.
            let window = ffi::slice(
                &flat,
                &[logical_start, 0, 0],
                &[len, meta.n_kv_heads, meta.head_dim],
            );
            // [1, visible_len, H, D]
            let batched = ffi::reshape(
                &window,
                &[1, len - logical_start, meta.n_kv_heads, meta.head_dim],
            );
            // [1, H, visible_len, D]
            ffi::transpose_axes(&batched, &[0, 2, 1, 3])
        };

        let k = gather(&self.pool_k[layer_idx]);
        let v = gather(&self.pool_v[layer_idx]);
        // An FP8 pool hands SDPA the dequantized window (issue #3666).
        let k = self.decode_kv(layer_idx, &k, false).unwrap_or(k);
        let v = self.decode_kv(layer_idx, &v, true).unwrap_or(v);
        Ok(Some((k, v)))
    }

    /// The layer's K and V pool tensors when it occupies exactly one slab.
    ///
    /// Both fused decode kernels (v1 and v2) read one contiguous pool buffer
    /// per side, so a layer that has grown past a single slab (#235) cannot be
    /// handed over at all; `None` is the decline signal every caller answers by
    /// falling back to the gather path. `None` also covers a layer whose pool
    /// storage has not been allocated yet.
    ///
    /// Public so that the paged decode v2 correctness harness under
    /// `examples/` can drive the kernels directly against a synthetic pool.
    #[must_use]
    pub fn single_slab_tensors(&self, layer_idx: usize) -> Option<(&MlxArray, &MlxArray)> {
        match (
            self.pool_k.get(layer_idx).map(Vec::as_slice),
            self.pool_v.get(layer_idx).map(Vec::as_slice),
        ) {
            (Some([k]), Some([v])) => Some((k, v)),
            _ => None,
        }
    }

    /// CSR page-table view of `states` for one layer (issue #898).
    ///
    /// This is the metadata the v2 decode kernels consume in place of v1's
    /// `rows` / `row_offsets` / `logical_starts` / `visible_lens` quadruple; see
    /// [`crate::cache::paged_csr`] for the layout and why it carries a
    /// `first_page_offset`. Only pages holding visible tokens are emitted, and
    /// shared (refcounted) blocks resolve to the same physical row in every
    /// request that references them.
    ///
    /// Pure metadata: no MLX arrays are built here, so a caller may cache the
    /// view across decode steps for as long as the batch composition and the
    /// block tables are unchanged.
    pub fn paged_csr_view(
        &self,
        states: &[&PagedSequenceState],
        layer_idx: usize,
    ) -> Result<crate::cache::paged_csr::PagedCsrView, String> {
        let mut layers: Vec<&PagedLayerState> = Vec::with_capacity(states.len());
        for state in states {
            layers.push(state.layer(layer_idx).ok_or_else(|| {
                format!(
                    "PagedBlockPool::paged_csr_view: layer {layer_idx} out of range for {} layers",
                    state.layers.len()
                )
            })?);
        }
        let rows = self.block_rows.get(layer_idx);
        crate::cache::paged_csr::build_paged_csr_view(self.layout.block_size, &layers, |block_id| {
            rows.and_then(|map| map.get(&block_id).copied())
        })
    }

    /// Paged decode v2 over the pool: CSR page table, cross-CTA split-KV, and
    /// the variable-length merge (issue #898).
    ///
    /// The v2 counterpart of [`Self::paged_decode_fused`], with the same
    /// contract: `q` is `[B, Hq, 1, head_dim]`, `states[b]` is sequence b's
    /// per-layer state, and the result is `[B, Hq, 1, head_dim]` in `q`'s
    /// dtype. Returns `None` whenever v2 cannot serve the shape (multi-slab
    /// layer, no visible tokens, or a geometry the kernel declines), which the
    /// caller answers by falling back to v1 or to gather.
    ///
    /// Reachable only through [`Self::paged_decode_fused`] under
    /// `MLXCEL_PAGED_ATTENTION_V2=1`, or directly by the correctness harness.
    /// Production dispatch is issue #899.
    pub fn paged_decode_fused_v2(
        &self,
        q: &MlxArray,
        states: &[&PagedSequenceState],
        layer_idx: usize,
        scale: f32,
    ) -> Result<Option<UniquePtr<MlxArray>>, String> {
        // Same single-slab restriction as v1: both kernels read one contiguous
        // pool buffer per side, so a layer that has grown past one slab (#235)
        // is declined rather than stitched.
        let Some((pool_k, pool_v)) = self.single_slab_tensors(layer_idx) else {
            return Ok(None);
        };

        let view = self.paged_csr_view(states, layer_idx)?;
        if !view.any_visible() {
            return Ok(None);
        }

        // The kernels read Q and emit their output in f32 deterministically
        // (they never re-specialise by dtype). Cast Q in and the result back to
        // Q's dtype so v2 is directly comparable with v1 and with gather.
        let q_dtype = ffi::array_dtype(q);
        let q_f32 = if q_dtype == crate::dtype::FLOAT32 {
            None
        } else {
            Some(ffi::astype(q, crate::dtype::FLOAT32))
        };
        let q_in: &MlxArray = q_f32.as_deref().unwrap_or(q);

        let (scale, v_scale) = self.fused_scales(layer_idx, scale);
        let Some(out_f32) = crate::paged_v2::run_decode_v2(q_in, pool_k, pool_v, &view, scale)?
        else {
            return Ok(None);
        };
        let out_f32 = paged_fp8::apply_v_scale(out_f32, v_scale);
        let out = if q_dtype == crate::dtype::FLOAT32 {
            out_f32
        } else {
            ffi::astype(&out_f32, q_dtype)
        };
        Ok(Some(out))
    }

    /// Production paged decode for a whole batch (issue #899).
    ///
    /// This is the entry point the server's pool-backed batched decode takes,
    /// replacing the per-sequence `gather_visible` + dense SDPA loop that ADR
    /// 0001 measured as the paged decode hot path. It differs from
    /// [`Self::paged_decode_fused_v2`] in three ways, all of which are what
    /// makes it usable on a hot path rather than in a harness:
    ///
    /// 1. **It caches.** The CSR page table is kept per layer and the chunk
    ///    plan per batch, keyed by [`Self::block_epoch`] plus a per-request
    ///    fingerprint (see [`crate::paged_v2::plan_cache`]). A decode step that
    ///    does not cross a page boundary refreshes O(batch) scalars instead of
    ///    resolving O(pages) block ids.
    /// 2. **It applies the dispatch policy.** [`crate::paged_v2::dispatch`]
    ///    keeps small launches on the gather path, because #898 measured v2
    ///    losing to gather for a single request at 1024 tokens of context.
    /// 3. **It says what it did.** The returned
    ///    [`PagedDecodeOutcome`](crate::paged_v2::PagedDecodeOutcome) carries
    ///    the decision and the numbers behind it, so the caller can surface it
    ///    at whatever level makes it visible. It is a value rather than a log
    ///    line because the first cut of this used `tracing::debug!` and a whole
    ///    production benchmark sweep then compared gather against gather
    ///    without anything saying so.
    ///
    /// `q` is `[B, Hq, 1, head_dim]`, `states[b]` is sequence `b`'s per-layer
    /// state, and `Ok((Some(out), _))` is `[B, Hq, 1, head_dim]` in `q`'s dtype.
    /// `Ok((None, outcome))` is the caller's signal to run the gather path, and
    /// `outcome` says why.
    pub fn paged_decode_batched(
        &mut self,
        q: &MlxArray,
        states: &[&PagedSequenceState],
        layer_idx: usize,
        scale: f32,
    ) -> Result<
        (
            Option<UniquePtr<MlxArray>>,
            crate::paged_v2::PagedDecodeOutcome,
        ),
        String,
    > {
        let floor = crate::paged_v2::active_required_visible_tokens(states.len());
        self.paged_decode_batched_with_floor(q, states, layer_idx, scale, floor)
    }

    /// [`Self::paged_decode_batched`] with the caller's visible-token floor in
    /// place of the batch-size policy. A scheduler-owned single row passes 0:
    /// its keys live only in the pool, so the alternative to the fused read is
    /// a gather that copies the whole visible range every step (issue #3256).
    pub fn paged_decode_batched_with_floor(
        &mut self,
        q: &MlxArray,
        states: &[&PagedSequenceState],
        layer_idx: usize,
        scale: f32,
        floor: usize,
    ) -> Result<
        (
            Option<UniquePtr<MlxArray>>,
            crate::paged_v2::PagedDecodeOutcome,
        ),
        String,
    > {
        let (output, outcome) = self.dispatch_batched(q, states, layer_idx, scale, floor)?;
        trace::batched(self, states, layer_idx, &outcome);
        Ok((output, outcome))
    }

    fn dispatch_batched(
        &mut self,
        q: &MlxArray,
        states: &[&PagedSequenceState],
        layer_idx: usize,
        scale: f32,
        floor: usize,
    ) -> Result<
        (
            Option<UniquePtr<MlxArray>>,
            crate::paged_v2::PagedDecodeOutcome,
        ),
        String,
    > {
        use crate::paged_v2::{PagedDecodeOutcome, PagedV2Dispatch, select_paged_v2_dispatch};

        // Both fused paths end in the paged-attention kernels, which have
        // Metal, CUDA and HIP ports. On a backend without them the launch
        // would be refused, so decline before planning and let the caller's
        // gather-then-SDPA fallback serve the step (issue #1803). The
        // predicate reads the kernels' own port tables, which is how the HIP
        // ports (#2068) turned this path on for ROCm with no edit here.
        if !crate::ffi::paged_attention_kernels_available() {
            return Ok((
                None,
                PagedDecodeOutcome::NotServable(
                    "the GPU backend has no fused paged-attention kernel port",
                ),
            ));
        }

        // Same single-slab restriction as v1 and as `paged_decode_fused_v2`:
        // both kernels read one contiguous pool buffer per side, so a layer
        // grown past one slab (#235) is declined rather than stitched. This is
        // the decline that silently disables the whole fused path when the slab
        // is sized below the served working set, so it names the knob.
        if self.single_slab_tensors(layer_idx).is_none() {
            return Ok((
                None,
                PagedDecodeOutcome::MultiSlab {
                    k_slabs: self.pool_k.get(layer_idx).map_or(0, Vec::len),
                    v_slabs: self.pool_v.get(layer_idx).map_or(0, Vec::len),
                    slab_blocks: self.layer_slab_blocks(layer_idx),
                },
            ));
        }

        let mut layers: Vec<&PagedLayerState> = Vec::with_capacity(states.len());
        for state in states {
            layers.push(state.layer(layer_idx).ok_or_else(|| {
                format!(
                    "PagedBlockPool::paged_decode_batched: layer {layer_idx} out of range for {} layers",
                    state.layers.len()
                )
            })?);
        }

        let (batch, geometry) = {
            let (pool_k, _) = self.single_slab_tensors(layer_idx).expect("checked above");
            crate::paged_v2::geometry_from_shapes(q, pool_k)?
        };
        if batch != states.len() {
            return Err(format!(
                "PagedBlockPool::paged_decode_batched: q batch {batch} disagrees with {} states",
                states.len()
            ));
        }
        if let Err(reason) = geometry.check() {
            return Ok((None, PagedDecodeOutcome::UnservableGeometry(reason)));
        }

        let epoch = self.block_epoch;
        let page_size = self.layout.block_size;
        let target = crate::paged_v2::device_target_ctas();

        // The cache is a disjoint field, but the view builder needs `&self`.
        // Move it out for the duration so both borrows are independent, and put
        // it back unconditionally (including on the error path) so a failed
        // build never loses the other layers' entries.
        let mut cache = std::mem::take(&mut self.decode_v2_cache);
        let key = crate::paged_v2::DecodeBatchKey {
            layer_idx,
            epoch,
            page_size,
            layers: &layers,
            geometry: &geometry,
        };
        // Resolve the page table first and decide from it, then build the plan
        // only if the fused path is actually going to run. A declined launch
        // must not pay for the chunk search, and keeping the two steps separate
        // is what makes the plan-rebuild counter mean "the fused path ran".
        let view_built = cache.ensure_view(&key, || self.paged_csr_view(states, layer_idx));

        let decision = match &view_built {
            Ok(()) => {
                let view = cache
                    .view(layer_idx)
                    .expect("ensure_view populated the entry");
                let visible_tokens: usize =
                    view.seq_lens.iter().map(|&len| len.max(0) as usize).sum();
                if !view.any_visible() {
                    Err(PagedDecodeOutcome::NoVisibleTokens)
                } else {
                    let policy = select_paged_v2_dispatch(visible_tokens, floor);
                    match crate::layers::resolve_paged_v2_dispatch(|| policy) {
                        PagedV2Dispatch::V2 => Ok((visible_tokens, view.page_counts())),
                        // A gather decision the policy also made is the floor;
                        // a gather decision it did not make is the kill switch,
                        // which is the only other thing
                        // `resolve_paged_v2_dispatch` can do.
                        PagedV2Dispatch::Gather if policy == PagedV2Dispatch::Gather => {
                            Err(PagedDecodeOutcome::BelowFloor {
                                batch,
                                visible_tokens,
                                floor,
                            })
                        }
                        PagedV2Dispatch::Gather => Err(PagedDecodeOutcome::KillSwitch),
                    }
                }
            }
            Err(reason) => Err(PagedDecodeOutcome::ViewFailed(reason.clone())),
        };

        let launched: Result<Option<UniquePtr<MlxArray>>, String>;
        let outcome: PagedDecodeOutcome;
        match decision {
            Ok((visible_tokens, page_counts)) => {
                // A decode-graph step (issue #3668) plans for its page tier,
                // so the launch has the same chunk arrays, grid and output
                // shapes on every step of the tier.
                let uniform = crate::step_graph::structure_active().then(|| {
                    let max_pages = page_counts.iter().copied().max().unwrap_or(0);
                    crate::paged_v2::PagedDecodePlan::uniform(
                        geometry,
                        page_counts.len(),
                        crate::paged_v2::tier_pages(max_pages),
                        target,
                    )
                });
                if uniform.is_none() {
                    cache.ensure_plan(&geometry, &page_counts, || {
                        crate::paged_v2::PagedDecodePlan::heuristic(geometry, &page_counts, target)
                    });
                }
                // Both accessors are shared borrows of the same cache, so they
                // coexist; the two mutations above have already finished.
                let view = cache.view(layer_idx).expect("populated above");
                let plan = match &uniform {
                    Some(plan) => plan,
                    None => cache.plan().expect("populated above"),
                };
                match plan.validate() {
                    Ok(()) => {
                        let (pool_k, pool_v) =
                            self.single_slab_tensors(layer_idx).expect("checked above");
                        // Cascade (#903) is tried first and only when it is both
                        // enabled and applicable; it degrades to the flat launch
                        // below through a *named* outcome rather than silently,
                        // so a benchmark arm can never measure flat while
                        // claiming cascade.
                        // The cascade kernels have no fp8 port: an FP8 pool
                        // always takes the flat launch (issue #3666).
                        // A decode-graph step keeps one launch shape, so it
                        // takes the flat launch too.
                        let cascade = if self.is_fp8() || uniform.is_some() {
                            None
                        } else {
                            cascade_candidate(view, geometry)
                        };
                        let (scale, v_scale) = self.fused_scales(layer_idx, scale);
                        match cascade {
                            Some(cascade) => {
                                match launch_cascade(
                                    q, pool_k, pool_v, &cascade, geometry, scale, target,
                                ) {
                                    Ok((out, stats)) => {
                                        outcome = PagedDecodeOutcome::FusedCascade {
                                            batch,
                                            members: cascade.members(),
                                            shared_pages: cascade.group.shared_pages,
                                            shared_tokens: cascade.shared_tokens(),
                                            prefix_chunks: stats.prefix_chunks,
                                            suffix_chunks: stats.suffix_chunks,
                                        };
                                        launched = Ok(Some(out));
                                    }
                                    Err(reason) => {
                                        outcome = PagedDecodeOutcome::CascadeFailed(reason);
                                        launched = launch_v2(q, pool_k, pool_v, view, plan, scale)
                                            .map(|out| {
                                                Some(paged_fp8::apply_v_scale(out, v_scale))
                                            });
                                    }
                                }
                            }
                            None => {
                                if self.is_fp8() {
                                    paged_fp8::log_fp8_fused_once(layer_idx, batch);
                                }
                                outcome = PagedDecodeOutcome::Fused {
                                    batch,
                                    visible_tokens,
                                    chunks: plan.num_chunks,
                                    merged: plan.needs_merge,
                                };
                                launched = launch_v2(q, pool_k, pool_v, view, plan, scale)
                                    .map(|out| Some(paged_fp8::apply_v_scale(out, v_scale)));
                            }
                        }
                    }
                    Err(reason) => {
                        outcome = PagedDecodeOutcome::PlanRejected(reason);
                        launched = Ok(None);
                    }
                }
            }
            Err(declined) => {
                outcome = declined;
                launched = Ok(None);
            }
        }
        self.decode_v2_cache = cache;
        launched.map(|out| (out, outcome))
    }

    /// Fused paged-attention decode over the pool via the native Metal kernel
    /// (epic #116 Phase 6, #123).
    ///
    /// Strategy (B) from ADR 0001: instead of gathering each sequence's visible
    /// KV into a contiguous tensor and calling SDPA (what
    /// [`Self::gather_visible`] feeds), this builds the flattened block-table
    /// metadata and hands the pool tensors straight to
    /// [`crate::paged_attention_decode`], which reads the scattered blocks
    /// inside the attention kernel with no gather copy.
    ///
    /// `q` is `[B, Hq, 1, head_dim]`; `states[b]` is sequence b's per-layer
    /// state (`states.len()` must equal `B`). Returns `[B, Hq, 1, head_dim]` in
    /// `q`'s dtype, or `None` when the layer's pool tensors are not yet
    /// allocated or no sequence has visible tokens (caller falls back to the
    /// gather path). The output is a drop-in for
    /// [`crate::layers::paged_decode_attention_pooled_fallback`].
    pub fn paged_decode_fused(
        &self,
        q: &MlxArray,
        states: &[&PagedSequenceState],
        layer_idx: usize,
        scale: f32,
    ) -> Result<Option<UniquePtr<MlxArray>>, String> {
        use trace::LibraryPath;
        let report = |path| trace::library(self, states, layer_idx, path);
        // Paged decode v2 (#898), off by default. `v2_enabled()` is one
        // `OnceLock` load, so with `MLXCEL_PAGED_ATTENTION_V2` unset nothing
        // below this line differs from the pre-#898 path: no v2 array is built
        // and neither v2 kernel is JIT-compiled. When v2 declines the shape it
        // returns `None` and the v1 path below runs unchanged.
        if crate::paged_v2::v2_enabled()
            && let Some(out) = self.paged_decode_fused_v2(q, states, layer_idx, scale)?
        {
            report(LibraryPath::V2);
            return Ok(Some(out));
        }

        // The v1 kernel has no fp8 port: an FP8 pool takes the gather path,
        // which dequantizes (issue #3666).
        if self.is_fp8() {
            report(LibraryPath::Unsupported);
            return Ok(None);
        }

        // The fused kernel reads one contiguous pool buffer per side. With
        // chunked slabs (#235) a layer that has grown past one slab cannot be
        // handed over as a single buffer, so decline and let the caller use
        // the gather fallback. The kernel is gated off by default (#123) and
        // single-slab layers (up to POOL_SLAB_BLOCKS rows) keep it available.
        let (pool_k, pool_v) = match (
            self.pool_k.get(layer_idx).map(Vec::as_slice),
            self.pool_v.get(layer_idx).map(Vec::as_slice),
        ) {
            (Some([k]), Some([v])) => (k, v),
            _ => {
                report(LibraryPath::Slabs);
                return Ok(None);
            }
        };

        // The CUDA launch places batch * query_heads in gridDim.z, which CUDA
        // caps at 65535 (Metal has no such cap). The limit is hit when the
        // graph is evaluated, not when the bridge call returns, so the
        // launcher's `Result` cannot report it; decline here and let the
        // caller take the gather fallback (#634 security review). Unreachable for the single-slab island's small
        // batches, kept as a guard for external library callers. The HIP port
        // (#2068) uses the same grid, so ROCm keeps the CUDA bound rather than
        // relying on a device-reported limit.
        if matches!(
            crate::layers::paged_decode_backend(),
            crate::layers::PagedDecodeBackend::Cuda | crate::layers::PagedDecodeBackend::Rocm
        ) {
            let q_shape = ffi::array_shape(q);
            let grid_z = i64::from(q_shape.first().copied().unwrap_or(0).max(0))
                * i64::from(q_shape.get(1).copied().unwrap_or(0).max(0));
            if grid_z > 65535 {
                report(LibraryPath::Unsupported);
                return Ok(None);
            }
        }
        let block_size = self.layout.block_size as i32;

        // Flatten every sequence's physical pool rows (block-table order) into
        // one `rows` array, with `row_offsets[b]` the start of sequence b.
        let mut rows: Vec<i32> = Vec::new();
        let mut row_offsets: Vec<i32> = Vec::with_capacity(states.len() + 1);
        let mut logical_starts: Vec<i32> = Vec::with_capacity(states.len());
        let mut visible_lens: Vec<i32> = Vec::with_capacity(states.len());
        row_offsets.push(0);

        let mut any_visible = false;
        for state in states {
            let layer = state.layer(layer_idx).ok_or_else(|| {
                format!(
                    "PagedBlockPool::paged_decode_fused: layer {layer_idx} out of range for {} layers",
                    state.layers.len()
                )
            })?;
            if layer.visible_len() > 0 {
                any_visible = true;
            }
            // Same front/back asymmetry guard as `gather_visible`: a slid
            // sequence whose `len` outruns its retained blocks would read past
            // the block table.
            let n_blocks = layer.block_ids.len() as i32;
            let base = (layer.block_base * self.layout.block_size) as i32;
            if layer.len as i32 - base > n_blocks * block_size
                || (layer.logical_start as i32) < base
            {
                return Err(format!(
                    "PagedBlockPool::paged_decode_fused: layer {layer_idx} window [{}, {}) is outside its live blocks",
                    layer.logical_start, layer.len
                ));
            }
            for block_id in &layer.block_ids {
                let row = *self.block_rows[layer_idx].get(block_id).ok_or_else(|| {
                    format!(
                        "PagedBlockPool::paged_decode_fused: block {block_id} on layer {layer_idx} has no pool row (was it written?)"
                    )
                })?;
                rows.push(row as i32);
            }
            row_offsets.push(rows.len() as i32);
            logical_starts.push(layer.logical_start as i32 - base);
            visible_lens.push(layer.visible_len() as i32);
        }

        if !any_visible {
            report(LibraryPath::Empty);
            return Ok(None);
        }

        let n_states = states.len() as i32;
        // Views of the persistent step-input buffer inside a CUDA decode step
        // (issue #3667), host-built arrays everywhere else.
        let rows_arr = crate::step_inputs::stage_i32_tail(&rows, &[rows.len() as i32]);
        let off_arr = crate::step_inputs::stage_i32(&row_offsets, &[n_states + 1]);
        let ls_arr = crate::step_inputs::stage_i32(&logical_starts, &[n_states]);
        let vl_arr = crate::step_inputs::stage_i32(&visible_lens, &[n_states]);

        // The kernel reads Q and writes its output in f32 deterministically (it
        // never re-specialises by dtype). Cast Q in and the result back to Q's
        // dtype so the fused path is byte-comparable with the gather fallback.
        let q_dtype = ffi::array_dtype(q);
        let q_f32 = if q_dtype == crate::dtype::FLOAT32 {
            None
        } else {
            Some(ffi::astype(q, crate::dtype::FLOAT32))
        };
        let q_in: &MlxArray = q_f32.as_deref().unwrap_or(q);

        // Launch-shape choice for the kernel's token-split axis (issue #906).
        // `0` means "use the C++ threadgroup-memory ceiling", which is the
        // pre-#906 behavior and what this returns whenever the autotuner is off
        // (the default) with no explicit `MLXCEL_PAGED_DECODE_SPLITS`.
        let q_shape = ffi::array_shape(q_in);
        let decode_shape = crate::autotune::ops::DecodeShape {
            batch: states.len(),
            q_heads: q_shape.get(1).copied().unwrap_or(0),
            kv_heads: ffi::array_shape(pool_k).get(2).copied().unwrap_or(0),
            head_dim: q_shape.get(3).copied().unwrap_or(0),
            context: visible_lens.iter().copied().max().unwrap_or(0).max(0) as usize,
        };
        let num_splits = crate::autotune::ops::resolve_num_splits(
            q_in,
            pool_k,
            pool_v,
            &rows_arr,
            &off_arr,
            &ls_arr,
            &vl_arr,
            scale,
            decode_shape,
        );

        let out_f32 = ffi::paged_attention_decode(
            q_in, pool_k, pool_v, &rows_arr, &off_arr, &ls_arr, &vl_arr, scale, num_splits,
        )
        .map_err(|e| format!("paged_attention_decode: {e}"))?;
        let out = if q_dtype == crate::dtype::FLOAT32 {
            out_f32
        } else {
            ffi::astype(&out_f32, q_dtype)
        };
        report(LibraryPath::V1);
        Ok(Some(out))
    }

    /// Sum of every allocated physical main-K/V pool tensor (K and V, all
    /// layers). Additive to the layout-derived scheduling budgets in
    /// `reserved_bytes`/`used_bytes`, which are unchanged.
    ///
    /// Used by: `CachePool::memory_usage_bytes` to reflect the true pool
    /// footprint once the live writer is wired (#120).
    pub fn pool_tensor_bytes(&self) -> usize {
        let sum = |pools: &[Vec<UniquePtr<MlxArray>>]| -> usize {
            pools
                .iter()
                .flat_map(|slabs| slabs.iter())
                .map(|a| ffi::array_nbytes(a))
                .sum()
        };
        sum(&self.pool_k) + sum(&self.pool_v)
    }

    /// Number of physical K slab tensors currently allocated for `layer_idx`
    /// (0 before the layer's first write, then one per [`POOL_SLAB_BLOCKS`]-row
    /// growth episode). The fused decode kernel reads one contiguous buffer per
    /// side, so it can only run while this is `<= 1` (see
    /// [`Self::paged_decode_fused`], which declines multi-slab layers). The
    /// adaptive selector in `crate::layers` keys on this so it never dispatches
    /// native for a layer the kernel would decline anyway.
    ///
    /// Used by: `crate::layers::paged_decode_attention_pooled` (adaptive
    /// native-kernel selector, #331).
    pub fn slab_count(&self, layer_idx: usize) -> usize {
        self.pool_k.get(layer_idx).map(Vec::len).unwrap_or(0)
    }

    /// Make [`Self::assign_row`] hand out the free rows of `layer_idx` in
    /// ascending order, for a write that merges consecutive rows.
    ///
    /// Freed rows are pushed in release order and popped last-in first-out,
    /// so a span drawing on rows a finished sequence released gets them in
    /// descending order and every block becomes its own run: 17 writes per
    /// layer and side for a 525-token prompt instead of one, about 8600
    /// copy launches for four admitted prompts on Gemma 4 31B and a 100 ms
    /// eager step after the prefill. Popping the smallest free row first
    /// (the list kept in descending order) hands the span ascending rows,
    /// so recycled rows that were contiguous merge again.
    ///
    /// Used by: `write_prefill_runs`, `write_blocks`
    fn sort_free_rows(&mut self, layer_idx: usize) {
        let free = &mut self.free_rows[layer_idx];
        if !free.is_sorted_by(|a, b| a >= b) {
            free.sort_unstable_by(|a, b| b.cmp(a));
        }
    }

    /// Resolve the physical pool row for `block_id` on `layer_idx`, assigning
    /// one lazily on first write (reusing a freed row when available) and
    /// appending pool slabs if the new row exceeds capacity.
    fn assign_row(&mut self, block_id: PagedBlockId, layer_idx: usize) -> Result<usize, String> {
        if let Some(&row) = self.block_rows[layer_idx].get(&block_id) {
            return Ok(row);
        }
        let (row, minted_row) = match self.free_rows[layer_idx].pop() {
            Some(row) => (row, false),
            None => {
                let row = self.next_row[layer_idx];
                self.next_row[layer_idx] += 1;
                (row, true)
            }
        };
        if row
            >= self.pool_meta[layer_idx]
                .map(|m| m.capacity_blocks)
                .unwrap_or(0)
            && let Err(err) = self.ensure_layer_capacity(layer_idx, row + 1)
        {
            // Give the row back so a later attempt (after the scheduler
            // reclaimed blocks) lands on the same row (issue #4314).
            if minted_row {
                self.next_row[layer_idx] -= 1;
            } else {
                self.free_rows[layer_idx].push(row);
            }
            return Err(err);
        }
        self.block_rows[layer_idx].insert(block_id, row);
        // A block that previously had no row now has one, so any cached CSR
        // page table built before this point may name a different row (#899).
        self.bump_block_epoch();
        Ok(row)
    }

    /// Ensure the layer can hold at least `min_capacity` rows by APPENDING
    /// fresh [`POOL_SLAB_BLOCKS`]-row slabs (#235).
    ///
    /// On planned slabs ([`Self::set_layer_slab_blocks`]) with a budget, an
    /// append that would take the slabs of all layers past it is refused with
    /// a `block budget exhausted` error ([`Self::check_slab_append`], issue
    /// #4314).
    ///
    /// Existing slabs are never reallocated or copied, so growth costs only
    /// the new slabs' allocation: no transient old+new pair (the #224
    /// mitigation this replaces) and no ladder of orphaned buffer sizes in
    /// the MLX cache. One call that appends counts as one growth episode.
    fn ensure_layer_capacity(
        &mut self,
        layer_idx: usize,
        min_capacity: usize,
    ) -> Result<(), String> {
        let meta = self.pool_meta[layer_idx].ok_or_else(|| {
            format!("PagedBlockPool::ensure_layer_capacity: layer {layer_idx} has no pool slabs")
        })?;
        if min_capacity <= meta.capacity_blocks {
            return Ok(());
        }
        let per_slab = self.layer_slab_blocks(layer_idx);
        let target_slabs = min_capacity.div_ceil(per_slab);
        let block_size = self.layout.block_size as i32;
        let shape = [per_slab as i32, block_size, meta.n_kv_heads, meta.head_dim];
        // The planned slabs are the KV memory the startup plan budgeted (issue
        // #3664), and one appended slab is a whole planned slab, so a miss
        // must not grow the pool past that budget (issue #4314).
        self.check_slab_append(layer_idx, target_slabs)?;
        self.log_planning_miss(layer_idx, min_capacity);
        while self.pool_k[layer_idx].len() < target_slabs {
            self.pool_k[layer_idx].push(ffi::zeros(&shape, meta.dtype));
            self.pool_v[layer_idx].push(ffi::zeros(&shape, meta.dtype));
        }
        self.pool_meta[layer_idx] = Some(PagedPoolMeta {
            capacity_blocks: target_slabs * per_slab,
            ..meta
        });
        self.grow_events += 1;
        Ok(())
    }

    fn assert_turbo_mode(&self, op: &str) -> Result<(), String> {
        if !self.layout.is_turbo_mode() {
            return Err(format!(
                "PagedBlockPool::{op}: pool cache_mode {:?} is not a Turbo4 variant",
                self.layout.cache_mode
            ));
        }
        Ok(())
    }

    /// Take a free block of `layer_idx`, or mint one within the budget.
    ///
    /// Used by: this pool's writes, `CachePool::begin_paged_restore`
    pub(super) fn acquire_block(&mut self, layer_idx: usize) -> Result<PagedBlockId, String> {
        self.validate_layer(layer_idx)?;
        if let Some(block_id) = self.free_lists[layer_idx].pop() {
            let record = self
                .blocks
                .get_mut(&block_id)
                .expect("free-list block must exist in registry");
            debug_assert_eq!(
                record.refcount, 0,
                "free-list block must have zero refcount"
            );
            record.refcount = 1;
            self.bump_block_epoch();
            return Ok(block_id);
        }

        // No freed block to reuse — minting a new one grows the pool, so it is
        // subject to the global block budget (opt-in; `None` = unbounded).
        if let Some(max) = self.block_budget
            && self.blocks.len() >= max
        {
            return Err(format!(
                "PagedBlockPool: block budget exhausted ({} of {max} blocks allocated)",
                self.blocks.len()
            ));
        }

        let block_id = PagedBlockId(self.next_block_id);
        self.next_block_id += 1;
        self.blocks
            .insert(block_id, PagedBlockRecord::new(layer_idx));
        self.minted_blocks[layer_idx] += 1;
        self.bump_block_epoch();
        Ok(block_id)
    }

    fn restore_block(&mut self, block_id: PagedBlockId, layer_idx: usize) -> Result<(), String> {
        self.validate_layer(layer_idx)?;

        if let Some(record) = self.blocks.get_mut(&block_id) {
            if record.layer_idx != layer_idx {
                return Err(format!(
                    "PagedBlockPool: restored block {block_id} belongs to layer {}, not {}",
                    record.layer_idx, layer_idx
                ));
            }
            if record.is_in_use() {
                return Err(format!(
                    "PagedBlockPool: restored block {block_id} is already marked in use"
                ));
            }
            if let Some(pos) = self.free_lists[layer_idx]
                .iter()
                .position(|candidate| *candidate == block_id)
            {
                self.free_lists[layer_idx].swap_remove(pos);
            }
            record.refcount = 1;
        } else {
            self.blocks
                .insert(block_id, PagedBlockRecord::new(layer_idx));
            self.minted_blocks[layer_idx] += 1;
        }

        self.next_block_id = self.next_block_id.max(block_id.as_u64().saturating_add(1));
        self.bump_block_epoch();
        Ok(())
    }

    fn validate_layer(&self, layer_idx: usize) -> Result<(), String> {
        if layer_idx >= self.layout.num_layers {
            return Err(format!(
                "PagedBlockPool: layer {layer_idx} out of range for {} layers",
                self.layout.num_layers
            ));
        }
        Ok(())
    }
}

/// Blocks a uniform per-layer demand can acquire (issue #2088): `n *
/// num_layers` for the largest `n` such that the layers in `free_per_layer`
/// can each take `n` blocks, using their own free blocks first and minting
/// the rest from the shared `headroom`. An empty `free_per_layer` (no layer
/// has minted a block yet) leaves only the headroom as the limit.
fn uniform_acquirable_blocks(
    free_per_layer: &[usize],
    headroom: usize,
    num_layers: usize,
) -> usize {
    if free_per_layer.is_empty() {
        return headroom;
    }
    // Blocks to mint so that every constrained layer holds `n` free blocks.
    let mint_cost = |n: usize| -> usize {
        free_per_layer
            .iter()
            .map(|&free| n.saturating_sub(free))
            .fold(0usize, usize::saturating_add)
    };
    // `mint_cost(hi + 1) > headroom` because the layer with the most free
    // blocks alone needs `headroom + 1` mints there.
    let mut lo = 0usize;
    let mut hi = free_per_layer
        .iter()
        .copied()
        .max()
        .unwrap_or(0)
        .saturating_add(headroom);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if mint_cost(mid) <= headroom {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo.saturating_mul(num_layers)
}

/// Normalize a write block into the layout-A slot update shape
/// `[1, n_slots, n_kv_heads, head_dim]` and return its geometry
/// `(n_slots, n_kv_heads, head_dim)`.
///
/// Accepts either the SDPA-style `[1, n_kv_heads, n_slots, head_dim]` (4D) or
/// the bare layout-A `[n_slots, n_kv_heads, head_dim]` (3D). No dtype
/// conversion is performed: `reshape`/`transpose_axes` preserve dtype, so an
/// FP16 block stays FP16 and an INT8 block stays INT8.
fn normalize_block_for_layout_a(block: &MlxArray, label: &str) -> Result<NormalizedBlock, String> {
    let shape = ffi::array_shape(block);
    match shape.as_slice() {
        // [1, n_kv_heads, n_slots, head_dim] -> [1, n_slots, n_kv_heads, head_dim]
        [batch, n_kv_heads, n_slots, head_dim] => {
            if *batch != 1 {
                return Err(format!(
                    "PagedBlockPool::write_block: {label} 4D batch dim must be 1, got {batch} (shape {shape:?})"
                ));
            }
            let slot = ffi::transpose_axes(block, &[0, 2, 1, 3]);
            Ok((slot, (*n_slots, *n_kv_heads, *head_dim)))
        }
        // [n_slots, n_kv_heads, head_dim] -> [1, n_slots, n_kv_heads, head_dim]
        [n_slots, n_kv_heads, head_dim] => {
            let slot = ffi::reshape(block, &[1, *n_slots, *n_kv_heads, *head_dim]);
            Ok((slot, (*n_slots, *n_kv_heads, *head_dim)))
        }
        _ => Err(format!(
            "PagedBlockPool::write_block: {label} must be [1, n_kv_heads, n_slots, head_dim] or [n_slots, n_kv_heads, head_dim], got shape {shape:?}"
        )),
    }
}
