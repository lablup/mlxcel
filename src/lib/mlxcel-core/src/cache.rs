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

//! Attention cache state machines shared by text and VLM families.
//!
//! These types keep cache growth, rewinding, and sliding-window semantics in
//! one place so `layers.rs` can focus on layer math while models continue to
//! import the same cache types via `mlxcel_core::layers`.
//!
//! # KV Cache Quantization
//!
//! `KVCache` optionally stores keys/values in INT8 to reduce memory by ~50%.
//! Enable via `KVCacheMode::Int8` at construction time. The `update_and_fetch`
//! method always returns FP16 tensors (dequantized on read), so the attention
//! computation is unaffected.
//!
//! `KVCacheMode::Turbo4Asym` keeps the K side as FP16
//! and compresses the V side to 4-bit PolarQuant indices plus per-token norms,
//! reducing total KV memory by ~26% at long context. The compressed V buffers
//! live in dedicated sidecar fields (`v_packed`, `v_norms`) and the
//! quantize/dequantize helpers in [`turbo::quant`] handle the math.
//!
//! `KVCacheMode::Turbo3Asym` is the 3-bit sibling of
//! `Turbo4Asym` — same Fp16-K + asymmetric layout, but the V side uses the
//! 8-centroid (3-bit) Lloyd-Max codebook and the 24-bit-grouped packing
//! layout from [`turbo::pack3`]. Compression climbs to ~5.1× total KV
//! savings (vs ~3.8× for `Turbo4Asym`) at the cost of a slightly larger
//! V-reconstruction error. Symmetric Turbo3 is an explicit non-goal of
//! this PR — see [`turbo::quant3`] for rationale.
//!
//! `KVCacheMode::Turbo4` extends Turbo4Asym to a
//! **symmetric** 4-bit K + 4-bit V layout, reducing KV memory by ~73% at
//! long context. The K side mirrors the V side bit-for-bit but uses an
//! independent pair of sign vectors (see [`turbo::quant::K_SEED_OFFSET`]).
//! Symmetric Turbo4 is **dangerous** on dense Q4_K_M weights — see the
//! [`turbo::allowlist`] module for the per-model allowlist that gates
//! end-user opt-in.
//!
//! `KVCacheMode::Turbo4Delegated` extends the
//! asymmetric mode with a V-only hot/cold split that recovers 97–100% of FP16
//! decode speed at long context. The K side is a single unified FP16 buffer
//! that grows in lockstep with `offset` (identical shape contract to
//! `KVCacheMode::Fp16`); only V is split into a packed cold body plus an FP16
//! hot ring. During prefill tokens accumulate in the standard
//! FP16 `keys`/`values` buffers (zero overhead). On the first decode step the
//! V hot body is "folded" into cold storage by quantizing it into packed
//! Turbo4 in `v_packed`/`v_norms`. The K side does *not* move — it stays in
//! the unified `keys` buffer at positions `[0..offset]`. Subsequent decode
//! tokens flow through the unified K buffer (slice-update at `offset`) and a
//! small pre-allocated FP16 V hot ring. When the V hot ring crosses
//! [`turbo::DELEGATED_HOT_THRESHOLD`] tokens, the oldest hot V block is
//! quantized and appended to the cold V sidecars (the K side just observes
//! `cold_offset += block`). SDPA always reads FP16: reads return
//! `slice(keys, 0, offset)` for K and `concat(dequant(v_packed), hot_V)` for
//! V. The K side has no per-step concat — that was the dominant residual
//! cost vs FP16 mode (~7 ms/step at 4 K context). See
//! https://github.com/TheTom/turboquant_plus/blob/main/README.md §"MLX Framework Port" for the
//! original architecture.
//!
//! Setting `MLXCEL_TURBO4_DELEGATED_FP16_FAST_PATH=1` switches this mode to a
//! delegated FP16 working-set variant: packed cold V sidecars are still built,
//! but `values` remains a unified FP16 V buffer and attention reads it through
//! the native SDPA path. This mirrors TurboQuant+'s delegated KVCache speed
//! path and is intended as an opt-in performance comparison, not the default
//! compressed-only memory target.

/// One attention entry per cache: storage decides the kernel (issue #2171,
/// ADR 0008).
mod attend;
pub mod batch_quant;
mod decode_undo;
#[cfg(test)]
#[path = "cache/decode_undo_tests.rs"]
mod decode_undo_tests;
#[cfg(test)]
#[path = "cache/delegated_parity_diag.rs"]
mod delegated_parity_diag;
#[cfg(test)]
#[path = "cache/delegated_parity_diag_tests.rs"]
mod delegated_parity_diag_tests;
mod detach;
mod first_fill;
#[cfg(test)]
#[path = "cache/first_fill_tests.rs"]
mod first_fill_tests;
mod fp16_growth;
#[cfg(test)]
#[path = "cache/fp16_growth_tests.rs"]
mod fp16_growth_tests;
pub mod latent_quant;
// Scheduler-owned per-layer sequence state: `LayerStateKind`, `LayerState`,
// `RecurrentState` and the forward request (issue #3254, ADR 0010).
#[cfg(test)]
#[path = "cache/latent_quant_tests.rs"]
mod latent_quant_tests;
mod layer_state;
mod layer_state_request;
pub use first_fill::{FIRST_FILL_REWIND_SLACK, FullFirstFillScope};
#[cfg(test)]
#[path = "cache/kv_trim_tests.rs"]
mod kv_trim_tests;
mod paged;
#[cfg(test)]
#[path = "cache/paged_append_need_tests.rs"]
mod paged_append_need_tests;
/// Whole-batch decode over pool-backed KV caches, the production paged decode
/// path (issue #899).
pub mod paged_batch_decode;
/// CSR page-table view of a decode batch, consumed by the paged decode v2
/// kernels (issue #898).
pub mod paged_csr;
mod paged_detach;
/// Per-layer paged KV geometry for the startup memory plan (issue #3664).
mod paged_geometry;
#[cfg(test)]
#[path = "cache/paged_pool_tests.rs"]
mod paged_pool_tests;
mod paged_restore;
#[cfg(test)]
#[path = "cache/paged_restore_tests.rs"]
mod paged_restore_tests;
mod paged_sliding;
#[cfg(test)]
#[path = "cache/paged_turbo_tests.rs"]
mod paged_turbo_tests;
pub use decode_undo::{
    DECODE_LOOKAHEAD_MAX_SPECULATIVE_APPENDS, DecodeLookaheadAppendScope, flush_decode_undo_rows,
    speculative_append_active,
};
mod prefill_rewind;
#[cfg(test)]
#[path = "cache/prefill_rewind_tests.rs"]
mod prefill_rewind_tests;
mod q4_attention;
#[cfg(test)]
#[path = "cache/q4_attention_tests.rs"]
mod q4_attention_tests;
pub use q4_attention::Q4_ATTENTION_MAX_QUERY;
mod q4_kv;
pub use q4_kv::{Q4_KV_BITS, Q4_KV_GROUP_SIZE, q4_supports_head_dim};
#[cfg(test)]
#[path = "cache/q4_kv_tests.rs"]
mod q4_kv_tests;
pub mod ring;
/// The buffers and scalars a model-state snapshot carries for one attention
/// cache, quantized modes included (issue #3250).
mod snapshot_parts;
#[cfg(test)]
#[path = "cache/snapshot_parts_tests.rs"]
mod snapshot_parts_tests;
/// Sparse attention expressed as a `page_size = 1` page table over a
/// contiguous KV allocation (issue #904).
pub mod sparse_csr;
#[cfg(test)]
#[path = "cache/sparse_v_tests.rs"]
mod sparse_v_tests;
pub mod step_rows;
#[cfg(test)]
#[path = "cache/step_rows_tests.rs"]
mod step_rows_tests;
pub mod turbo;
#[cfg(test)]
#[path = "cache/turbo_tests.rs"]
mod turbo_tests;

pub use attend::{KvAttention, attend_batched, attend_batched_rows};
pub use batch_quant::{
    BatchKvQuantConfig, BatchQuantizedKVCache, BatchTurboQuantKVCache, DEFAULT_KV_GROUP_SIZE,
    KvQuantScheme,
};
pub use detach::{DetachedCacheSet, DetachedHandle, DetachedKVCache, DetachedRotatingKVCache};
pub use layer_state::{LayerState, LayerStateKind, RecurrentState};
pub use layer_state_request::{
    LayerStateEncoding, LayerStateForward, LayerStateSnapshotSpec, Qwen4ExpSnapshotConfig,
};
pub use paged::trace::PagedDecodeTrace;
pub use paged::{
    GatheredKv, POOL_SLAB_BLOCKS, PagedBlockId, PagedBlockNeed, PagedBlockPool, PagedCacheStats,
    PagedKvLayout, PagedLayerState, PagedSequenceState, PagedSlabBudget, REWIND_RESERVE_BLOCKS,
};
pub use paged::{PagedKvDtype, PagedKvScale, validate_paged_kv_scales};
pub use paged_batch_decode::{
    PagedBatchDecodeStats, paged_batch_decode_attention, paged_batch_decode_stats,
    paged_single_decode_attention,
};
pub use paged_csr::{PagedCsrView, build_paged_csr_view};
pub use paged_detach::DetachedPagedCacheSet;
pub use paged_geometry::{PagedLayerGeometry, PagedLayerKind, paged_layer_bytes_per_token};
pub use paged_restore::PagedRestore;
pub use paged_sliding::PagedSlidingKVCache;
pub use ring::RingSlidingKVCache;
pub use snapshot_parts::{
    KV_SIDECAR_FIELDS, KVCacheSnapshotOwned, KVCacheSnapshotParts, ROTATING_SIDECAR_FIELDS,
    RotatingKVCacheSnapshotBuffers, RotatingKVCacheSnapshotParts, kv_mode_is_snapshotable,
};
pub use sparse_csr::{
    ContiguousCacheLayout, SparseCsrStructure, SparseIndices, SparseSelection,
    selection_from_positions, shared_row_mapping,
};

use std::cell::{Ref, RefCell, RefMut};
use std::rc::Rc;

use crate::concatenate;
use crate::dtype;
use crate::ffi;
use crate::ffi::MlxArray;
use crate::ops::divide_scalar;
use cxx::UniquePtr;

/// One paged pool block's live K/V contents, used to ferry block data across
/// the distributed serialization boundary (#125). Carries the ORIGIN node's
/// physical block id and layer; the decode node remaps to fresh ids on restore.
pub struct PagedBlockContents {
    pub block_id: PagedBlockId,
    pub layer_idx: usize,
    pub keys: UniquePtr<MlxArray>,
    pub values: UniquePtr<MlxArray>,
}

fn direct_prefill_cache_store_enabled() -> bool {
    std::env::var("MLXCEL_ENABLE_DIRECT_PREFILL_CACHE_STORE").is_ok()
}

/// `MLXCEL_KV_INPLACE_WRITE`: the FP16 decode row write goes in place
/// (#1959) unless this is `0`, `false`, `off` or `no`.
///
/// `slice_update` copies the whole cache every decode step because the
/// previous pipelined step's command buffer still references the buffer, so it
/// is never donatable. Writing only the new row removes that copy: on
/// command-r7b 4-bit, M1 Ultra, decode +2.5% at context 16, +4.1% at 512 and
/// +8.2% at 2048.
pub(crate) fn kv_inplace_write_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        !matches!(
            std::env::var("MLXCEL_KV_INPLACE_WRITE")
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0") | Ok("false") | Ok("off") | Ok("no")
        )
    })
}

/// Current HIP decode scatter capability including the operator kill switch.
#[must_use]
pub fn hip_decode_scatter_enabled() -> bool {
    paged::hip_decode_scatter_enabled()
}

/// See [`KVCache::inplace_marker`].
struct InplaceWriteMarker {
    keys: UniquePtr<MlxArray>,
    values: UniquePtr<MlxArray>,
    live_len: i32,
}

/// DIAGNOSTIC ONLY, output is wrong while it is set:
/// `MLXCEL_DIAG_SKIP_DECODE_KV_WRITE` makes a single-token FP16 decode step
/// skip writing its K/V row and attend over the cache as it stood, so a decode
/// benchmark can read the upper bound of removing the per-step cache write.
/// That write is costlier than one row: while the previous step is still in
/// flight its command buffer holds the cache buffer, so `slice_update` cannot
/// donate it and copies the whole cache every step. On command-r7b 4-bit,
/// M1 Ultra, the bound is +4.4% decode at context 16, +8% at 512 and +11% at
/// 2048. The cache never grows and positions do not advance, so generated text
/// is meaningless; read throughput only. Prints one warning when first used.
fn diag_skip_decode_kv_write() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        let on = std::env::var_os("MLXCEL_DIAG_SKIP_DECODE_KV_WRITE").is_some();
        if on {
            eprintln!(
                "WARNING: MLXCEL_DIAG_SKIP_DECODE_KV_WRITE is set: decode steps do not write \
                 the KV cache. Output is invalid; use for throughput diagnosis only."
            );
        }
        on
    })
}

/// Check that all `KVCache` entries in `caches` support cache trimming.
///
/// Mirrors the upstream mlx-lm `can_trim_prompt_cache` function
/// (https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py). Speculative decoding requires a trimmable
/// cache so it can rewind cache entries after a draft-token rejection.
///
/// All current `KVCache` mode variants (Fp16, Int8, Turbo4Asym, Turbo4,
/// Turbo3Asym, Turbo4Delegated) return `true` from [`KVCache::is_trimmable`].
/// This function exists so new non-trimmable cache types can be detected
/// early — before the speculative decode loop silently corrupts the cache.
///
/// Used by: speculative decoding entry-point validation (`speculative.rs`)
pub fn can_trim_prompt_cache(caches: &[KVCache]) -> bool {
    caches.iter().all(|c| c.is_trimmable())
}

/// Storage mode for KV cache tensors.
///
/// Controls the on-device representation of accumulated key/value tensors.
/// The public `update_and_fetch` interface always returns FP16 regardless of
/// the chosen mode, so attention kernels are unaffected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KVCacheMode {
    /// Standard half-precision storage (default). No quantization overhead.
    #[default]
    Fp16,
    /// Per-token INT8 absmax quantization. Reduces KV cache memory by ~50%
    /// at the cost of small quantization error per token.
    ///
    /// On an absorbed MLA latent cache (`mla::MlaLatentCache`) the same mode
    /// stores the shared latent as an MLX affine group-64 8-bit triple and
    /// leaves `k_pe` FP16 instead (issue #3155, `cache/latent_quant.rs`).
    Int8,
    /// Asymmetric Fp16-K + Turbo4-V. K side stays in FP16; V side uses 4-bit
    /// PolarQuant with Walsh–Hadamard rotation for ~26% net KV memory savings
    /// at long context..
    Turbo4Asym,
    /// Asymmetric Fp16-K + Turbo3-V. K side stays in FP16; V side uses 3-bit
    /// PolarQuant with Walsh–Hadamard rotation for ~5.1× total KV memory
    /// savings (vs ~3.8× for `Turbo4Asym`) at the cost of a slightly higher
    /// V-reconstruction error. The 3-bit packing is awkward (8 coords share
    /// 3 bytes / 24 bits — see [`turbo::pack3`]), so the dequant path runs
    /// a host round-trip rather than the 4-bit path's pure on-device unpack.
    /// Symmetric Turbo3 is **not** offered in this mode ('s "Quality–compression tradeoff control" explicitly defers it). See
    Turbo3Asym,
    /// Symmetric Turbo4-K + Turbo4-V. Both K and V use 4-bit PolarQuant with
    /// independent Walsh–Hadamard rotations for ~73% net KV memory savings
    /// at long context. **Dangerous on dense Q4_K_M weights** — gated by
    /// the per-model allowlist in [`turbo::allowlist`]. See
    Turbo4,
    /// Delegated hot/cold split on top of `Turbo4Asym`. Prefill stores raw
    /// FP16; on the first decode step the prefilled body is folded into cold
    /// storage (FP16 cold K + Turbo4 packed cold V); subsequent decode tokens
    /// flow through a small FP16 hot tail with zero-alloc slice-update. SDPA
    /// always reads FP16. Targets ≥97%-of-FP16 decode speed at 4K and ≥95%
    /// at 16K on M5 Max..
    /// `MLXCEL_TURBO4_DELEGATED_FP16_FAST_PATH=1` keeps an FP16 V working set
    /// for native-SDPA decode while still maintaining packed sidecars.
    Turbo4Delegated,
    /// FP8 E4M3 storage in the server's paged KV block pool (issue #3666).
    ///
    /// The pool stores K and V as `uint8` E4M3 bytes with a per-layer scalar
    /// scale (1.0 unless the checkpoint ships `k_scale` / `v_scale`), the
    /// fused paged decode kernel converts them as it loads them, and the
    /// gather path dequantizes to the compute dtype before SDPA. CUDA sm_89 or
    /// newer only: the server refuses the explicit flag elsewhere.
    ///
    /// This is a property of the pool, not of a per-sequence dense cache.
    /// Dense [`KVCache`] instances never store FP8: the scheduler keeps them
    /// on [`Self::Fp16`] and hands the FP8 choice to the pool
    /// ([`Self::dense_storage_mode`]), so a layer outside the pool (a dense
    /// ring cache, the CLI) keeps f16 storage.
    Fp8E4m3,
    /// 4-bit storage, group size 32, one FP16 scale and one FP16 zero point
    /// per group, for both K and V (issue #4134).
    ///
    /// The layout `muse-inference` calls `q4_gs32_zpf16`: about 31% of the
    /// FP16 bytes at head dim 128. Rows are quantized on append; a decode
    /// step or short verify block attends over them in place
    /// (`cache/q4_attention.rs`), and a prefill chunk dequantizes the live
    /// window on fetch in the activation dtype. Only the full-attention layers of the families that opt in
    /// store it (Muse Glimmer's global layers); the model-level resolver
    /// substitutes FP16 on every other family. See `cache/q4_kv.rs`.
    Q4,
}

impl KVCacheMode {
    /// The mode a per-sequence dense cache stores under this mode: every mode
    /// except [`Self::Fp8E4m3`] is its own dense mode, and FP8, which only the
    /// paged pool stores, keeps dense caches at [`Self::Fp16`].
    #[must_use]
    pub const fn dense_storage_mode(self) -> Self {
        match self {
            Self::Fp8E4m3 => Self::Fp16,
            other => other,
        }
    }

    /// Whether this mode stores the paged pool's K/V as FP8 E4M3.
    #[must_use]
    pub const fn is_paged_fp8(self) -> bool {
        matches!(self, Self::Fp8E4m3)
    }
}

impl std::str::FromStr for KVCacheMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "fp16" | "float16" => Ok(Self::Fp16),
            "int8" | "i8" => Ok(Self::Int8),
            // Both spellings are accepted: the canonical user-facing string
            // ("fp16+turbo4") makes the asymmetric K/V split explicit, while
            // "turbo4-asym" is a shorter alias for scripts and tests.
            "turbo4-asym" | "fp16+turbo4" => Ok(Self::Turbo4Asym),
            // Turbo3Asym (3-bit V, asymmetric only —). Same alias
            // pattern as Turbo4Asym: "fp16+turbo3" is the canonical string,
            // "turbo3-asym" / "turbo3" are shorter forms used in scripts and
            // tests. There is intentionally no symmetric "turbo3" alias —
            // symmetric 3-bit on dense Q4_K_M weights is catastrophic and
            // explicitly out of scope for this PR (see [`turbo::quant3`]).
            "turbo3-asym" | "fp16+turbo3" | "turbo3" => Ok(Self::Turbo3Asym),
            // Symmetric Turbo4 (4-bit K + 4-bit V). The canonical user-facing
            // string is "turbo4"; "turbo4-sym" is an explicit alias used in
            // tests/scripts when readers benefit from the K/V symmetry being
            // spelled out.
            "turbo4" | "turbo4-sym" => Ok(Self::Turbo4),
            // Delegated hot/cold split (B7). Same K=FP16 +
            // V=Turbo4 contract as Turbo4Asym but uses the delegated KVCache
            // architecture for decode speed at long context.
            "turbo4-delegated" | "fp16+turbo4-delegated" => Ok(Self::Turbo4Delegated),
            // FP8 E4M3 paged pool storage (issue #3666). `fp8` matches vLLM's
            // `--kv-cache-dtype fp8`, which also means E4M3.
            "fp8" | "fp8_e4m3" | "fp8-e4m3" => Ok(Self::Fp8E4m3),
            // Affine 4-bit, group 32 (issue #4134). `q4_gs32` is
            // muse-inference's name for the same layout.
            "q4" | "q4_gs32" | "q4-gs32" => Ok(Self::Q4),
            other => Err(format!(
                "unknown kv-cache-mode \"{other}\"; expected one of \
                 \"fp16\", \"int8\", \"fp16+turbo4\" (alias \"turbo4-asym\"), \
                 \"turbo4\" (alias \"turbo4-sym\"), \
                 \"turbo4-delegated\" (alias \"fp16+turbo4-delegated\"), \
                 \"fp16+turbo3\" (aliases \"turbo3-asym\" / \"turbo3\"), \
                 \"fp8\" (alias \"fp8_e4m3\", CUDA paged pool only), \
                 \"q4\" (alias \"q4_gs32\", Muse Glimmer global layers only)"
            )),
        }
    }
}

impl std::fmt::Display for KVCacheMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fp16 => f.write_str("fp16"),
            Self::Int8 => f.write_str("int8"),
            Self::Turbo4Asym => f.write_str("fp16+turbo4"),
            Self::Turbo4 => f.write_str("turbo4"),
            Self::Turbo4Delegated => f.write_str("turbo4-delegated"),
            Self::Turbo3Asym => f.write_str("fp16+turbo3"),
            Self::Fp8E4m3 => f.write_str("fp8_e4m3"),
            Self::Q4 => f.write_str("q4"),
        }
    }
}

// ---------------------------------------------------------------------------
// INT8 quantization helpers
// ---------------------------------------------------------------------------

/// Quantize a tensor to INT8 using per-token absmax scaling.
///
/// `x` has shape `[B, H, T, D]` where T is typically 1 (one new token).
/// Returns `(x_int8, scale)` where:
/// - `x_int8`: `[B, H, T, D]` INT8
/// - `scale`:  `[B, H, T, 1]` FP16 — the absmax / 127.0 for each token
///
/// Used by: QuantizedKVCache (INT8 mode of KVCache)
fn quantize_per_token(x: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    // Compute per-token absmax: reduce over last dim (head_dim), keepdims
    let abs_x = ffi::abs(x);
    let absmax = ffi::max_axis(&abs_x, -1, true); // [B, H, T, 1]

    // scale = absmax / 127.0  (FP16 to match cache dtype)
    let scale = divide_scalar(&absmax, 127.0); // [B, H, T, 1]

    // Avoid divide-by-zero on all-zero tokens ONLY: where the per-token scale
    // is exactly zero (absmax == 0), substitute 1.0 so `round(x / scale)` is
    // `round(0 / 1) = 0` and the dequant recovers 0. Every other token keeps
    // its true `absmax / 127` scale so the max-magnitude coordinate maps to
    // +-127 and uses the full INT8 range.
    //
    // The previous `maximum(scale, 1.0)` clamped EVERY scale up to a floor of
    // 1.0. For the typical KV magnitude range (per-token absmax well under
    // 127, so scale << 1) that collapsed quantization into round-to-nearest
    // integer, destroying accuracy and producing degenerate greedy decodes.
    // This is the single-stream analogue of the MLX-native affine quantize the
    // batched server path (`cache/batch_quant.rs`) already uses correctly.
    let zero = ffi::full_f32(&[1], 0.0, dtype::FLOAT16);
    let one = ffi::full_f32(&[1], 1.0, dtype::FLOAT16);
    let is_zero = ffi::equal(&scale, &zero);
    let safe_scale = ffi::where_cond(&is_zero, &one, &scale);

    // x_int8 = round(x / safe_scale).clamp(-128, 127)
    let x_div = ffi::divide(x, &safe_scale);
    let x_rounded = ffi::round(&x_div);
    let lo = ffi::full_f32(&[1], -128.0, ffi::array_dtype(x));
    let hi = ffi::full_f32(&[1], 127.0, ffi::array_dtype(x));
    let x_clipped = ffi::clip(&x_rounded, &lo, &hi);
    let x_int8 = ffi::astype(&x_clipped, dtype::INT8);

    (x_int8, safe_scale)
}

/// Dequantize INT8 tensor back to FP16 for attention computation.
///
/// `x_int8`: `[B, H, L, D]` INT8
/// `scale`:  `[B, H, L, 1]` FP16
/// Returns:  `[B, H, L, D]` FP16
///
/// Used by: QuantizedKVCache (INT8 mode of KVCache)
fn dequantize(x_int8: &MlxArray, scale: &MlxArray) -> UniquePtr<MlxArray> {
    let x_fp16 = ffi::astype(x_int8, dtype::FLOAT16);
    ffi::multiply(&x_fp16, scale)
}

/// Replace the last `n_new` positions of a gathered FP8 window with the K/V
/// that were just written, at their computed precision (issue #3666). The
/// window keeps its shape: when it is shorter than the write (a sliding layer
/// whose window the chunk overruns) only the newest positions are kept.
fn paged_fp8_fresh_tail(
    gathered: paged::GatheredKv,
    new_keys: &MlxArray,
    new_values: &MlxArray,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let (k_hist, v_hist) = gathered;
    let fresh = |hist: UniquePtr<MlxArray>, new: &MlxArray| -> UniquePtr<MlxArray> {
        let hs = ffi::array_shape(&hist);
        let ns = ffi::array_shape(new);
        let (len, n_new) = (hs[2], ns[2]);
        let keep = n_new.min(len);
        if keep <= 0 {
            return hist;
        }
        let mut tail = ffi::slice(new, &[0, 0, n_new - keep, 0], &[ns[0], ns[1], n_new, ns[3]]);
        if ffi::array_dtype(&tail) != ffi::array_dtype(&hist) {
            tail = ffi::astype(&tail, ffi::array_dtype(&hist));
        }
        if keep == len {
            return tail;
        }
        let head = ffi::slice(&hist, &[0, 0, 0, 0], &[hs[0], hs[1], len - keep, hs[3]]);
        concatenate(&head, &tail, 2)
    };
    (fresh(k_hist, new_keys), fresh(v_hist, new_values))
}

/// Default Turbo4Asym sign-vector seed when the caller does not supply one.
///
/// Hard-coded so two cache instances built independently with the same V
/// `head_dim` yield identical rotations — important for reproducibility and
/// for the detach/adopt round-trip when the Turbo4 sidecars travel without
/// the originating cache.
pub(crate) const TURBO_DEFAULT_SEED: u32 = 0x7B4_70404; // "TUR" 0x474 + B2 issue 474

/// KV Cache for attention layers.
///
/// Uses pre-allocated buffers, matching Python mlx-lm's KVCache
/// implementation. Buffers grow by `step` slots at a time (default 256) to
/// amortize allocation cost. A single-token FP16 decode step writes its row in
/// place when the cache provably owns every row it writes (#1959, see
/// `inplace_marker`); every other write goes through `slice_update`, which
/// copies the whole buffer whenever the previous pipelined step still holds it.
///
/// When `mode` is `KVCacheMode::Int8`, keys and values are stored as INT8
/// tensors with per-token scale factors. `update_and_fetch` always returns
/// FP16 (dequantized) so attention kernels see standard tensors.
///
/// When `mode` is `KVCacheMode::Turbo4Asym`, the keys buffer stays FP16
/// while the values buffer is replaced by `v_packed` (nibble-packed 4-bit
/// PolarQuant indices) plus `v_norms` (per-token fp16 L2 norms). The
/// per-cache `turbo_params` field carries the deterministic sign vectors
/// and shared codebook used by the quantize/dequantize helpers in
/// [`turbo::quant`]. The standard `values` field stays `None` in this mode.
///
/// When `mode` is `KVCacheMode::Turbo4` (symmetric), the K
/// buffers are *also* replaced by `k_packed` + `k_norms` sidecars; the
/// `keys` field stays `None`. The same `turbo_params` instance carries an
/// independent K-side sign-vector pair so the K and V quantization noise
/// is uncorrelated.
///
/// Used by: All transformer models (Llama, Qwen, Gemma, etc.). The shared
/// `update`, `update_and_fetch`, `trim`, `nbytes`, and
/// `bytes_per_reserved_token` methods dispatch over `mode` and support
/// `KVCacheMode::Fp16`, `KVCacheMode::Int8`, `KVCacheMode::Turbo4Asym`
/// and `KVCacheMode::Turbo4` without per-model branching.
pub struct KVCache {
    pub keys: Option<UniquePtr<MlxArray>>,
    pub values: Option<UniquePtr<MlxArray>>,
    /// Monotonically increasing absolute write position. Used as the RoPE
    /// position for new K/Q tokens and as the upper bound of the live window.
    /// Once a token has been written at position `p`, this value never
    /// decreases through any operation that preserves on-device K — in
    /// particular `trim_front` increments [`Self::live_start`]
    /// instead of decrementing `offset`, so the relative position
    /// `offset - i` between a cached K at monotonic slot `i` and a freshly
    /// rotated Q stays invariant after the live window is bounded.
    pub offset: i32,
    /// Monotonically increasing start position of the live window inside the
    /// monotonic position space. Slot `i` in the on-device `keys` / `values`
    /// buffer corresponds to monotonic position `live_start + i`. The live
    /// window length is `offset - live_start`; attention reads only this
    /// slice. Always `0` for callers that never trim the head — and **must**
    /// stay `0` for Turbo4*/Turbo3* modes since the packed sidecars carry
    /// per-token rotation state that head-trim cannot safely rebuild
    /// (see [`Self::trim_front`]).
    ///
    /// Together with `offset`, this preserves the RoPE invariant under
    /// the `--max-kv-size` cap: K stored at buffer slot `i` was
    /// rotated at monotonic position `live_start + i` *at write time*, Q is
    /// rotated at the current monotonic `offset`, and attention sees the
    /// correct relative position `offset - (live_start + i)`.
    pub(crate) live_start: i32,
    step: i32,
    /// Quantization mode for stored keys/values.
    pub mode: KVCacheMode,
    // INT8-mode scale factors: [B, H, L, 1] FP16, None when mode == Fp16
    pub(crate) key_scales: Option<UniquePtr<MlxArray>>,
    pub(crate) val_scales: Option<UniquePtr<MlxArray>>,
    // Turbo4Asym/Turbo4-mode V-side packed indices: [B, H, L, head_dim/2] u8
    pub(crate) v_packed: Option<UniquePtr<MlxArray>>,
    // Turbo4Asym/Turbo4-mode V-side per-token norms: [B, H, L, 1] fp16
    pub(crate) v_norms: Option<UniquePtr<MlxArray>>,
    // Turbo4-V precomputed kernel rescale `norm[t] / |y_hat[t]|`.
    // Same `[B, H, L, 1]` fp16 shape as `v_norms` and slice/concat/trimmed
    // lockstep with it. Populated only on Turbo4Asym / Turbo4 / Turbo4Delegated
    // updates — Turbo3Asym leaves this `None` because the 3-bit V kernel does
    // not exist. Consumed by `attention_sparse_v_turbo4_fused` to skip the
    // per-cache-token threadgroup tree reduction that previously dominated
    // decode latency at 4 K context (A/B).
    pub(crate) v_rescale: Option<UniquePtr<MlxArray>>,
    // Turbo4-mode (symmetric) K-side packed indices: [B, H, L, head_dim/2] u8
    pub(crate) k_packed: Option<UniquePtr<MlxArray>>,
    // Turbo4-mode (symmetric) K-side per-token norms: [B, H, L, 1] fp16
    pub(crate) k_norms: Option<UniquePtr<MlxArray>>,
    /// Cached PolarQuant params (sign vectors + codebook) for Turbo4* modes
    /// (Turbo4Asym / Turbo4 symmetric / Turbo4Delegated).
    ///
    /// Lazily initialised on the first Turbo4 update once the V `head_dim` is
    /// known. The deterministic seed is derived from the cache's `turbo_seed`
    /// so detach/adopt and re-construction reproduce the same rotation. In
    /// symmetric `Turbo4` mode the same params carry both V and K sign
    /// vectors (`signs1`/`signs2` for V, `k_signs1`/`k_signs2` for K).
    pub(crate) turbo_params: Option<turbo::TurboQuantParams>,
    /// Cached PolarQuant params for `Turbo3Asym`. The 3-bit
    /// codebook (8 centroids) is incompatible with the 4-bit `turbo_params`
    /// codebook so a separate field is required. Lazily initialised on the
    /// first `Turbo3Asym` update once the V `head_dim` is known. Stays
    /// `None` for non-Turbo3 modes.
    pub(crate) turbo3_params: Option<turbo::quant3::TurboQuantParams3>,
    /// Deterministic seed for the Turbo4 sign vectors. Set at construction
    /// time so detach/adopt round-trip without recomputing rotations.
    pub(crate) turbo_seed: u32,
    /// Number of tokens currently folded into cold V storage (Turbo4Delegated
    /// only).
    ///
    /// **** — K side is no longer split into hot/cold. The unified
    /// `keys` buffer holds all `offset` tokens at FP16 (same contract as
    /// `KVCacheMode::Fp16`). Only V has a hot/cold split: the cold body lives
    /// in the packed `v_packed`/`v_norms`/`v_rescale` sidecars (length
    /// `cold_offset`) and the hot ring lives in `values` (length
    /// `offset - cold_offset`).
    ///
    /// Invariant: `cold_offset >= 0 && cold_offset <= offset`. In all
    /// non-delegated modes `cold_offset` stays at 0 and `v_packed`/`v_norms`
    /// behave per the per-mode invariants documented above.
    pub(crate) cold_offset: i32,
    /// Hot-tail fold threshold (Turbo4Delegated only). Mutable so test harness
    /// and benchmarks can configure it without going through the env var.
    pub(crate) hot_threshold: i32,
    /// Opt-in TurboQuant+ delegated-style path for `Turbo4Delegated`.
    ///
    /// When true, `values` is a unified FP16 V buffer rather than a hot ring.
    /// Packed cold V sidecars still advance with `cold_offset`, but decode
    /// attention reads the FP16 V slice through native SDPA.
    pub(crate) delegated_fp16_fast_path: bool,
    /// Packed sidecar maintenance cadence for the opt-in delegated FP16 fast
    /// path. Ignored unless `delegated_fp16_fast_path` is true.
    pub(crate) delegated_fp16_sidecar_policy: turbo::DelegatedFp16SidecarPolicy,
    /// Optional transparent pool backing.
    ///
    /// `None` for every dense cache (the default for all existing
    /// constructors), so the dense `update`/`update_and_fetch` path and every
    /// existing call site are byte-for-byte unchanged. When `Some`,
    /// [`Self::update_and_fetch`] routes K/V writes into a shared
    /// [`PagedBlockPool`] (via `write_prefill`) and reads the visible window
    /// back (via `gather_visible`) instead of touching the dense `keys`/
    /// `values` buffers. Built only by [`Self::new_paged`].
    ///
    /// This is the single-stream groundwork for the scheduler-driven paged KV
    /// cache (#121): one sequence, one pool, caches visited sequentially per
    /// layer, so the simple `Rc<RefCell<…>>` sharing is sound (see the Step-0
    /// `Send` analysis in the introducing PR — `KVCache` is never required to
    /// be `Send`/`Sync`).
    pub(crate) paged_backing: Option<PagedBacking>,
    /// Proof that the next single-row FP16 decode write may go in place
    /// (#1959): second handles to the `keys` / `values` arrays this cache's
    /// own last write produced, and the live length right after that write.
    /// The in-place write is taken only when both handles are still the ones
    /// installed (nothing outside `update_fp16` replaced them) and the new row
    /// lands exactly at that length (no trim or rollback since). Then the row
    /// was never valid for anyone, so another holder sharing the buffer (a
    /// prompt-cache snapshot, a detached or restored cache) cannot see it
    /// change. Holding the handles keeps their ids from being reused.
    inplace_marker: Option<InplaceWriteMarker>,
}

/// Shared handle that makes one [`KVCache`] write/read through a pooled paged
/// KV store instead of its own dense buffers.
///
/// All layers of a single sequence share the same `pool` and `state` handles
/// (cheap `Rc` clones); `layer_idx` selects this cache's slice of the
/// per-sequence [`PagedSequenceState`]. Interior mutability via `RefCell` is
/// required because [`KVCache::update_and_fetch`] needs `&mut` access to both
/// the pool (to append/allocate blocks) and the per-sequence state while the
/// model only hands the cache out behind `&mut [KVCache]` one layer at a time.
///
/// # Why `Rc<RefCell<…>>` and not raw pointers
///
/// `KVCache` is not required to be `Send`/`Sync` anywhere in the tree (no
/// `unsafe impl`, no `assert_send_sync::<KVCache>()`, and the only async-context
/// `Vec<KVCache>` — the pipeline stage service — is built and driven entirely
/// inside a single OS thread via `block_on` on a current-thread runtime, never
/// crossing a `tokio::spawn` boundary). The safe shared-ownership form is
/// therefore preferred over raw pointers.
#[derive(Clone)]
pub(crate) struct PagedBacking {
    pub(crate) pool: Rc<RefCell<PagedBlockPool>>,
    pub(crate) state: Rc<RefCell<PagedSequenceState>>,
    pub(crate) layer_idx: usize,
}

impl std::fmt::Debug for PagedBacking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PagedBacking")
            .field("layer_idx", &self.layer_idx)
            .finish_non_exhaustive()
    }
}

impl KVCache {
    /// Create a new empty KV cache with default step size (256) and FP16 mode.
    pub fn new() -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
            live_start: 0,
            step: 256,
            mode: KVCacheMode::Fp16,
            key_scales: None,
            val_scales: None,
            v_packed: None,
            v_norms: None,
            v_rescale: None,
            k_packed: None,
            k_norms: None,
            turbo_params: None,
            turbo3_params: None,
            turbo_seed: TURBO_DEFAULT_SEED,
            cold_offset: 0,
            hot_threshold: turbo::DELEGATED_HOT_THRESHOLD,
            delegated_fp16_fast_path: turbo::delegated_fp16_fast_path_enabled(),
            delegated_fp16_sidecar_policy: turbo::delegated_fp16_sidecar_policy(),
            paged_backing: None,
            inplace_marker: None,
        }
    }

    /// Create a new empty KV cache with the specified quantization mode.
    ///
    /// Use `KVCacheMode::Int8` to store accumulated keys/values in INT8 format.
    /// Use `KVCacheMode::Turbo4Asym` for asymmetric Fp16-K + Turbo4-V
    /// compression. Use `KVCacheMode::Turbo4` for symmetric
    /// Turbo4-K + Turbo4-V compression — note that this mode
    /// is dangerous on dense Q4_K_M weights and must be gated by the
    /// per-model allowlist in [`turbo::allowlist`] before being exposed
    /// to end users. The `update_and_fetch` method will transparently
    /// quantize incoming tensors and dequantize them on read, so callers
    /// always receive FP16.
    pub fn new_with_mode(mode: KVCacheMode) -> Self {
        Self::new_with_mode_and_seed(mode, TURBO_DEFAULT_SEED)
    }

    /// Like [`KVCache::new_with_mode`] but lets the caller pin a specific
    /// Turbo4 sign-vector seed.
    ///
    /// Production callers should prefer `new_with_mode` and let the cache
    /// pool layer disambiguate seeds across layers (see `make_caches` paths
    /// per model). The explicit seed is exposed for tests, benchmarks, and
    /// the detach/adopt path which must preserve the original seed.
    pub fn new_with_mode_and_seed(mode: KVCacheMode, turbo_seed: u32) -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
            live_start: 0,
            step: 256,
            mode,
            key_scales: None,
            val_scales: None,
            v_packed: None,
            v_norms: None,
            v_rescale: None,
            k_packed: None,
            k_norms: None,
            turbo_params: None,
            turbo3_params: None,
            turbo_seed,
            cold_offset: 0,
            hot_threshold: turbo::DELEGATED_HOT_THRESHOLD,
            delegated_fp16_fast_path: turbo::delegated_fp16_fast_path_enabled(),
            delegated_fp16_sidecar_policy: turbo::delegated_fp16_sidecar_policy(),
            paged_backing: None,
            inplace_marker: None,
        }
    }

    /// Create a transparently pool-backed empty KV cache for one layer.
    ///
    /// The returned cache is `KVCacheMode::Fp16` with default step size, but
    /// instead of accumulating K/V in its own dense `keys`/`values` buffers it
    /// writes new tokens into the shared [`PagedBlockPool`] (`write_prefill`)
    /// and reads the visible window back (`gather_visible`) inside
    /// [`Self::update_and_fetch`]. All other dense state (`offset`,
    /// `live_start`, …) is still tracked so RoPE positions stay correct; the
    /// `keys`/`values` buffers simply remain `None`.
    ///
    /// `pool` and `state` are shared (cheap `Rc` clones) across every layer of
    /// the same sequence; `layer_idx` selects this cache's slice of the
    /// per-sequence [`PagedSequenceState`]. This is the single-stream (`B == 1`)
    /// verification path for the paged KV cache (#118/#119/#120) — the
    /// scheduler-driven multi-sequence wiring is #121.
    ///
    /// # Panics / errors
    ///
    /// This constructor never fails. Geometry mismatches (wrong `layer_idx`,
    /// non-`[1, n_kv_heads, n_new, head_dim]` K/V, `B != 1`) surface as a
    /// panic from [`Self::update_and_fetch`] on first write, because the model
    /// forward signature cannot return a `Result`. Any later write panics too
    /// when the pool's block budget is exhausted, so the caller reserves the
    /// blocks first or writes with [`Self::try_append_paged`].
    pub fn new_paged(
        pool: Rc<RefCell<PagedBlockPool>>,
        state: Rc<RefCell<PagedSequenceState>>,
        layer_idx: usize,
    ) -> Self {
        let mut cache = Self::new();
        cache.paged_backing = Some(PagedBacking {
            pool,
            state,
            layer_idx,
        });
        cache
    }

    /// Whether this cache writes/reads through a shared [`PagedBlockPool`]
    /// (built via [`Self::new_paged`]) instead of its own dense buffers.
    ///
    /// Attention dispatch reads this inside [`Self::attend`] and
    /// [`attend_batched`] (#2171, ADR 0008); model forwards no longer do. The
    /// remaining readers are storage bookkeeping: `CachePool` detach, adopt
    /// and length sync, the MLA latent-cache guard, and the disaggregated
    /// handoff.
    #[inline]
    pub fn is_paged_backed(&self) -> bool {
        self.paged_backing.is_some()
    }

    /// Whether this cache stores plain FP16 rows in its own dense buffers:
    /// FP16 mode and no pool backing. The layout a model may stack or slice
    /// across rows directly (`keys` / `values` are the whole state).
    ///
    /// Used by: `models::gemma4_verify_rows` (batched MTP verify stacking).
    #[inline]
    pub fn is_dense_fp16(&self) -> bool {
        self.mode == KVCacheMode::Fp16 && self.paged_backing.is_none()
    }

    /// Override the Turbo4Delegated hot-tail fold threshold for this cache.
    ///
    /// Test-only entry point for the unit/integration tests in `turbo_tests.rs`
    /// and the speed benchmarks. Production callers should leave the default
    /// [`turbo::DELEGATED_HOT_THRESHOLD`] in place; tuning this changes the
    /// fold cadence and therefore the speed/quality trade-off documented in
    /// https://github.com/TheTom/turboquant_plus/blob/main/README.md. Setting `threshold <= 0` is
    /// rejected so the fold path stays well-defined.
    pub fn set_hot_threshold(&mut self, threshold: i32) {
        if threshold > 0 {
            self.hot_threshold = threshold;
        }
    }

    /// Read the configured hot-tail fold threshold (Turbo4Delegated only;
    /// returns the default for other modes).
    pub fn hot_threshold(&self) -> i32 {
        self.hot_threshold
    }

    /// Number of tokens currently held in cold packed storage. Always 0 unless
    /// `mode == Turbo4Delegated`.
    pub fn cold_offset(&self) -> i32 {
        self.cold_offset
    }

    /// Number of tokens currently held in the FP16 hot tail. Equals
    /// `offset - cold_offset` and matches `seq_len()` when no folds have
    /// happened (i.e. during prefill or before the prefill→decode transition).
    pub fn hot_offset(&self) -> i32 {
        self.offset - self.cold_offset
    }

    /// Build all missing Turbo4Delegated FP16 fast-path packed V sidecars.
    ///
    /// The FP16 fast path keeps `values` as a unified V buffer for SDPA, so
    /// packed cold sidecars are not required to answer decode attention. This
    /// method exists for explicit preservation paths: pre-decode handoff under
    /// the conservative policy, detach / prompt-cache donation under the lazy
    /// policy, and future memory recovery hooks.
    ///
    /// Returns `true` only when a fold was actually performed.
    ///
    /// Used by: [`Self::compact_turbo4_delegated_fp16_sidecars_for_decode`]
    /// and [`Self::clone_handle`].
    pub fn compact_turbo4_delegated_fp16_sidecars(&mut self) -> bool {
        if self.mode != KVCacheMode::Turbo4Delegated || !self.delegated_fp16_fast_path {
            return false;
        }
        if self.offset <= self.cold_offset || self.values.is_none() {
            return false;
        }

        self.fold_unified_v_range_to_cold(self.cold_offset, self.offset - self.cold_offset);
        true
    }

    /// Pre-build Turbo4Delegated FP16 fast-path packed V sidecars after
    /// prefill and before the first decode forward when the sidecar policy is
    /// `predecode`.
    ///
    /// Used by: generator prefill→decode handoff paths and server batch
    /// scheduler `finish_prefill`.
    pub fn compact_turbo4_delegated_fp16_sidecars_for_decode(&mut self) -> bool {
        if self.delegated_fp16_sidecar_policy != turbo::DelegatedFp16SidecarPolicy::Predecode {
            return false;
        }
        self.compact_turbo4_delegated_fp16_sidecars()
    }

    /// Prepare Turbo4Delegated cache state before the first decode forward.
    ///
    /// In the compressed packed-V path this moves the initial prefill body
    /// fold out of the first single-token decode `update()`: V is quantized
    /// into cold packed sidecars immediately after prefill, the FP16 hot ring
    /// is reset empty, and the first decode step only appends its new token.
    /// Cold V therefore remains compressed for attention; the one-time fold
    /// is simply charged to the prefill->decode handoff instead of decode.
    ///
    /// In the opt-in FP16 working-set path, this preserves the existing
    /// sidecar-policy behavior: `predecode` folds packed sidecars here while
    /// `lazy` skips foreground compaction.
    ///
    /// Returns `true` only when a fold was performed.
    ///
    /// Used by: generator prefill->decode handoff paths and server batch
    /// scheduler `finish_prefill`.
    pub fn prepare_turbo4_delegated_for_decode(&mut self) -> bool {
        if self.mode != KVCacheMode::Turbo4Delegated {
            return false;
        }
        if self.delegated_fp16_fast_path {
            return self.compact_turbo4_delegated_fp16_sidecars_for_decode();
        }
        if self.cold_offset == 0 && self.offset > 0 && self.values.is_some() && self.keys.is_some()
        {
            self.fold_hot_to_cold_full();
            return true;
        }
        false
    }

    /// Check if cache is empty.
    ///
    /// Returns `true` only when no token has ever been written into the
    /// cache (`self.offset == 0`). After [`Self::trim_front`] drops the
    /// entire live window, the on-device buffers may be `None` but
    /// `self.offset` stays at its monotonic value so callers that branch
    /// on "is this the initial prefill?" (e.g. the fused causal prefill
    /// fast path in dense models, which hard-codes RoPE positions to
    /// `[0, l)`) do not silently engage on a post-trim cache where the
    /// next Q is rotated at a non-zero position.
    pub fn is_empty(&self) -> bool {
        // Symmetric Turbo4 has no `keys` buffer (K is packed into
        // `k_packed`), so check both. The cache is empty iff neither the
        // dense K buffer nor the packed K buffer is allocated AND no
        // monotonic write has happened.
        self.offset == 0 && self.keys.is_none() && self.k_packed.is_none()
    }

    /// Get current sequence length in cache.
    ///
    /// Reports the **live window length** — the number of tokens attention
    /// will actually see on the next forward pass. After [`Self::trim_front`]
    /// drops the oldest `n` tokens, this returns `offset - live_start`
    /// rather than the monotonic `offset` so callers that build masks /
    /// allocate per-token sidecars (e.g., paged accounting, server gauges,
    /// detach handles) see the post-trim length. Pre- callers that never
    /// trim observe identical behaviour because `live_start == 0`.
    pub fn seq_len(&self) -> i32 {
        self.offset - self.live_start
    }

    /// Number of live tokens currently visible in the cache (alias of
    /// [`Self::seq_len`], kept for call-sites that want to underline they
    /// are interested in the post-trim length rather than the monotonic
    /// position).
    #[inline]
    pub fn live_len(&self) -> i32 {
        self.offset - self.live_start
    }

    /// Buffer slot index where the next K/V token will be written.
    ///
    /// Slot `i` in the on-device buffer maps to monotonic position
    /// `live_start + i`; the next write lands at monotonic position
    /// `self.offset`, i.e. buffer slot `self.offset - self.live_start`.
    /// Pre- callers (those that never trim) see this equal to
    /// `self.offset` because `live_start == 0`.
    #[inline]
    /// The FP16 live window `[.., live_start..offset, ..]` as it stands, with
    /// nothing written and `offset` unchanged. Only the
    /// `MLXCEL_DIAG_SKIP_DECODE_KV_WRITE` diagnostic uses it.
    fn live_window_without_write(&self) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let live_len = self.buffer_idx();
        let k = self.keys.as_ref().expect("live window needs keys");
        let v = self.values.as_ref().expect("live window needs values");
        let ks = ffi::array_shape(k);
        let vs = ffi::array_shape(v);
        (
            ffi::slice(k, &[0, 0, 0, 0], &[ks[0], ks[1], live_len, ks[3]]),
            ffi::slice(v, &[0, 0, 0, 0], &[vs[0], vs[1], live_len, vs[3]]),
        )
    }

    fn buffer_idx(&self) -> i32 {
        self.offset - self.live_start
    }

    /// Read-only view of the live K/V window without writing to the cache.
    ///
    /// Returns the `[B, n_kv_heads, live_len, head_dim]` slices of the dense
    /// Fp16 buffers — exactly what [`Self::update_and_fetch`] would have
    /// returned for a zero-token update, but as a `&self` accessor so callers
    /// can concatenate the cached prefix with externally computed K/V
    /// without mutating cache state.
    ///
    /// Returns `None` when the cache is empty, pool-backed (`new_paged`), or
    /// not in plain `KVCacheMode::Fp16` — the only storage layout whose raw
    /// buffers are directly attention-ready without dequantization.
    ///
    /// Used by: DiffusionGemma canvas (decoder-mode) attention (issue #217),
    /// which reads the committed encoder prefix as a read-only context for
    /// every denoising step; the LLaDA-2 MoE and Nemotron-Labs-Diffusion
    /// block-denoising forwards, which read their frozen prefix the same way;
    /// LFM2 (`src/models/lfm2.rs`, cache tiling); and the prompt-cache state
    /// snapshot (`src/server/prompt_cache/state_snapshot.rs`).
    pub fn visible_state(&self) -> Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)> {
        if self.mode != KVCacheMode::Fp16 || self.paged_backing.is_some() {
            return None;
        }
        let keys = self.keys.as_ref()?;
        let values = self.values.as_ref()?;
        let live_len = self.buffer_idx();
        if live_len <= 0 {
            return None;
        }
        let ks = ffi::array_shape(keys);
        let vs = ffi::array_shape(values);
        Some((
            ffi::slice(keys, &[0, 0, 0, 0], &[ks[0], ks[1], live_len, ks[3]]),
            ffi::slice(values, &[0, 0, 0, 0], &[vs[0], vs[1], live_len, vs[3]]),
        ))
    }

    /// The raw reserved K/V allocations, for addressing this cache as a
    /// `page_size = 1` page pool (issue #904).
    ///
    /// Deliberately the **allocations**, not the window [`Self::visible_state`]
    /// returns. The window is a token-axis slice of a step-padded buffer, so
    /// reshaping it into a pool view would copy the whole cache and defeat the
    /// point of attending sparsely. The allocation reshapes for free, and its
    /// reserved capacity (`shape[2]`) is the row stride the page table must use.
    ///
    /// Returns `None` unless every assumption the pool view makes holds:
    ///
    /// - plain `KVCacheMode::Fp16`, the only mode whose rows are raw K/V rather
    ///   than packed or scaled sidecars,
    /// - not pool-backed, since a `new_paged` cache is already the #899 fused
    ///   path's territory,
    /// - `live_start == 0`, so buffer slot `i` is live-window index `i` and a
    ///   selection expressed in window positions indexes the buffer directly,
    /// - a non-empty window.
    ///
    /// Used by: MiniMax-M3 block-sparse decode (issue #904).
    pub fn raw_kv_allocations(&self) -> Option<(&MlxArray, &MlxArray, i32)> {
        if self.mode != KVCacheMode::Fp16 || self.paged_backing.is_some() {
            return None;
        }
        // `buffer_idx()` is `offset - live_start`; requiring it to equal
        // `offset` is the head-trim check without reaching for the private
        // field.
        let live_len = self.buffer_idx();
        if live_len <= 0 || live_len != self.offset {
            return None;
        }
        Some((self.keys.as_ref()?, self.values.as_ref()?, live_len))
    }

    /// Get the allocated buffer size (sequence dimension)
    fn buffer_seq_len(&self) -> i32 {
        // In symmetric Turbo4 mode the `keys` field stays None and the
        // step-grown buffer lives in `k_packed`; consult that instead. All
        // other modes (Fp16, Int8, Turbo4Asym) keep the buffer in `keys`.
        let buf = self.keys.as_ref().or(self.k_packed.as_ref());
        match buf {
            Some(k) => {
                let shape = ffi::array_shape(k);
                if shape.len() >= 3 { shape[2] } else { 0 }
            }
            None => 0,
        }
    }

    /// Update cache with new key/value using pre-allocated buffer + slice_update.
    ///
    /// In `KVCacheMode::Int8` the incoming tensors are quantized to INT8 before
    /// storage; scale factors are accumulated in a parallel `[B, H, L, 1]`
    /// buffer. In `KVCacheMode::Turbo4Asym` the K side stays FP16 while the V
    /// side is quantized to packed 4-bit indices plus per-token norms via
    /// [`turbo::quant::quantize_v_turbo4`]. In `KVCacheMode::Turbo4` **both** K and V are quantized via the symmetric Turbo4 path
    /// using independent sign-vector pairs. In `KVCacheMode::Fp16` this
    /// behaves identically to the original implementation.
    pub fn update(&mut self, new_keys: UniquePtr<MlxArray>, new_values: UniquePtr<MlxArray>) {
        // Transparent pool-backed path (`new_paged`): append straight into the
        // shared `PagedBlockPool` instead of the dense buffers, mirroring the
        // `update_and_fetch` intercept. This is reached by callers that write
        // the cache without needing the gathered window back — notably the
        // single-sequence fused causal prefill path (llama3), where the fused
        // Metal kernel has already produced the attention output. Returns early
        // so the dense `update_*` below never runs and no dense buffer is
        // allocated. See `new_paged` / `write_paged`.
        if self.paged_backing.is_some() {
            self.write_paged(&new_keys, &new_values);
            return;
        }
        // A quantized MLA latent is appended through
        // `update_latent_quantized` only; per-head rows never join it.
        debug_assert!(
            !self.holds_quantized_latent(),
            "per-head K/V written to a cache that holds a quantized MLA latent"
        );
        match self.mode {
            KVCacheMode::Int8 => self.update_int8(new_keys, new_values),
            KVCacheMode::Turbo4Asym => self.update_turbo4_asym(new_keys, new_values),
            KVCacheMode::Turbo4 => self.update_turbo4_sym(new_keys, new_values),
            KVCacheMode::Turbo4Delegated => self.update_turbo4_delegated(new_keys, new_values),
            KVCacheMode::Turbo3Asym => self.update_turbo3_asym(new_keys, new_values),
            KVCacheMode::Q4 => self.update_q4(new_keys, new_values),
            KVCacheMode::Fp16 | KVCacheMode::Fp8E4m3 => self.update_fp16(new_keys, new_values),
        }
    }

    /// FP16 (standard) update path — original pre-allocated buffer logic.
    ///
    /// Operates in **buffer-slot** coordinates: `prev = self.offset
    /// - self.live_start` is the slot index where the next K/V token is
    /// written, and the slice-update upper bound is `prev + new_seq_len`
    /// (i.e. `buffer_idx()` after the monotonic `self.offset` has been
    /// advanced). The monotonic `self.offset` is incremented unconditionally
    /// so RoPE positions for subsequent Q tokens stay correct after a
    /// [`Self::trim_front`] has shifted `self.live_start` forward.
    fn update_fp16(&mut self, new_keys: UniquePtr<MlxArray>, new_values: UniquePtr<MlxArray>) {
        let key_shape = ffi::array_shape(&new_keys);
        let new_seq_len = key_shape[2];
        let prev = self.buffer_idx();

        if prev == 0 && self.keys.is_none() && direct_prefill_cache_store_enabled() {
            self.keys = Some(ffi::contiguous(&new_keys, false));
            self.values = Some(ffi::contiguous(&new_values, false));
            self.offset += new_seq_len;
            return;
        }

        // A multi-token growth of an existing buffer (a chunked-prefill piece)
        // also releases the superseded buffer before the graph runs; see
        // `cache/fp16_growth.rs` (issues #3084, #3092).
        if self.fp16_append_needs_growth(new_seq_len) {
            self.grow_fp16_buffers(&new_keys, &new_values);
        }

        self.offset += new_seq_len;
        let live_len = self.buffer_idx();

        // #1959: write a decode row in place when this cache provably owns
        // every row at and past `prev` (see `inplace_marker`).
        if new_seq_len == 1
            && kv_inplace_write_enabled()
            && self.inplace_write_is_private(prev)
            && ffi::default_device_is_gpu()
        {
            let start = [0, 0, prev, 0];
            self.keys = Some(ffi::inplace_slice_write(
                self.keys.as_ref().unwrap(),
                &new_keys,
                &start,
            ));
            self.values = Some(ffi::inplace_slice_write(
                self.values.as_ref().unwrap(),
                &new_values,
                &start,
            ));
            self.mark_own_write(live_len);
            return;
        }

        let k_shape = ffi::array_shape(self.keys.as_ref().unwrap());
        let v_shape = ffi::array_shape(self.values.as_ref().unwrap());
        self.keys = Some(ffi::slice_update(
            self.keys.as_ref().unwrap(),
            &new_keys,
            &[0, 0, prev, 0],
            &[k_shape[0], k_shape[1], live_len, k_shape[3]],
        ));
        self.values = Some(ffi::slice_update(
            self.values.as_ref().unwrap(),
            &new_values,
            &[0, 0, prev, 0],
            &[v_shape[0], v_shape[1], live_len, v_shape[3]],
        ));
        // The copy produced buffers no one else has seen.
        self.mark_own_write(live_len);
    }

    /// Whether the next FP16 decode row at `prev` may be written in place:
    /// `keys` / `values` are still the arrays this cache's own last write
    /// produced and nothing rolled the cache back since. See `inplace_marker`.
    fn inplace_write_is_private(&self, prev: i32) -> bool {
        match (&self.inplace_marker, &self.keys, &self.values) {
            (Some(m), Some(k), Some(v)) => {
                m.live_len == prev
                    && ffi::array_same_handle(&m.keys, k)
                    && ffi::array_same_handle(&m.values, v)
            }
            _ => false,
        }
    }

    /// Record that `keys` / `values` were just produced by this cache's own
    /// write, leaving `live_len` rows valid.
    fn mark_own_write(&mut self, live_len: i32) {
        self.inplace_marker = match (&self.keys, &self.values) {
            (Some(k), Some(v)) => Some(InplaceWriteMarker {
                keys: ffi::array_handle_clone(k),
                values: ffi::array_handle_clone(v),
                live_len,
            }),
            _ => None,
        };
    }

    /// INT8 update path — quantizes incoming K/V tokens and accumulates into
    /// INT8 key/value buffers alongside FP16 per-token scale buffers.
    ///
    /// Layout of stored buffers (step-aligned, grown lazily):
    /// - `keys`/`values`: `[B, H, capacity, D]` INT8
    /// - `key_scales`/`val_scales`: `[B, H, capacity, 1]` FP16
    fn update_int8(&mut self, new_keys: UniquePtr<MlxArray>, new_values: UniquePtr<MlxArray>) {
        // Cast incoming tensors to FP16 before quantization so scale
        // computation operates in a consistent dtype.
        let new_keys_f16 = ffi::astype(&new_keys, dtype::FLOAT16);
        let new_values_f16 = ffi::astype(&new_values, dtype::FLOAT16);

        let (k_int8, k_scale) = quantize_per_token(&new_keys_f16);
        let (v_int8, v_scale) = quantize_per_token(&new_values_f16);

        let key_shape = ffi::array_shape(&k_int8);
        let new_seq_len = key_shape[2];
        // Use buffer-slot coordinates so `--max-kv-size` trim_front stays
        // RoPE-correct: `prev` is the slot where the next token is
        // written, not the monotonic position.
        let prev = self.buffer_idx();

        if prev == 0 && self.keys.is_none() && direct_prefill_cache_store_enabled() {
            self.keys = Some(ffi::contiguous(&k_int8, false));
            self.values = Some(ffi::contiguous(&v_int8, false));
            self.key_scales = Some(ffi::contiguous(&k_scale, false));
            self.val_scales = Some(ffi::contiguous(&v_scale, false));
            self.offset += new_seq_len;
            return;
        }

        if self.keys.is_none() || (prev + new_seq_len) > self.buffer_seq_len() {
            let b = key_shape[0];
            let n_kv_heads = key_shape[1];
            let k_head_dim = key_shape[3];
            let val_shape = ffi::array_shape(&v_int8);
            let v_head_dim = val_shape[3];

            let n_steps = (self.step + new_seq_len - 1) / self.step;
            let buf_size = n_steps * self.step;

            let new_k_buf = ffi::zeros(&[b, n_kv_heads, buf_size, k_head_dim], dtype::INT8);
            let new_v_buf = ffi::zeros(&[b, n_kv_heads, buf_size, v_head_dim], dtype::INT8);
            let new_ks_buf = ffi::zeros(&[b, n_kv_heads, buf_size, 1], dtype::FLOAT16);
            let new_vs_buf = ffi::zeros(&[b, n_kv_heads, buf_size, 1], dtype::FLOAT16);

            if self.keys.is_some() {
                // Normalize to the live prefix before extending — the buffer
                // can be longer than `prev` after a logical `trim`
                // (issue #1209) or a partial growth chunk; see `update_fp16`.
                if prev != self.buffer_seq_len() {
                    self.keys = Some(ffi::slice(
                        self.keys.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev, k_head_dim],
                    ));
                    self.values = Some(ffi::slice(
                        self.values.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev, v_head_dim],
                    ));
                    self.key_scales = Some(ffi::slice(
                        self.key_scales.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev, 1],
                    ));
                    self.val_scales = Some(ffi::slice(
                        self.val_scales.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev, 1],
                    ));
                }
                self.keys = Some(concatenate(self.keys.as_ref().unwrap(), &new_k_buf, 2));
                self.values = Some(concatenate(self.values.as_ref().unwrap(), &new_v_buf, 2));
                self.key_scales = Some(concatenate(
                    self.key_scales.as_ref().unwrap(),
                    &new_ks_buf,
                    2,
                ));
                self.val_scales = Some(concatenate(
                    self.val_scales.as_ref().unwrap(),
                    &new_vs_buf,
                    2,
                ));
            } else {
                self.keys = Some(new_k_buf);
                self.values = Some(new_v_buf);
                self.key_scales = Some(new_ks_buf);
                self.val_scales = Some(new_vs_buf);
            }
        }

        self.offset += new_seq_len;
        let live_len = self.buffer_idx();

        let k_shape = ffi::array_shape(self.keys.as_ref().unwrap());
        let v_shape = ffi::array_shape(self.values.as_ref().unwrap());
        let ks_shape = ffi::array_shape(self.key_scales.as_ref().unwrap());
        let vs_shape = ffi::array_shape(self.val_scales.as_ref().unwrap());

        self.keys = Some(ffi::slice_update(
            self.keys.as_ref().unwrap(),
            &k_int8,
            &[0, 0, prev, 0],
            &[k_shape[0], k_shape[1], live_len, k_shape[3]],
        ));
        self.values = Some(ffi::slice_update(
            self.values.as_ref().unwrap(),
            &v_int8,
            &[0, 0, prev, 0],
            &[v_shape[0], v_shape[1], live_len, v_shape[3]],
        ));
        self.key_scales = Some(ffi::slice_update(
            self.key_scales.as_ref().unwrap(),
            &k_scale,
            &[0, 0, prev, 0],
            &[ks_shape[0], ks_shape[1], live_len, 1],
        ));
        self.val_scales = Some(ffi::slice_update(
            self.val_scales.as_ref().unwrap(),
            &v_scale,
            &[0, 0, prev, 0],
            &[vs_shape[0], vs_shape[1], live_len, 1],
        ));
    }

    /// Turbo4Asym update path — keeps the K side FP16 (mirroring `update_fp16`)
    /// and quantizes the V side via PolarQuant + Walsh–Hadamard rotation.
    ///
    /// Layout of stored buffers (step-aligned, grown lazily):
    /// - `keys`:    `[B, H, capacity, K_dim]` FP16, identical to the FP16 path.
    /// - `v_packed`: `[B, H, capacity, V_dim/2]` UINT8 (nibble-packed indices).
    /// - `v_norms`:  `[B, H, capacity, 1]` FP16 (per-token L2 of original V).
    ///
    /// `values` stays `None` in this mode — the FP16 values tensor is
    /// reconstructed lazily on `update_and_fetch` via
    /// [`turbo::quant::dequantize_v_turbo4`].
    ///
    /// Used by: `KVCache::update` dispatch when `mode == KVCacheMode::Turbo4Asym`
    fn update_turbo4_asym(
        &mut self,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
    ) {
        // Cast incoming K/V to FP16 to match the cache contract.
        let new_keys_f16 = ffi::astype(&new_keys, dtype::FLOAT16);
        let new_values_f16 = ffi::astype(&new_values, dtype::FLOAT16);

        // Lazy-init TurboQuantParams once we know the V head_dim.
        if self.turbo_params.is_none() {
            let v_shape = ffi::array_shape(&new_values_f16);
            let v_head_dim = v_shape[3] as u32;
            self.turbo_params = Some(turbo::TurboQuantParams::new(v_head_dim, self.turbo_seed));
        }
        let params = self
            .turbo_params
            .as_ref()
            .expect("turbo_params just initialised");

        let (v_packed_new, v_norms_new, v_rescale_new) =
            turbo::quant::quantize_v_turbo4(&new_values_f16, params);

        let key_shape = ffi::array_shape(&new_keys_f16);
        let new_seq_len = key_shape[2];
        let prev = self.offset;
        let v_packed_shape = ffi::array_shape(&v_packed_new);

        if prev == 0 && self.keys.is_none() && direct_prefill_cache_store_enabled() {
            self.keys = Some(ffi::contiguous(&new_keys_f16, false));
            self.v_packed = Some(ffi::contiguous(&v_packed_new, false));
            self.v_norms = Some(ffi::contiguous(&v_norms_new, false));
            self.v_rescale = Some(ffi::contiguous(&v_rescale_new, false));
            self.offset = new_seq_len;
            return;
        }

        if self.keys.is_none() || (prev + new_seq_len) > self.buffer_seq_len() {
            let b = key_shape[0];
            let n_kv_heads = key_shape[1];
            let k_head_dim = key_shape[3];
            let v_packed_dim = v_packed_shape[3];

            let n_steps = (self.step + new_seq_len - 1) / self.step;
            let buf_size = n_steps * self.step;

            let new_k_buf = ffi::zeros(&[b, n_kv_heads, buf_size, k_head_dim], dtype::FLOAT16);
            let new_vp_buf = ffi::zeros(&[b, n_kv_heads, buf_size, v_packed_dim], dtype::UINT8);
            let new_vn_buf = ffi::zeros(&[b, n_kv_heads, buf_size, 1], dtype::FLOAT16);
            let new_vr_buf = ffi::zeros(&[b, n_kv_heads, buf_size, 1], dtype::FLOAT16);

            if self.keys.is_some() {
                if prev % self.step != 0 {
                    self.keys = Some(ffi::slice(
                        self.keys.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev, k_head_dim],
                    ));
                    self.v_packed = Some(ffi::slice(
                        self.v_packed.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev, v_packed_dim],
                    ));
                    self.v_norms = Some(ffi::slice(
                        self.v_norms.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev, 1],
                    ));
                    if let Some(ref vr) = self.v_rescale {
                        self.v_rescale =
                            Some(ffi::slice(vr, &[0, 0, 0, 0], &[b, n_kv_heads, prev, 1]));
                    }
                }
                self.keys = Some(concatenate(self.keys.as_ref().unwrap(), &new_k_buf, 2));
                self.v_packed = Some(concatenate(self.v_packed.as_ref().unwrap(), &new_vp_buf, 2));
                self.v_norms = Some(concatenate(self.v_norms.as_ref().unwrap(), &new_vn_buf, 2));
                self.v_rescale = match self.v_rescale.as_ref() {
                    Some(vr) => Some(concatenate(vr, &new_vr_buf, 2)),
                    None => Some(new_vr_buf),
                };
            } else {
                self.keys = Some(new_k_buf);
                self.v_packed = Some(new_vp_buf);
                self.v_norms = Some(new_vn_buf);
                self.v_rescale = Some(new_vr_buf);
            }
        }

        self.offset += new_seq_len;

        let k_shape = ffi::array_shape(self.keys.as_ref().unwrap());
        let vp_shape = ffi::array_shape(self.v_packed.as_ref().unwrap());
        let vn_shape = ffi::array_shape(self.v_norms.as_ref().unwrap());

        self.keys = Some(ffi::slice_update(
            self.keys.as_ref().unwrap(),
            &new_keys_f16,
            &[0, 0, prev, 0],
            &[k_shape[0], k_shape[1], self.offset, k_shape[3]],
        ));
        self.v_packed = Some(ffi::slice_update(
            self.v_packed.as_ref().unwrap(),
            &v_packed_new,
            &[0, 0, prev, 0],
            &[vp_shape[0], vp_shape[1], self.offset, vp_shape[3]],
        ));
        self.v_norms = Some(ffi::slice_update(
            self.v_norms.as_ref().unwrap(),
            &v_norms_new,
            &[0, 0, prev, 0],
            &[vn_shape[0], vn_shape[1], self.offset, 1],
        ));
        let vr_buf = self
            .v_rescale
            .as_ref()
            .expect("v_rescale lockstep with v_norms");
        let vr_shape = ffi::array_shape(vr_buf);
        self.v_rescale = Some(ffi::slice_update(
            vr_buf,
            &v_rescale_new,
            &[0, 0, prev, 0],
            &[vr_shape[0], vr_shape[1], self.offset, 1],
        ));
    }

    /// Turbo3Asym update path — keeps the K side FP16 (mirroring `update_fp16`)
    /// and quantizes the V side via 3-bit PolarQuant + Walsh–Hadamard rotation.
    ///
    /// Layout of stored buffers (step-aligned, grown lazily):
    /// - `keys`:    `[B, H, capacity, K_dim]` FP16, identical to the FP16 path.
    /// - `v_packed`: `[B, H, capacity, V_dim*3/8]` UINT8 (24-bit-grouped indices).
    /// - `v_norms`:  `[B, H, capacity, 1]` FP16 (per-token L2 of original V).
    ///
    /// `values` stays `None` in this mode — the FP16 values tensor is
    /// reconstructed lazily on `update_and_fetch` via
    /// [`turbo::quant3::dequantize_v_turbo3`].
    ///
    /// Mirrors `update_turbo4_asym` bit-for-bit except the V quantizer is
    /// `quantize_v_turbo3` (3-bit codebook + 24-bit packing) and the
    /// dedicated `turbo3_params` field caches the 3-bit codebook so the
    /// 4-bit `turbo_params` is not perturbed.
    ///
    /// Used by: `KVCache::update` dispatch when `mode == KVCacheMode::Turbo3Asym`
    fn update_turbo3_asym(
        &mut self,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
    ) {
        // Cast incoming K/V to FP16 to match the cache contract.
        let new_keys_f16 = ffi::astype(&new_keys, dtype::FLOAT16);
        let new_values_f16 = ffi::astype(&new_values, dtype::FLOAT16);

        // Lazy-init TurboQuantParams3 once we know the V head_dim.
        if self.turbo3_params.is_none() {
            let v_shape = ffi::array_shape(&new_values_f16);
            let v_head_dim = v_shape[3] as u32;
            self.turbo3_params = Some(turbo::quant3::TurboQuantParams3::new(
                v_head_dim,
                self.turbo_seed,
            ));
        }
        let params = self
            .turbo3_params
            .as_ref()
            .expect("turbo3_params just initialised");

        let (v_packed_new, v_norms_new) = turbo::quant3::quantize_v_turbo3(&new_values_f16, params);

        let key_shape = ffi::array_shape(&new_keys_f16);
        let new_seq_len = key_shape[2];
        let prev = self.offset;
        let v_packed_shape = ffi::array_shape(&v_packed_new);

        if prev == 0 && self.keys.is_none() && direct_prefill_cache_store_enabled() {
            self.keys = Some(ffi::contiguous(&new_keys_f16, false));
            self.v_packed = Some(ffi::contiguous(&v_packed_new, false));
            self.v_norms = Some(ffi::contiguous(&v_norms_new, false));
            self.offset = new_seq_len;
            return;
        }

        if self.keys.is_none() || (prev + new_seq_len) > self.buffer_seq_len() {
            let b = key_shape[0];
            let n_kv_heads = key_shape[1];
            let k_head_dim = key_shape[3];
            let v_packed_dim = v_packed_shape[3];

            let n_steps = (self.step + new_seq_len - 1) / self.step;
            let buf_size = n_steps * self.step;

            let new_k_buf = ffi::zeros(&[b, n_kv_heads, buf_size, k_head_dim], dtype::FLOAT16);
            let new_vp_buf = ffi::zeros(&[b, n_kv_heads, buf_size, v_packed_dim], dtype::UINT8);
            let new_vn_buf = ffi::zeros(&[b, n_kv_heads, buf_size, 1], dtype::FLOAT16);

            if self.keys.is_some() {
                if prev % self.step != 0 {
                    self.keys = Some(ffi::slice(
                        self.keys.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev, k_head_dim],
                    ));
                    self.v_packed = Some(ffi::slice(
                        self.v_packed.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev, v_packed_dim],
                    ));
                    self.v_norms = Some(ffi::slice(
                        self.v_norms.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev, 1],
                    ));
                }
                self.keys = Some(concatenate(self.keys.as_ref().unwrap(), &new_k_buf, 2));
                self.v_packed = Some(concatenate(self.v_packed.as_ref().unwrap(), &new_vp_buf, 2));
                self.v_norms = Some(concatenate(self.v_norms.as_ref().unwrap(), &new_vn_buf, 2));
            } else {
                self.keys = Some(new_k_buf);
                self.v_packed = Some(new_vp_buf);
                self.v_norms = Some(new_vn_buf);
            }
        }

        self.offset += new_seq_len;

        let k_shape = ffi::array_shape(self.keys.as_ref().unwrap());
        let vp_shape = ffi::array_shape(self.v_packed.as_ref().unwrap());
        let vn_shape = ffi::array_shape(self.v_norms.as_ref().unwrap());

        self.keys = Some(ffi::slice_update(
            self.keys.as_ref().unwrap(),
            &new_keys_f16,
            &[0, 0, prev, 0],
            &[k_shape[0], k_shape[1], self.offset, k_shape[3]],
        ));
        self.v_packed = Some(ffi::slice_update(
            self.v_packed.as_ref().unwrap(),
            &v_packed_new,
            &[0, 0, prev, 0],
            &[vp_shape[0], vp_shape[1], self.offset, vp_shape[3]],
        ));
        self.v_norms = Some(ffi::slice_update(
            self.v_norms.as_ref().unwrap(),
            &v_norms_new,
            &[0, 0, prev, 0],
            &[vn_shape[0], vn_shape[1], self.offset, 1],
        ));
    }

    /// Symmetric Turbo4 update path — quantizes both K and V to 4-bit
    /// PolarQuant indices using independent sign-vector pairs.
    ///
    /// Layout of stored buffers (step-aligned, grown lazily):
    /// - `k_packed`: `[B, H, capacity, K_dim/2]` UINT8 (K-side nibble-packed indices).
    /// - `k_norms`:  `[B, H, capacity, 1]` FP16 (per-token L2 of original K).
    /// - `v_packed`: `[B, H, capacity, V_dim/2]` UINT8 (V-side nibble-packed indices).
    /// - `v_norms`:  `[B, H, capacity, 1]` FP16 (per-token L2 of original V).
    ///
    /// Both `keys` and `values` stay `None` in this mode — the FP16 K/V
    /// tensors are reconstructed lazily on `update_and_fetch` via
    /// [`turbo::quant::dequantize_k_turbo4`] / [`turbo::quant::dequantize_v_turbo4`].
    ///
    /// **Safety**: callers must consult
    /// [`turbo::resolve_kv_cache_mode_for_model`] before constructing a cache
    /// in this mode for an arbitrary model. That function performs the
    /// symmetric-Turbo4 allowlist fallback and refuses the MLA latent families
    /// outright; see [`turbo::allowlist`] for the rationale. The head-dim
    /// `assert_eq!` below is the backstop for a caller that skips it, and is
    /// unconditional because a mismatch makes the K quantizer read past its
    /// sign vectors rather than merely return a poor answer.
    ///
    /// Used by: `KVCache::update` dispatch when `mode == KVCacheMode::Turbo4`
    fn update_turbo4_sym(
        &mut self,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
    ) {
        // Cast incoming K/V to FP16 to match the cache contract.
        let new_keys_f16 = ffi::astype(&new_keys, dtype::FLOAT16);
        let new_values_f16 = ffi::astype(&new_values, dtype::FLOAT16);

        // Lazy-init TurboQuantParams once we know the V head_dim. Both K and
        // V must share the same head_dim because attention requires Q·Kᵀ to
        // be a valid inner product — if the model used different head_dims
        // for K and V it would be a different architecture entirely. The
        // assertion below catches any future architecture that violates
        // this assumption.
        let v_shape = ffi::array_shape(&new_values_f16);
        let k_shape_in = ffi::array_shape(&new_keys_f16);
        assert_eq!(
            k_shape_in[3], v_shape[3],
            "symmetric Turbo4 requires K and V head_dim to match; \
             got K head_dim={} V head_dim={}. This cache holds two \
             differently-shaped streams (an MLA (kv_latent, k_pe) pair, or a \
             family whose K and V projections differ) and is incompatible \
             with this mode. Entry points resolve this to a supported mode \
             before the cache is built; see \
             `cache::turbo::resolve_kv_cache_mode_for_model`.",
            k_shape_in[3], v_shape[3],
        );
        if self.turbo_params.is_none() {
            let v_head_dim = v_shape[3] as u32;
            self.turbo_params = Some(turbo::TurboQuantParams::new(v_head_dim, self.turbo_seed));
        }
        let params = self
            .turbo_params
            .as_ref()
            .expect("turbo_params just initialised");

        let (k_packed_new, k_norms_new) = turbo::quant::quantize_k_turbo4(&new_keys_f16, params);
        let (v_packed_new, v_norms_new, v_rescale_new) =
            turbo::quant::quantize_v_turbo4(&new_values_f16, params);

        let key_shape = ffi::array_shape(&new_keys_f16);
        let new_seq_len = key_shape[2];
        let prev = self.offset;
        let k_packed_shape = ffi::array_shape(&k_packed_new);
        let v_packed_shape = ffi::array_shape(&v_packed_new);

        if prev == 0 && self.is_empty() && direct_prefill_cache_store_enabled() {
            self.k_packed = Some(ffi::contiguous(&k_packed_new, false));
            self.k_norms = Some(ffi::contiguous(&k_norms_new, false));
            self.v_packed = Some(ffi::contiguous(&v_packed_new, false));
            self.v_norms = Some(ffi::contiguous(&v_norms_new, false));
            self.v_rescale = Some(ffi::contiguous(&v_rescale_new, false));
            self.offset = new_seq_len;
            return;
        }

        if self.k_packed.is_none() || (prev + new_seq_len) > self.buffer_seq_len() {
            let b = key_shape[0];
            let n_kv_heads = key_shape[1];
            let k_packed_dim = k_packed_shape[3];
            let v_packed_dim = v_packed_shape[3];

            let n_steps = (self.step + new_seq_len - 1) / self.step;
            let buf_size = n_steps * self.step;

            let new_kp_buf = ffi::zeros(&[b, n_kv_heads, buf_size, k_packed_dim], dtype::UINT8);
            let new_kn_buf = ffi::zeros(&[b, n_kv_heads, buf_size, 1], dtype::FLOAT16);
            let new_vp_buf = ffi::zeros(&[b, n_kv_heads, buf_size, v_packed_dim], dtype::UINT8);
            let new_vn_buf = ffi::zeros(&[b, n_kv_heads, buf_size, 1], dtype::FLOAT16);
            let new_vr_buf = ffi::zeros(&[b, n_kv_heads, buf_size, 1], dtype::FLOAT16);

            if self.k_packed.is_some() {
                if prev % self.step != 0 {
                    self.k_packed = Some(ffi::slice(
                        self.k_packed.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev, k_packed_dim],
                    ));
                    self.k_norms = Some(ffi::slice(
                        self.k_norms.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev, 1],
                    ));
                    self.v_packed = Some(ffi::slice(
                        self.v_packed.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev, v_packed_dim],
                    ));
                    self.v_norms = Some(ffi::slice(
                        self.v_norms.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev, 1],
                    ));
                    if let Some(ref vr) = self.v_rescale {
                        self.v_rescale =
                            Some(ffi::slice(vr, &[0, 0, 0, 0], &[b, n_kv_heads, prev, 1]));
                    }
                }
                self.k_packed = Some(concatenate(self.k_packed.as_ref().unwrap(), &new_kp_buf, 2));
                self.k_norms = Some(concatenate(self.k_norms.as_ref().unwrap(), &new_kn_buf, 2));
                self.v_packed = Some(concatenate(self.v_packed.as_ref().unwrap(), &new_vp_buf, 2));
                self.v_norms = Some(concatenate(self.v_norms.as_ref().unwrap(), &new_vn_buf, 2));
                self.v_rescale = match self.v_rescale.as_ref() {
                    Some(vr) => Some(concatenate(vr, &new_vr_buf, 2)),
                    None => Some(new_vr_buf),
                };
            } else {
                self.k_packed = Some(new_kp_buf);
                self.k_norms = Some(new_kn_buf);
                self.v_packed = Some(new_vp_buf);
                self.v_norms = Some(new_vn_buf);
                self.v_rescale = Some(new_vr_buf);
            }
        }

        self.offset += new_seq_len;

        let kp_shape = ffi::array_shape(self.k_packed.as_ref().unwrap());
        let kn_shape = ffi::array_shape(self.k_norms.as_ref().unwrap());
        let vp_shape = ffi::array_shape(self.v_packed.as_ref().unwrap());
        let vn_shape = ffi::array_shape(self.v_norms.as_ref().unwrap());

        self.k_packed = Some(ffi::slice_update(
            self.k_packed.as_ref().unwrap(),
            &k_packed_new,
            &[0, 0, prev, 0],
            &[kp_shape[0], kp_shape[1], self.offset, kp_shape[3]],
        ));
        self.k_norms = Some(ffi::slice_update(
            self.k_norms.as_ref().unwrap(),
            &k_norms_new,
            &[0, 0, prev, 0],
            &[kn_shape[0], kn_shape[1], self.offset, 1],
        ));
        self.v_packed = Some(ffi::slice_update(
            self.v_packed.as_ref().unwrap(),
            &v_packed_new,
            &[0, 0, prev, 0],
            &[vp_shape[0], vp_shape[1], self.offset, vp_shape[3]],
        ));
        self.v_norms = Some(ffi::slice_update(
            self.v_norms.as_ref().unwrap(),
            &v_norms_new,
            &[0, 0, prev, 0],
            &[vn_shape[0], vn_shape[1], self.offset, 1],
        ));
        let vr_buf = self
            .v_rescale
            .as_ref()
            .expect("v_rescale lockstep with v_norms");
        let vr_shape = ffi::array_shape(vr_buf);
        self.v_rescale = Some(ffi::slice_update(
            vr_buf,
            &v_rescale_new,
            &[0, 0, prev, 0],
            &[vr_shape[0], vr_shape[1], self.offset, 1],
        ));
    }

    /// Turbo4Delegated update path — V-only hot/cold split with unified K
    ///
    /// **Phase 1: prefill / single-token append into hot tail.** Tokens land
    /// directly in the FP16 `keys`/`values` buffers, identical to the
    /// `update_fp16` path. No quantization runs.
    ///
    /// **Phase 2: prefill→decode transition.** Detected when `cold_offset == 0`
    /// and the incoming step is a single-token decode (`new_seq_len == 1`)
    /// against a populated cache (`offset > 0`). The current FP16 V body is
    /// **folded** into cold V storage: V is quantized into
    /// `v_packed`/`v_norms`/`v_rescale` via [`turbo::quant::quantize_v_turbo4`].
    /// The K side does *not* move — it stays in the unified `keys` buffer at
    /// `[0..offset]`. The hot V ring is then freshly allocated as a small ring
    /// (capacity = `step` × `ceil(hot_threshold / step)`) and the new decode
    /// token's V is appended. K just slice-updates into `keys[offset]` like
    /// FP16 mode.
    ///
    /// **Phase 3: subsequent decode.** K tokens append to the unified K
    /// buffer at `keys[offset]`; V tokens append to the V hot ring at
    /// `values[hot_offset()]`. When `hot_offset() > hot_threshold`, the
    /// oldest [`turbo::DELEGATED_FOLD_BLOCK`]-token block of V is folded
    /// into cold V storage (the K side just observes `cold_offset += block`
    /// — no K data movement). If the hot V ring ever exceeds
    /// [`turbo::DELEGATED_HOT_MAX`], an extra fold runs synchronously.
    ///
    /// Layout of stored buffers in delegated mode:
    /// - `keys`: unified FP16 K buffer, `[B, H, k_capacity, K_dim]`. Visible
    ///   length is `offset` — same shape contract as `KVCacheMode::Fp16`.
    ///   No cold/hot split for K.
    /// - `values`: V hot ring FP16, `[B, H, v_hot_capacity, V_dim]`.
    ///   Visible length is `hot_offset() = offset - cold_offset`.
    ///   In the opt-in FP16 fast path this same field is a unified FP16 V
    ///   buffer with visible length `offset`; the packed sidecars are retained
    ///   but are not read by attention.
    /// - `v_packed`: cold V Turbo4 indices, `[B, H, cold_capacity, V_dim/2]` u8.
    /// - `v_norms`: cold V per-token norms, `[B, H, cold_capacity, 1]` fp16.
    ///
    /// Used by: `KVCache::update` dispatch when `mode == KVCacheMode::Turbo4Delegated`
    /// (K unification:).
    fn update_turbo4_delegated(
        &mut self,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
    ) {
        let new_keys_f16 = ffi::astype(&new_keys, dtype::FLOAT16);
        let new_values_f16 = ffi::astype(&new_values, dtype::FLOAT16);

        if self.delegated_fp16_fast_path {
            self.update_turbo4_delegated_fp16_fast_path(&new_keys_f16, &new_values_f16);
            return;
        }

        let key_shape = ffi::array_shape(&new_keys_f16);
        let new_seq_len = key_shape[2];

        // Detect the prefill→decode transition: cold is empty, hot V already
        // has tokens, and this is a single-token decode step. We fold the
        // entire FP16 V body into cold V storage *before* appending the new
        // token so the first decode step sees the fully compressed V state.
        // The K side does not move — it stays unified in `keys`.
        if self.cold_offset == 0
            && self.offset > 0
            && new_seq_len == 1
            && self.values.is_some()
            && self.keys.is_some()
        {
            self.fold_hot_to_cold_full();
            // After fold_hot_to_cold_full(), `values` is reset to a fresh hot
            // V ring of capacity = ceil_step(hot_threshold); `keys` is
            // untouched (unified-K invariant).
        }

        // K side: ensure the unified `keys` buffer can hold `offset + new_seq_len`.
        // Growth follows the same step-aligned policy as `update_fp16`.
        let prev_offset = self.offset;
        let needed_k = prev_offset + new_seq_len;
        if self.keys.is_none() || needed_k > self.k_buffer_seq_len() {
            self.grow_unified_k_buffer(&new_keys_f16, needed_k);
        }

        // V side: ensure the hot V ring can hold `prev_hot + new_seq_len`.
        // Hot ring is anchored at `hot_threshold` so the first
        // decode-time allocation absorbs roughly one fold-period of tokens.
        let prev_hot = self.offset - self.cold_offset;
        let needed_v = prev_hot + new_seq_len;
        if self.values.is_none() || needed_v > self.v_hot_buffer_seq_len() {
            self.grow_hot_v_buffer(&new_values_f16, needed_v);
        }

        // Slice-update K at position `prev_offset` (unified buffer) and V at
        // position `prev_hot` (hot ring).
        let k_shape = ffi::array_shape(self.keys.as_ref().unwrap());
        let v_shape = ffi::array_shape(self.values.as_ref().unwrap());
        self.keys = Some(ffi::slice_update(
            self.keys.as_ref().unwrap(),
            &new_keys_f16,
            &[0, 0, prev_offset, 0],
            &[
                k_shape[0],
                k_shape[1],
                prev_offset + new_seq_len,
                k_shape[3],
            ],
        ));
        self.values = Some(ffi::slice_update(
            self.values.as_ref().unwrap(),
            &new_values_f16,
            &[0, 0, prev_hot, 0],
            &[v_shape[0], v_shape[1], prev_hot + new_seq_len, v_shape[3]],
        ));
        self.offset += new_seq_len;

        // Periodic fold: if hot V tail exceeded the threshold (and cold is now
        // populated, so we are in steady-state decode), fold one block.
        // Repeat synchronously while we are still over the hard `HOT_MAX` cap;
        // a single fold of `DELEGATED_FOLD_BLOCK` tokens is normally enough to
        // bring us back inside the threshold.
        if self.cold_offset > 0 {
            while self.hot_offset() > self.hot_threshold {
                let block = turbo::DELEGATED_FOLD_BLOCK.min(self.hot_offset());
                self.fold_hot_block_to_cold(block);
                if self.hot_offset() <= turbo::DELEGATED_HOT_MAX {
                    break;
                }
            }
        }
    }

    /// Turbo4Delegated FP16 working-set variant.
    ///
    /// This mirrors TurboQuant+'s delegated KVCache optimization: the packed V
    /// sidecars are maintained for measurement / future memory recovery, but
    /// decode attention reads a unified FP16 V buffer through native SDPA. The
    /// default Turbo4Delegated path below remains compressed-only for cold V.
    ///
    /// Used by: `update_turbo4_delegated` when
    /// `MLXCEL_TURBO4_DELEGATED_FP16_FAST_PATH=1`.
    fn update_turbo4_delegated_fp16_fast_path(
        &mut self,
        new_keys_f16: &MlxArray,
        new_values_f16: &MlxArray,
    ) {
        let key_shape = ffi::array_shape(new_keys_f16);
        let new_seq_len = key_shape[2];
        let prev_offset = self.offset;
        let needed = prev_offset + new_seq_len;

        if self.keys.is_none() || needed > self.k_buffer_seq_len() {
            self.grow_unified_k_buffer(new_keys_f16, needed);
        }
        if self.values.is_none() || needed > self.v_hot_buffer_seq_len() {
            self.grow_unified_v_buffer(new_values_f16, needed);
        }

        let k_shape = ffi::array_shape(self.keys.as_ref().unwrap());
        let v_shape = ffi::array_shape(self.values.as_ref().unwrap());
        self.keys = Some(ffi::slice_update(
            self.keys.as_ref().unwrap(),
            new_keys_f16,
            &[0, 0, prev_offset, 0],
            &[k_shape[0], k_shape[1], needed, k_shape[3]],
        ));
        self.values = Some(ffi::slice_update(
            self.values.as_ref().unwrap(),
            new_values_f16,
            &[0, 0, prev_offset, 0],
            &[v_shape[0], v_shape[1], needed, v_shape[3]],
        ));
        self.offset = needed;

        if self.delegated_fp16_sidecar_policy == turbo::DelegatedFp16SidecarPolicy::Predecode {
            if self.cold_offset == 0 && prev_offset > 0 && new_seq_len == 1 {
                self.fold_unified_v_range_to_cold(0, prev_offset);
            }

            while self.cold_offset > 0 && self.hot_offset() > self.hot_threshold {
                let block = turbo::DELEGATED_FOLD_BLOCK.min(self.hot_offset());
                self.fold_unified_v_range_to_cold(self.cold_offset, block);
                if self.hot_offset() <= turbo::DELEGATED_HOT_MAX {
                    break;
                }
            }
        }
    }

    /// Capacity (sequence dimension) of the unified `keys` buffer in
    /// Turbo4Delegated mode. Returns 0 when `keys` is None.
    fn k_buffer_seq_len(&self) -> i32 {
        match self.keys.as_ref() {
            Some(k) => {
                let s = ffi::array_shape(k);
                if s.len() >= 3 { s[2] } else { 0 }
            }
            None => 0,
        }
    }

    /// Capacity (sequence dimension) of the V hot ring `values` buffer in
    /// Turbo4Delegated mode. Returns 0 when `values` is None.
    fn v_hot_buffer_seq_len(&self) -> i32 {
        match self.values.as_ref() {
            Some(v) => {
                let s = ffi::array_shape(v);
                if s.len() >= 3 { s[2] } else { 0 }
            }
            None => 0,
        }
    }

    /// Allocate (or grow) the unified FP16 K buffer for Turbo4Delegated mode
    ///
    /// Capacity is rounded up to a multiple of `step`, identical to
    /// `update_fp16`'s growth policy. Existing visible `offset` K tokens are
    /// copied into the new buffer so subsequent slice-updates at `offset`
    /// land in the right place.
    ///
    /// Used by: `update_turbo4_delegated` when the K buffer needs to grow.
    fn grow_unified_k_buffer(&mut self, new_keys_f16: &MlxArray, needed_seq_len: i32) {
        let key_shape = ffi::array_shape(new_keys_f16);
        let b = key_shape[0];
        let n_kv_heads = key_shape[1];
        let k_head_dim = key_shape[3];

        let n_steps = (needed_seq_len + self.step - 1) / self.step;
        let buf_size = (n_steps * self.step).max(self.step);

        let new_k = ffi::zeros(&[b, n_kv_heads, buf_size, k_head_dim], dtype::FLOAT16);
        let prev = self.offset;
        if prev > 0 && self.keys.is_some() {
            // Copy existing K tokens into the fresh buffer at position 0.
            let old_k = self.keys.as_ref().unwrap();
            let old_k_shape = ffi::array_shape(old_k);
            let old_k_slice = ffi::slice(
                old_k,
                &[0, 0, 0, 0],
                &[old_k_shape[0], old_k_shape[1], prev, old_k_shape[3]],
            );
            self.keys = Some(ffi::slice_update(
                &new_k,
                &old_k_slice,
                &[0, 0, 0, 0],
                &[b, n_kv_heads, prev, k_head_dim],
            ));
        } else {
            self.keys = Some(new_k);
        }
    }

    /// Allocate (or grow) the FP16 V hot ring for Turbo4Delegated mode.
    ///
    /// Capacity is rounded up to a multiple of `step` and anchored at
    /// `hot_threshold` so the first decode-time allocation absorbs roughly
    /// one fold-period of V tokens before growing. Existing visible
    /// `hot_offset()` V tokens are copied into the new buffer so subsequent
    /// slice-updates land on the right tokens.
    ///
    /// Used by: `update_turbo4_delegated` when the V hot ring needs to grow.
    fn grow_hot_v_buffer(&mut self, new_values_f16: &MlxArray, needed_seq_len: i32) {
        let val_shape = ffi::array_shape(new_values_f16);
        let b = val_shape[0];
        let n_kv_heads = val_shape[1];
        let v_head_dim = val_shape[3];

        let target = needed_seq_len.max(self.hot_threshold);
        let n_steps = (target + self.step - 1) / self.step;
        let buf_size = (n_steps * self.step).max(self.step);

        let new_v = ffi::zeros(&[b, n_kv_heads, buf_size, v_head_dim], dtype::FLOAT16);

        let prev_hot = self.offset - self.cold_offset;
        if prev_hot > 0 && self.values.is_some() {
            let old_v = self.values.as_ref().unwrap();
            let old_v_shape = ffi::array_shape(old_v);
            let old_v_slice = ffi::slice(
                old_v,
                &[0, 0, 0, 0],
                &[old_v_shape[0], old_v_shape[1], prev_hot, old_v_shape[3]],
            );
            self.values = Some(ffi::slice_update(
                &new_v,
                &old_v_slice,
                &[0, 0, 0, 0],
                &[b, n_kv_heads, prev_hot, v_head_dim],
            ));
        } else {
            self.values = Some(new_v);
        }
    }

    /// Allocate (or grow) the unified FP16 V buffer used by the opt-in
    /// Turbo4Delegated fast path.
    ///
    /// Used by: `update_turbo4_delegated_fp16_fast_path`.
    fn grow_unified_v_buffer(&mut self, new_values_f16: &MlxArray, needed_seq_len: i32) {
        let val_shape = ffi::array_shape(new_values_f16);
        let b = val_shape[0];
        let n_kv_heads = val_shape[1];
        let v_head_dim = val_shape[3];

        let n_steps = (needed_seq_len + self.step - 1) / self.step;
        let buf_size = (n_steps * self.step).max(self.step);

        let new_v = ffi::zeros(&[b, n_kv_heads, buf_size, v_head_dim], dtype::FLOAT16);
        let prev = self.offset;
        if prev > 0 && self.values.is_some() {
            let old_v = self.values.as_ref().unwrap();
            let old_v_shape = ffi::array_shape(old_v);
            let old_v_slice = ffi::slice(
                old_v,
                &[0, 0, 0, 0],
                &[old_v_shape[0], old_v_shape[1], prev, old_v_shape[3]],
            );
            self.values = Some(ffi::slice_update(
                &new_v,
                &old_v_slice,
                &[0, 0, 0, 0],
                &[b, n_kv_heads, prev, v_head_dim],
            ));
        } else {
            self.values = Some(new_v);
        }
    }

    /// Fold the entire FP16 V hot body into cold V storage.
    ///
    /// Used for the prefill→decode transition: the V hot body is quantized
    /// into the packed `v_packed`/`v_norms`/`v_rescale` sidecars and the V
    /// hot ring is then re-allocated empty so subsequent decode tokens see a
    /// fresh ring. The K side does *not* move — the unified `keys` buffer
    /// stays untouched (unifies K storage and removes the cold/hot split for K). `cold_offset` advances by `prev_hot`; the K data at
    /// positions `[0..cold_offset]` is logically the "cold K" but lives in
    /// the same buffer as the hot K tokens.
    ///
    /// Used by: `update_turbo4_delegated` on the prefill→decode transition.
    fn fold_hot_to_cold_full(&mut self) {
        let prev_hot = self.offset - self.cold_offset;
        if prev_hot <= 0 || self.values.is_none() {
            return;
        }
        // Pull the visible V hot region out as a fresh fp16 slice.
        let hot_v = self.values.as_ref().unwrap();
        let hv_shape = ffi::array_shape(hot_v);
        let hot_v_slice = ffi::slice(
            hot_v,
            &[0, 0, 0, 0],
            &[hv_shape[0], hv_shape[1], prev_hot, hv_shape[3]],
        );

        // Quantize V before consuming the slice. K is not touched here.
        if self.turbo_params.is_none() {
            let v_head_dim = hv_shape[3] as u32;
            self.turbo_params = Some(turbo::TurboQuantParams::new(v_head_dim, self.turbo_seed));
        }
        let params = self
            .turbo_params
            .as_ref()
            .expect("turbo_params just initialised");
        let (v_packed_new, v_norms_new, v_rescale_new) =
            turbo::quant::quantize_v_turbo4(&hot_v_slice, params);

        // Append the produced cold V buffers (cold V is empty before the full
        // fold). `cold_offset` advances by `prev_hot` inside `append_cold_block`.
        self.append_cold_block(&v_packed_new, &v_norms_new, &v_rescale_new, prev_hot);

        // Reset the V hot ring to a freshly-allocated buffer sized for the
        // configured hot_threshold (rounded up to step). K is unified —
        // `keys` already holds all `offset` tokens at FP16 and is left
        // untouched.
        let b = hv_shape[0];
        let n_kv_heads = hv_shape[1];
        let v_head_dim = hv_shape[3];
        let target = self.hot_threshold;
        let n_steps = (target + self.step - 1) / self.step;
        let buf_size = (n_steps * self.step).max(self.step);
        self.values = Some(ffi::zeros(
            &[b, n_kv_heads, buf_size, v_head_dim],
            dtype::FLOAT16,
        ));
        // self.offset stays where it was (offset = cold_offset + 0).
    }

    /// Fold the oldest `block` tokens of the V hot ring into cold V storage
    /// and shift the remaining hot V tokens left by `block` positions
    ///
    /// The K side is unified — `keys[cold_offset..cold_offset+block]` already
    /// holds the K tokens that are logically being "folded". `cold_offset`
    /// advances by `block` inside `append_cold_block` and the K data simply
    /// stays where it is.
    ///
    /// Used by: steady-state decode in `update_turbo4_delegated` whenever
    /// `hot_offset() > hot_threshold`.
    fn fold_hot_block_to_cold(&mut self, block: i32) {
        if block <= 0 {
            return;
        }
        let prev_hot = self.offset - self.cold_offset;
        let block = block.min(prev_hot);
        if block == 0 {
            return;
        }

        let hot_v = self
            .values
            .as_ref()
            .expect("hot values must exist for fold");
        let hv_shape = ffi::array_shape(hot_v);
        let b = hv_shape[0];
        let n_kv_heads = hv_shape[1];
        let v_head_dim = hv_shape[3];

        // Slice the [0:block] window — these are the oldest hot V tokens.
        let hot_v_old = ffi::slice(hot_v, &[0, 0, 0, 0], &[b, n_kv_heads, block, v_head_dim]);

        // Quantize V. Inline the `turbo_params` lookup so the immutable
        // borrow ends before `append_cold_block` (which takes `&mut self`).
        let (v_packed_new, v_norms_new, v_rescale_new) = turbo::quant::quantize_v_turbo4(
            &hot_v_old,
            self.turbo_params
                .as_ref()
                .expect("turbo_params must be set after first fold_hot_to_cold_full"),
        );

        // Pre-compute the V hot-ring keep slice BEFORE any mutable borrow on
        // self. Once `hot_v_keep` is owned, the immutable borrow on
        // `self.values` (held via `hot_v`) can be released by NLL, freeing
        // the path for `&mut self` calls.
        let remaining = prev_hot - block;
        let hot_v_keep = if remaining > 0 {
            Some(ffi::slice(
                hot_v,
                &[0, 0, block, 0],
                &[b, n_kv_heads, prev_hot, v_head_dim],
            ))
        } else {
            None
        };
        // hot_v is no longer used past this point — NLL releases the
        // immutable borrow on self.values here.

        // Append V into cold storage (which is non-empty here — the cold V
        // prefix was already populated by the prefill→decode full fold).
        // `cold_offset` advances by `block`; the K side is unified and needs
        // no data movement.
        self.append_cold_block(&v_packed_new, &v_norms_new, &v_rescale_new, block);

        // Shift the remaining V hot tail [block..prev_hot] left into
        // [0..prev_hot-block] so subsequent slice-updates see contiguous
        // tokens at the front of the ring.
        if let Some(hot_v_keep) = hot_v_keep {
            self.values = Some(ffi::slice_update(
                self.values.as_ref().unwrap(),
                &hot_v_keep,
                &[0, 0, 0, 0],
                &[b, n_kv_heads, remaining, v_head_dim],
            ));
        }
        // self.offset is unchanged: cold_offset += block, hot_len -= block.
        // The total length stays the same. K side is unaffected — `keys`
        // already holds all `offset` tokens at FP16.
    }

    /// Fold an absolute `[start, start + block)` window from the unified FP16
    /// V buffer into packed cold V sidecars without dropping the FP16 source.
    ///
    /// Used by: `update_turbo4_delegated_fp16_fast_path`.
    fn fold_unified_v_range_to_cold(&mut self, start: i32, block: i32) {
        if block <= 0 {
            return;
        }
        debug_assert_eq!(
            start, self.cold_offset,
            "unified V folds must append exactly at the cold boundary"
        );

        let values = self
            .values
            .as_ref()
            .expect("unified values must exist for FP16 fast-path fold");
        let v_shape = ffi::array_shape(values);
        let b = v_shape[0];
        let n_kv_heads = v_shape[1];
        let v_head_dim = v_shape[3];
        let end = (start + block).min(self.offset);
        if end <= start {
            return;
        }
        let block = end - start;
        let v_slice = ffi::slice(values, &[0, 0, start, 0], &[b, n_kv_heads, end, v_head_dim]);

        if self.turbo_params.is_none() {
            self.turbo_params = Some(turbo::TurboQuantParams::new(
                v_head_dim as u32,
                self.turbo_seed,
            ));
        }
        let params = self
            .turbo_params
            .as_ref()
            .expect("turbo_params just initialised");
        let (v_packed_new, v_norms_new, v_rescale_new) =
            turbo::quant::quantize_v_turbo4(&v_slice, params);

        self.append_cold_block(&v_packed_new, &v_norms_new, &v_rescale_new, block);
    }

    /// Append a `block`-token chunk to the cold V storage buffers, growing
    /// them (in `step`-sized increments) when the existing capacity does not
    /// fit (V-only — K is unified, no cold-K buffer to update).
    ///
    /// Inputs are the freshly-prepared cold V tensors:
    /// - `v_packed_block`:  `[B, H, block, V_dim/2]` u8   — appended to `v_packed`.
    /// - `v_norms_block`:   `[B, H, block, 1]`      fp16  — appended to `v_norms`.
    /// - `v_rescale_block`: `[B, H, block, 1]`      fp16  — appended to `v_rescale`
    ///   (precomputed Sparse-V kernel rescale, lockstep with `v_norms`).
    ///
    /// Updates `cold_offset` by `block`. Used by both the full prefill→decode
    /// fold and the steady-state per-block fold.
    fn append_cold_block(
        &mut self,
        v_packed_block: &MlxArray,
        v_norms_block: &MlxArray,
        v_rescale_block: &MlxArray,
        block: i32,
    ) {
        let vp_shape = ffi::array_shape(v_packed_block);
        let _vn_shape = ffi::array_shape(v_norms_block);
        let b = vp_shape[0];
        let n_kv_heads = vp_shape[1];
        let v_packed_dim = vp_shape[3];

        let prev_cold = self.cold_offset;
        let needed = prev_cold + block;

        // Grow cold V buffers if needed.
        let cold_cap = match &self.v_packed {
            Some(vp) => {
                let s = ffi::array_shape(vp);
                if s.len() >= 3 { s[2] } else { 0 }
            }
            None => 0,
        };
        if needed > cold_cap {
            let n_steps = (needed + self.step - 1) / self.step;
            let buf_size = n_steps * self.step;
            let new_vp = ffi::zeros(&[b, n_kv_heads, buf_size, v_packed_dim], dtype::UINT8);
            let new_vn = ffi::zeros(&[b, n_kv_heads, buf_size, 1], dtype::FLOAT16);
            let new_vr = ffi::zeros(&[b, n_kv_heads, buf_size, 1], dtype::FLOAT16);
            if self.v_packed.is_some() && prev_cold > 0 {
                let old_vp = self.v_packed.as_ref().unwrap();
                let old_vn = self.v_norms.as_ref().unwrap();
                let old_vp_slice = ffi::slice(
                    old_vp,
                    &[0, 0, 0, 0],
                    &[b, n_kv_heads, prev_cold, v_packed_dim],
                );
                let old_vn_slice =
                    ffi::slice(old_vn, &[0, 0, 0, 0], &[b, n_kv_heads, prev_cold, 1]);
                let old_vr_slice = self
                    .v_rescale
                    .as_ref()
                    .map(|vr| ffi::slice(vr, &[0, 0, 0, 0], &[b, n_kv_heads, prev_cold, 1]));
                self.v_packed = Some(ffi::slice_update(
                    &new_vp,
                    &old_vp_slice,
                    &[0, 0, 0, 0],
                    &[b, n_kv_heads, prev_cold, v_packed_dim],
                ));
                self.v_norms = Some(ffi::slice_update(
                    &new_vn,
                    &old_vn_slice,
                    &[0, 0, 0, 0],
                    &[b, n_kv_heads, prev_cold, 1],
                ));
                self.v_rescale = Some(match old_vr_slice {
                    Some(s) => ffi::slice_update(
                        &new_vr,
                        &s,
                        &[0, 0, 0, 0],
                        &[b, n_kv_heads, prev_cold, 1],
                    ),
                    None => new_vr,
                });
            } else {
                self.v_packed = Some(new_vp);
                self.v_norms = Some(new_vn);
                self.v_rescale = Some(new_vr);
            }
        }

        // Slice-update the new V block at position prev_cold.
        let after = prev_cold + block;
        let vp_buf = self.v_packed.as_ref().unwrap();
        let vn_buf = self.v_norms.as_ref().unwrap();
        let vp_buf_shape = ffi::array_shape(vp_buf);
        let vn_buf_shape = ffi::array_shape(vn_buf);
        self.v_packed = Some(ffi::slice_update(
            vp_buf,
            v_packed_block,
            &[0, 0, prev_cold, 0],
            &[vp_buf_shape[0], vp_buf_shape[1], after, vp_buf_shape[3]],
        ));
        self.v_norms = Some(ffi::slice_update(
            vn_buf,
            v_norms_block,
            &[0, 0, prev_cold, 0],
            &[vn_buf_shape[0], vn_buf_shape[1], after, 1],
        ));
        let vr_buf = self
            .v_rescale
            .as_ref()
            .expect("v_rescale lockstep with v_norms in append_cold_block");
        let vr_buf_shape = ffi::array_shape(vr_buf);
        self.v_rescale = Some(ffi::slice_update(
            vr_buf,
            v_rescale_block,
            &[0, 0, prev_cold, 0],
            &[vr_buf_shape[0], vr_buf_shape[1], after, 1],
        ));

        self.cold_offset += block;
        // retired the `cold_v_dequant_cache` memo: the fused
        // kernel reads packed cold V directly, so the cold body changing has
        // no host-side cached state to invalidate.
    }

    /// Returns `true` if this cache entry supports trimming via [`KVCache::trim`].
    ///
    /// All `KVCache` variants (Fp16, Int8, Turbo4*, Turbo3Asym) support trim.
    /// This method exists as a mirror of the upstream mlx-lm `is_trimmable()`
    /// (`models/cache.py`) and is consumed by `can_trim_prompt_cache` to let
    /// speculative decoding fail fast when a non-trimmable cache type would
    /// otherwise silently corrupt the cache rewind logic.
    ///
    /// Used by: `can_trim_prompt_cache` (speculative decoding validation)
    #[inline]
    pub fn is_trimmable(&self) -> bool {
        true
    }

    /// Trim the last `n` entries from the cache.
    ///
    /// Returns the number of entries actually trimmed.
    ///
    /// In `Fp16` and `Int8` modes this is a **logical rewind**: only `offset`
    /// moves, the step-aligned buffers (scale sidecars included) keep their
    /// allocation, and the next `update_*` overwrites the abandoned slots
    /// through the same `slice_update` it always uses. Every reader slices to
    /// `buffer_idx()` rather than trusting the buffer's physical length, which
    /// is already the normal state between growths. This is the contract
    /// [`RotatingKVCache::trim`] has always had, and it makes a speculative
    /// rollback cost O(1) instead of an O(context) buffer rewrite per round
    /// (issue #1209).
    ///
    /// The quantized-sidecar modes keep the physical trim:
    /// In Turbo4Asym mode the V-packed and V-norms buffers are also trimmed.
    /// In Turbo4 (symmetric) mode both the K- and V-side packed sidecars are
    /// trimmed.
    /// In Turbo4Delegated mode the hot tail is shrunk first; only when the
    /// requested trim depth exceeds the hot tail does the cold storage get
    /// touched. This mirrors speculative decoding's "rewind one block" pattern
    /// from `update_turbo4_asym` and avoids paying for a re-quantize on the
    /// common short-rewind case.
    /// A pool-backed cache rewinds its block table in the shared pool instead.
    /// Used by: speculative decoding cache rewinds, padded-prefill pad trims
    pub fn trim(&mut self, n: i32) -> i32 {
        // Clamp against the live window length, not the monotonic offset:
        // after a `trim_front`-induced live_start advance we must not roll
        // `self.offset` below `self.live_start`, otherwise the slot
        // arithmetic in subsequent `update_*` calls breaks. With
        // `live_start == 0` (the common case) this is bit-identical to
        // clamping against `self.offset`.
        let n = n.min(self.live_len());
        if n <= 0 {
            return 0;
        }
        // Pool-backed caches keep no dense `keys`/`values` buffers (#121); the
        // block table is the authoritative store, so rewind it instead of the
        // dense buffer slicing below (which would `unwrap` a `None` buffer).
        // `offset` moves with it: it is the next RoPE position and has to agree
        // with the pool's write position.
        if let Some(backing) = self.paged_backing.as_ref() {
            let trimmed = backing
                .pool
                .borrow_mut()
                .rewind_tokens(
                    &mut backing.state.borrow_mut(),
                    backing.layer_idx,
                    n as usize,
                )
                .expect("PagedBlockPool::rewind_tokens failed for pool-backed cache")
                as i32;
            self.offset -= trimmed;
            return trimmed;
        }
        // Turbo4Delegated: hot-first trim. Tokens to remove from cold = max(0, n - hot_len).
        // We adjust cold_offset and offset, then fall through to the per-mode buffer slicing
        // logic below to keep the buffers consistent with the new offsets.
        let mut hot_trim = 0_i32;
        let mut cold_trim = 0_i32;
        if self.mode == KVCacheMode::Turbo4Delegated {
            let hot_len = self.offset - self.cold_offset;
            hot_trim = n.min(hot_len);
            cold_trim = (n - hot_trim).max(0);
        }
        self.offset -= n;
        if self.mode == KVCacheMode::Turbo4Delegated {
            self.cold_offset -= cold_trim;
        }
        // After `self.offset -= n`, the live window length is
        // `self.offset - self.live_start`. Use that for the buffer-slot
        // slice upper bound so trim stays consistent under a non-zero
        // `live_start` (+ speculative-decode rewind composing).
        // `live_start` stays at `0` for Turbo modes because `trim_front`
        // refuses to advance it for them, so the Turbo branches below that
        // still use `self.offset` continue to be correct.
        let live_len_after = self.offset - self.live_start;
        if live_len_after == 0 {
            self.keys = None;
            self.values = None;
            self.key_scales = None;
            self.val_scales = None;
            self.v_packed = None;
            self.v_norms = None;
            self.v_rescale = None;
            self.k_packed = None;
            self.k_norms = None;
            self.cold_offset = 0;
            // Clear turbo_params so the next quantize call rebuilds it from
            // scratch (required if the caller reuses this cache slot with a
            // different head_dim). LOW-1 fix. The 3-bit
            // `turbo3_params` follows the same contract.
            self.turbo_params = None;
            self.turbo3_params = None;
            // retired the cold-V dequant memo — nothing to drop.
        } else if self.mode == KVCacheMode::Turbo4Delegated {
            // K is unified — slice `keys` to `self.offset` like
            // `Fp16` mode. V hot ring trims to the new hot length first; cold
            // V sidecars trim only when the requested depth exceeded the hot
            // V tail (`cold_trim > 0`).
            let new_hot_len = self.offset - self.cold_offset;
            if let Some(ref k) = self.keys {
                let k_shape = ffi::array_shape(k);
                self.keys = Some(ffi::slice(
                    k,
                    &[0, 0, 0, 0],
                    &[k_shape[0], k_shape[1], self.offset, k_shape[3]],
                ));
            }
            if let Some(ref v) = self.values {
                let v_shape = ffi::array_shape(v);
                let visible_v_len = if self.delegated_fp16_fast_path {
                    self.offset
                } else {
                    new_hot_len
                };
                if visible_v_len > 0 {
                    self.values = Some(ffi::slice(
                        v,
                        &[0, 0, 0, 0],
                        &[v_shape[0], v_shape[1], visible_v_len, v_shape[3]],
                    ));
                }
            }
            // If the cold portion shrank (n exceeded the hot V tail), re-slice
            // the V cold sidecars to the new cold_offset. K is unified — the
            // already-sliced `keys` covers the new total length, no separate
            // cold-K trim is needed.
            if cold_trim > 0 {
                if let Some(ref vp) = self.v_packed {
                    let vp_shape = ffi::array_shape(vp);
                    self.v_packed = Some(ffi::slice(
                        vp,
                        &[0, 0, 0, 0],
                        &[vp_shape[0], vp_shape[1], self.cold_offset, vp_shape[3]],
                    ));
                }
                if let Some(ref vn) = self.v_norms {
                    let vn_shape = ffi::array_shape(vn);
                    self.v_norms = Some(ffi::slice(
                        vn,
                        &[0, 0, 0, 0],
                        &[vn_shape[0], vn_shape[1], self.cold_offset, 1],
                    ));
                }
                if let Some(ref vr) = self.v_rescale {
                    let vr_shape = ffi::array_shape(vr);
                    self.v_rescale = Some(ffi::slice(
                        vr,
                        &[0, 0, 0, 0],
                        &[vr_shape[0], vr_shape[1], self.cold_offset, 1],
                    ));
                }
                // retired the cold-V dequant memo — nothing to
                // drop when the cold V body shrinks.
            }
            // Suppress unused-variable warnings in non-delegated branches.
            let _ = hot_trim;
        } else if matches!(
            self.mode,
            KVCacheMode::Fp16 | KVCacheMode::Int8 | KVCacheMode::Q4
        ) {
            // Dense modes: the `self.offset -= n` above IS the trim. The
            // buffers (scale sidecars included) keep their step-aligned
            // capacity; every reader slices to `buffer_idx()`
            // (`update_and_fetch`, `keys_view`, `trim_front_keep_sink`, the
            // detached-handle `trim_to`), and the next `slice_update`
            // overwrites the abandoned slots. Re-slicing here cost an
            // O(context) copy per speculative round, plus a second one in the
            // next `update_*` regrow because the capacity was gone
            // (issue #1209).
        } else {
            // Turbo modes keep the physical buffer-prefix trim. Their packed
            // sidecars feed fused kernels and fold/dequant helpers that have
            // not been audited for a stale tail beyond the live window, and
            // the speculative rollbacks this rewind serves run on Fp16/Int8
            // caches; an O(context) slice on an explicit Turbo trim is the
            // status quo, kept until those consumers are audited
            // (issue #1209).
            //
            // The slice upper bound for K/V is the post-trim *live* window
            // length (`live_len_after`); `live_start == 0` for Turbo modes so
            // it equals `self.offset` and the sidecar slices below match.
            // Trim keys (fp16 K in Turbo4Asym/Turbo3Asym; None in symmetric
            // Turbo4 pre-init, whose K lives in `k_packed`).
            if let Some(ref k) = self.keys {
                let k_shape = ffi::array_shape(k);
                self.keys = Some(ffi::slice(
                    k,
                    &[0, 0, 0, 0],
                    &[k_shape[0], k_shape[1], live_len_after, k_shape[3]],
                ));
            }
            if let Some(ref v) = self.values {
                let v_shape = ffi::array_shape(v);
                self.values = Some(ffi::slice(
                    v,
                    &[0, 0, 0, 0],
                    &[v_shape[0], v_shape[1], live_len_after, v_shape[3]],
                ));
            }
            // Trim Turbo4* V sidecars (per-token; speculative-decode rewinds
            // <1 block at a time so we never need to re-quantize a partial
            // block — the trimmed tail is already block-aligned in the buffer).
            // `Turbo4Asym`, `Turbo4`, and `Turbo3Asym` all carry
            // the V sidecars; only `Turbo4` (symmetric) additionally carries
            // the K-side sidecars.
            if matches!(
                self.mode,
                KVCacheMode::Turbo4Asym | KVCacheMode::Turbo4 | KVCacheMode::Turbo3Asym
            ) {
                if let Some(ref vp) = self.v_packed {
                    let vp_shape = ffi::array_shape(vp);
                    self.v_packed = Some(ffi::slice(
                        vp,
                        &[0, 0, 0, 0],
                        &[vp_shape[0], vp_shape[1], self.offset, vp_shape[3]],
                    ));
                }
                if let Some(ref vn) = self.v_norms {
                    let vn_shape = ffi::array_shape(vn);
                    self.v_norms = Some(ffi::slice(
                        vn,
                        &[0, 0, 0, 0],
                        &[vn_shape[0], vn_shape[1], self.offset, 1],
                    ));
                }
                // v_rescale: tracks v_norms lockstep. Turbo3Asym
                // never populates v_rescale (3-bit V kernel does not exist),
                // so the `if let Some(...)` guard handles that case.
                if let Some(ref vr) = self.v_rescale {
                    let vr_shape = ffi::array_shape(vr);
                    self.v_rescale = Some(ffi::slice(
                        vr,
                        &[0, 0, 0, 0],
                        &[vr_shape[0], vr_shape[1], self.offset, 1],
                    ));
                }
            }
            // K-side sidecars are present only in symmetric Turbo4.
            if self.mode == KVCacheMode::Turbo4 {
                if let Some(ref kp) = self.k_packed {
                    let kp_shape = ffi::array_shape(kp);
                    self.k_packed = Some(ffi::slice(
                        kp,
                        &[0, 0, 0, 0],
                        &[kp_shape[0], kp_shape[1], self.offset, kp_shape[3]],
                    ));
                }
                if let Some(ref kn) = self.k_norms {
                    let kn_shape = ffi::array_shape(kn);
                    self.k_norms = Some(ffi::slice(
                        kn,
                        &[0, 0, 0, 0],
                        &[kn_shape[0], kn_shape[1], self.offset, 1],
                    ));
                }
            }
        }
        n
    }

    /// Drop the oldest `n` entries from the live window of the cache.
    ///
    /// This is the dual of [`KVCache::trim`] (which removes the *newest* `n`
    /// entries for speculative-decode rewinds). `trim_front` is used by the
    /// batch scheduler's `--max-kv-size` bound to cap the
    /// memory footprint of a plain `KVCache` by evicting the oldest tokens
    /// once the live size exceeds the configured cap. Sliding-window models
    /// that already use [`RotatingKVCache`] manage their own circular
    /// buffer and never go through this path.
    ///
    /// # Position invariant (the load-bearing reason for the live_start split)
    ///
    /// Unlike the previous implementation, this method **does not decrement
    /// `self.offset`**. Decrementing the monotonic position would silently
    /// break RoPE: K vectors at buffer slot `i` were rotated at their
    /// original write-time monotonic position, and Q gets rotated at the
    /// current `self.offset` on the next forward pass. If `offset` were
    /// rolled back by `n`, the relative position `offset - i_rope` seen by
    /// attention would shift by `-n` and the model output collapses the
    /// moment the cap kicks in.
    ///
    /// Instead, this method:
    /// 1. Physically slices the oldest `n` slots off the on-device buffers
    ///    so memory shrinks (the actual point of `--max-kv-size`),
    /// 2. **Advances `self.live_start` by `n`** so subsequent updates write
    ///    at the right slot (`buffer_idx() = offset - live_start`) and
    ///    [`Self::update_and_fetch`] returns only the live window
    ///    `[live_start .. offset]`,
    /// 3. **Leaves `self.offset` unchanged** so RoPE for the next Q stays
    ///    rotated at the correct monotonic position.
    ///
    /// Upstream `RotatingKVCache` (https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py#L410-L510) uses
    /// the same `offset` monotonic / `_idx` rotating split for the same
    /// reason; the names differ but the invariant is identical.
    ///
    /// Returns the number of entries actually trimmed (clamped to
    /// `[0, live_len]`).
    ///
    /// # Supported modes
    ///
    /// Only `KVCacheMode::Fp16` and `KVCacheMode::Int8` are supported by
    /// this method. Calling `trim_front` on a `Turbo4*` / `Turbo3*` cache
    /// is a no-op that returns `0` — the Turbo modes maintain per-token
    /// rotation state in their sidecars (`turbo_params`, `v_packed`,
    /// `v_norms`, `cold_offset`, etc.) that is not safe to truncate from
    /// the head, and `--max-kv-size` is not supported in combination with
    /// Turbo KV quantization in v1. The scheduler is expected to log a
    /// warning when this combination is requested rather than silently
    /// producing incorrect output. The `live_start` field is guaranteed
    /// to stay at `0` for Turbo modes so the Turbo fetch paths that still
    /// slice `[0..self.offset]` continue to be correct.
    ///
    /// Used by: [`crate::cache::CachePool`] consumers that need to enforce
    /// a max KV size on otherwise-unbounded `KVCache` instances (server batch scheduler).
    pub fn trim_front(&mut self, n: i32) -> i32 {
        self.trim_front_keep_sink(n, 0)
    }

    /// Restore an FP16 cache from a materialized live window and its absolute
    /// end position.
    ///
    /// A front-trimmed cache cannot be reconstructed by assigning `keys`,
    /// `values`, and `offset` alone: the first physical slot represents
    /// `offset - live_len`, not absolute position zero. Model-owned snapshot
    /// users with true-distance sliding windows use this helper to restore that
    /// invariant without exposing `live_start` as mutable public state.
    pub fn restore_fp16_live_window(
        &mut self,
        keys: Option<UniquePtr<MlxArray>>,
        values: Option<UniquePtr<MlxArray>>,
        absolute_offset: i32,
    ) -> Result<(), String> {
        if self.mode != KVCacheMode::Fp16 {
            return Err(format!(
                "restore_fp16_live_window requires an FP16 cache, got {:?}",
                self.mode
            ));
        }
        if absolute_offset < 0 {
            return Err(format!(
                "restore_fp16_live_window requires a non-negative offset, got {absolute_offset}"
            ));
        }
        if keys.is_some() != values.is_some() {
            return Err("restore_fp16_live_window requires keys and values together".to_string());
        }
        let live_len = match keys.as_ref().and_then(|array| array.as_ref()) {
            Some(array) => {
                let shape = ffi::array_shape(array);
                if shape.len() != 4 {
                    return Err(format!(
                        "restore_fp16_live_window expected rank-4 keys, got shape {shape:?}"
                    ));
                }
                let values_shape = ffi::array_shape(
                    values
                        .as_ref()
                        .and_then(|array| array.as_ref())
                        .ok_or_else(|| {
                            "restore_fp16_live_window requires a value array".to_string()
                        })?,
                );
                if values_shape != shape {
                    return Err(format!(
                        "restore_fp16_live_window key/value shape mismatch: {shape:?} vs {values_shape:?}"
                    ));
                }
                shape[2]
            }
            None => 0,
        };
        if live_len > absolute_offset {
            return Err(format!(
                "restore_fp16_live_window live length {live_len} exceeds absolute offset {absolute_offset}"
            ));
        }

        self.keys = keys;
        self.values = values;
        self.offset = absolute_offset;
        self.live_start = absolute_offset - live_len;
        Ok(())
    }

    /// Front-trim that pins the first `keep` tokens as an attention sink.
    ///
    /// A plain front trim (`keep == 0`, what [`Self::trim_front`] forwards)
    /// drops the `n` oldest tokens outright — including the BOS / opening
    /// tokens that a transformer dumps its excess attention onto (the
    /// "attention sink" of StreamingLLM). Discarding those makes dense
    /// `--max-kv-size` decode collapse into degenerate repetition (issue
    /// #718). With `keep > 0` the physical buffer is rearranged into
    /// `[sink: first `keep` slots] ++ [most-recent window]` and the `n`
    /// tokens **after** the sink are dropped instead, mirroring upstream
    /// mlx-lm `RotatingKVCache(max_size, keep=...)`
    /// (https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py#L410-L510),
    /// which the scheduler's `--max-kv-size` path is documented to follow.
    ///
    /// The position bookkeeping is identical to a plain front trim: exactly
    /// `n` tokens are removed regardless of *which* `n` slots are dropped, so
    /// `live_start` still advances by `n` and `buffer_idx() = offset -
    /// live_start` still equals the post-trim physical length. RoPE stays
    /// correct because every retained K keeps its rotation baked in at its
    /// original write-time position and `self.offset` is never decremented;
    /// the sink slots simply no longer sit at buffer position `live_start`,
    /// which nothing depends on (Q is rotated at the monotonic `offset`, not
    /// at a slot-derived position).
    ///
    /// Returns the number of entries actually trimmed (clamped to
    /// `[0, live_len]`); the same no-op rules as [`Self::trim_front`] apply
    /// (pool-backed and Turbo/Turbo3 caches return `0`).
    ///
    /// Used by: the server batch scheduler's `enforce_max_kv_size_for`.
    pub fn trim_front_keep_sink(&mut self, n: i32, keep: i32) -> i32 {
        // Clamp against the live window length, not the monotonic offset:
        // the live window is what attention sees, and that is what we are
        // capping.
        let live_len = self.buffer_idx();
        let n = n.min(live_len).max(0);
        if n == 0 {
            return 0;
        }

        // Pool-backed caches (#121) hold no dense head buffer to slice from the
        // front, and advancing `live_start` here would desync the cache from the
        // pool's authoritative block table (which the gather reads via the
        // per-sequence state, not `live_start`). The `--max-kv-size` cap for
        // paged sequences is a pool-side concern; treat the dense-side front
        // trim as a no-op so it never silently diverges.
        if self.paged_backing.is_some() {
            return 0;
        }

        // Only Fp16 and Int8 are supported; Turbo modes carry rotation
        // state in their sidecars that is not safe to truncate from the
        // head. `live_start` must remain `0` for those modes so the Turbo
        // fetch paths that still slice `[0..self.offset]` continue to be
        // correct.
        if !matches!(
            self.mode,
            KVCacheMode::Fp16 | KVCacheMode::Int8 | KVCacheMode::Q4
        ) {
            return 0;
        }

        let new_live_len = live_len - n;

        if new_live_len == 0 {
            // Whole live window is being dropped — reset the buffers so
            // subsequent updates reallocate from scratch with the correct
            // `step` granularity. `self.offset` STAYS monotonic; only
            // `live_start` jumps forward so the next-write slot is `0`
            // (matching `offset - live_start == 0`).
            self.live_start = self.offset;
            self.keys = None;
            self.values = None;
            self.key_scales = None;
            self.val_scales = None;
            return n;
        }

        // Effective sink size: never large enough to eat into the `n` tokens
        // that must be dropped (`keep + n <= live_len`, equivalently
        // `keep <= new_live_len`). `keep == 0` reproduces the historical plain
        // front trim byte-for-byte.
        let keep = keep.clamp(0, new_live_len);

        if keep > 0 {
            // Sink-preserving trim: keep buffer slots `[0, keep)` and drop the
            // `n` slots immediately after the sink, i.e. new buffer =
            // `[0, keep) ++ [keep + n, live_len)`.
            self.keys = self
                .keys
                .as_ref()
                .map(|k| Self::slice_keep_sink(k, keep, n, live_len));
            self.values = self
                .values
                .as_ref()
                .map(|v| Self::slice_keep_sink(v, keep, n, live_len));
            if self.mode.uses_scale_sidecars() {
                self.key_scales = self
                    .key_scales
                    .as_ref()
                    .map(|ks| Self::slice_keep_sink(ks, keep, n, live_len));
                self.val_scales = self
                    .val_scales
                    .as_ref()
                    .map(|vs| Self::slice_keep_sink(vs, keep, n, live_len));
            }
        } else {
            // Plain front trim: drop buffer slots `[0, n)` (i.e. monotonic
            // positions `[live_start, live_start + n)`). The new buffer slot
            // `0` now corresponds to monotonic position `live_start + n`,
            // which is the new `live_start`.
            if let Some(ref k) = self.keys {
                let k_shape = ffi::array_shape(k);
                self.keys = Some(ffi::slice(
                    k,
                    &[0, 0, n, 0],
                    &[k_shape[0], k_shape[1], live_len, k_shape[3]],
                ));
            }
            if let Some(ref v) = self.values {
                let v_shape = ffi::array_shape(v);
                self.values = Some(ffi::slice(
                    v,
                    &[0, 0, n, 0],
                    &[v_shape[0], v_shape[1], live_len, v_shape[3]],
                ));
            }
            // Slice the scale sidecars in lockstep. Their last dim is read
            // from the array: 1 for per-head INT8, one entry per group for a
            // quantized MLA latent (`cache/latent_quant.rs`).
            if self.mode.uses_scale_sidecars() {
                if let Some(ref ks) = self.key_scales {
                    let ks_shape = ffi::array_shape(ks);
                    self.key_scales = Some(ffi::slice(
                        ks,
                        &[0, 0, n, 0],
                        &[ks_shape[0], ks_shape[1], live_len, ks_shape[3]],
                    ));
                }
                if let Some(ref vs) = self.val_scales {
                    let vs_shape = ffi::array_shape(vs);
                    self.val_scales = Some(ffi::slice(
                        vs,
                        &[0, 0, n, 0],
                        &[vs_shape[0], vs_shape[1], live_len, vs_shape[3]],
                    ));
                }
            }
        }

        // CRITICAL: do NOT modify `self.offset`. Advance `live_start` only.
        // See the top-level doc comment for the RoPE rationale.
        self.live_start += n;
        n
    }

    /// Slice `[0, keep) ++ [keep + n, live_len)` along the sequence axis
    /// (dim 2) and concatenate — keep the first `keep` sink tokens and drop the
    /// `n` tokens immediately after them. Works for both the K/V buffers and
    /// the INT8 scale sidecars (their last dim is `1`); the head/tail bounds
    /// read every non-sequence dim from the array's own shape. Mirrors mlx-lm
    /// `RotatingKVCache._trim`.
    /// Keep only the live-window slots named by `positions`, in that order,
    /// compacted to the front of the buffer.
    ///
    /// The generalization of [`Self::trim`] that tree drafting needs. A linear
    /// speculative accept set is a prefix, so rolling back is a tail trim; a
    /// draft tree's accepted path is scattered across the verified positions,
    /// so the surviving slots have to be selected and closed up (issue #1204).
    ///
    /// Supported for every dense mode, because every one of them stores its
    /// per-token state on the same sequence axis: `Fp16` and `Int8` in
    /// `keys` / `values` (plus Int8's scale sidecars), and the Turbo modes in
    /// `v_packed` / `v_norms` / `v_rescale`, with `k_packed` / `k_norms`
    /// alongside them in symmetric `Turbo4`. `trim` already slices all of
    /// those on axis 2, so selecting a subset of that axis is the same
    /// operation with an index list instead of a bound.
    ///
    /// Two cases refuse. `Turbo4Delegated` splits its V between packed cold
    /// storage and a hot ring at `cold_offset`, so a selection spanning the
    /// boundary has to rebuild it, which this does not attempt. Pool-backed
    /// caches hold no dense buffer at all. A caller that gets an error is
    /// expected to decline tree drafting rather than proceed.
    ///
    /// Note for anyone extending this: the `Fp16 | Int8` restriction on
    /// [`Self::trim_front_keep`] does **not** apply here, and inheriting it
    /// would be wrong. That one exists because a head trim advances
    /// `live_start` instead of moving data, and the Turbo fetch paths slice
    /// from `0`. This reindexes the buffers physically and leaves
    /// `live_start` at `0`, so the hazard is not present.
    ///
    /// `positions` must be strictly increasing and inside the live window. A
    /// tree path is increasing by construction (`parents[i] < i`), so a
    /// violation is a caller bug rather than a shape this should tolerate.
    pub fn gather_positions(&mut self, positions: &[i32]) -> Result<(), String> {
        if self.paged_backing.is_some() {
            return Err(
                "KVCache::gather_positions: pool-backed caches have no dense buffer to reindex"
                    .to_string(),
            );
        }
        if self.mode == KVCacheMode::Turbo4Delegated {
            return Err(
                "KVCache::gather_positions: Turbo4Delegated splits V across packed cold storage \
                 and a hot ring, and rebuilding cold_offset for a selection spanning both is not \
                 implemented"
                    .to_string(),
            );
        }
        if self.live_start != 0 {
            return Err(format!(
                "KVCache::gather_positions: requires an untrimmed head (live_start={})",
                self.live_start
            ));
        }
        let live_len = self.live_len();
        if positions.is_empty() {
            return Err("KVCache::gather_positions: positions must be non-empty".to_string());
        }
        for pair in positions.windows(2) {
            if pair[1] <= pair[0] {
                return Err(format!(
                    "KVCache::gather_positions: positions must be strictly increasing, got {pair:?}"
                ));
            }
        }
        if let Some(&last) = positions.last()
            && (positions[0] < 0 || last >= live_len)
        {
            return Err(format!(
                "KVCache::gather_positions: positions {:?} outside the live window [0, {live_len})",
                positions
            ));
        }
        if positions.len() as i32 == live_len
            && positions.iter().enumerate().all(|(i, &p)| p == i as i32)
        {
            // The identity selection. Skipping it keeps a full-accept round
            // free of a buffer rewrite, mirroring the `trim` fast path.
            return Ok(());
        }

        let index = ffi::from_slice_i32(positions, &[positions.len() as i32]);
        let pick = |arr: &UniquePtr<MlxArray>| -> UniquePtr<MlxArray> { ffi::take(arr, &index, 2) };
        // Every buffer that carries a sequence axis is reindexed, whether or
        // not the current mode populates it. Reindexing a subset would leave
        // the survivors decoded against another token's scale, norm or sign
        // vector, which is silent rather than loud.
        self.keys = self.keys.as_ref().map(&pick);
        self.values = self.values.as_ref().map(&pick);
        self.key_scales = self.key_scales.as_ref().map(&pick);
        self.val_scales = self.val_scales.as_ref().map(&pick);
        self.v_packed = self.v_packed.as_ref().map(&pick);
        self.v_norms = self.v_norms.as_ref().map(&pick);
        self.v_rescale = self.v_rescale.as_ref().map(&pick);
        self.k_packed = self.k_packed.as_ref().map(&pick);
        self.k_norms = self.k_norms.as_ref().map(&pick);
        self.offset = positions.len() as i32;
        Ok(())
    }

    /// Keep only the tail slots named by `kept`, compacting them to the front
    /// of the tail region and leaving everything before it alone.
    ///
    /// The scoped form of [`Self::gather_positions`], and the one a
    /// speculative rollback actually wants. `gather_positions` names the
    /// survivors of the whole live window, so a tree rollback has to re-list
    /// the entire history every round and pays a full buffer rewrite for a
    /// change confined to the last `tail_len` slots. This touches only that
    /// region, through the same `slice_update` the append path uses, so the
    /// cost scales with the verify block instead of with the context
    /// (issue #1209).
    ///
    /// It also keeps the allocated capacity. `gather_positions` replaces each
    /// buffer with a `take` result sized exactly to the survivors, so the next
    /// append has to grow it again; writing back in place does not.
    ///
    /// `kept` are offsets **within** the tail, so `0` is the first slot of the
    /// verified block and `tail_len - 1` the last. They must be strictly
    /// increasing and inside `[0, tail_len)`. A draft tree's accepted path is
    /// increasing by construction (`parents[i] < i`), so a violation is a
    /// caller bug rather than a shape to tolerate.
    ///
    /// Unlike [`Self::gather_positions`] this places no requirement on
    /// `live_start`: the tail is located in buffer coordinates through
    /// `buffer_idx()`, which already accounts for a trimmed head.
    ///
    /// Refuses the two shapes `gather_positions` refuses, for the same
    /// reasons: `Turbo4Delegated`, whose V is split between packed cold
    /// storage and a hot ring, and pool-backed caches, which hold no dense
    /// buffer.
    pub fn gather_within_tail(&mut self, tail_len: i32, kept: &[i32]) -> Result<(), String> {
        const WHO: &str = "KVCache::gather_within_tail";
        if self.paged_backing.is_some() {
            return Err(format!(
                "{WHO}: pool-backed caches have no dense buffer to reindex"
            ));
        }
        if self.mode == KVCacheMode::Turbo4Delegated {
            return Err(format!(
                "{WHO}: Turbo4Delegated splits V across packed cold storage and a hot ring, and \
                 rebuilding cold_offset for a selection spanning both is not implemented"
            ));
        }
        Self::validate_tail_selection(WHO, tail_len, kept, self.live_len())?;
        if Self::is_identity_selection(tail_len, kept) {
            // Full accept. Mirrors the `trim` and `gather_positions` fast
            // paths: no buffer touched and no offset moved.
            return Ok(());
        }

        let tail_end = self.buffer_idx();
        let tail_start = tail_end - tail_len;
        let kept_len = kept.len() as i32;
        let index = ffi::from_slice_i32(kept, &[kept_len]);
        let compact = |arr: &UniquePtr<MlxArray>| -> UniquePtr<MlxArray> {
            Self::compact_tail_in_place(arr, &index, tail_start, tail_end, kept_len)
        };
        // Every buffer carrying a sequence axis is rewritten, for the reason
        // `gather_positions` gives: a subset leaves survivors decoded against
        // another token's scale, norm or sign vector.
        self.keys = self.keys.as_ref().map(&compact);
        self.values = self.values.as_ref().map(&compact);
        self.key_scales = self.key_scales.as_ref().map(&compact);
        self.val_scales = self.val_scales.as_ref().map(&compact);
        self.v_packed = self.v_packed.as_ref().map(&compact);
        self.v_norms = self.v_norms.as_ref().map(&compact);
        self.v_rescale = self.v_rescale.as_ref().map(&compact);
        self.k_packed = self.k_packed.as_ref().map(&compact);
        self.k_norms = self.k_norms.as_ref().map(&compact);
        self.offset -= tail_len - kept_len;
        Ok(())
    }

    /// Whether [`Self::gather_within_tail`] can serve this cache as it stands.
    ///
    /// Static here, unlike the rotating counterpart, but exposed with the same
    /// name so a caller holding either kind asks one question. The point of
    /// asking at all is the rotating case, where the answer changes with the
    /// cache's state (issue #1204).
    pub fn can_gather_within_tail(&self) -> bool {
        self.paged_backing.is_none() && self.mode != KVCacheMode::Turbo4Delegated
    }

    /// Shared validation for the tail-scoped selection, used by both dense
    /// caches so the two cannot drift into disagreeing about what a legal
    /// selection is.
    fn validate_tail_selection(
        who: &str,
        tail_len: i32,
        kept: &[i32],
        live_len: i32,
    ) -> Result<(), String> {
        if tail_len <= 0 {
            return Err(format!("{who}: tail_len must be positive (got {tail_len})"));
        }
        if tail_len > live_len {
            return Err(format!(
                "{who}: tail_len {tail_len} exceeds the live window [0, {live_len})"
            ));
        }
        if kept.is_empty() {
            return Err(format!(
                "{who}: kept must be non-empty; a round that accepts nothing still keeps its root"
            ));
        }
        for pair in kept.windows(2) {
            if pair[1] <= pair[0] {
                return Err(format!(
                    "{who}: kept must be strictly increasing, got {pair:?}"
                ));
            }
        }
        if let Some(&last) = kept.last()
            && (kept[0] < 0 || last >= tail_len)
        {
            return Err(format!(
                "{who}: kept {kept:?} outside the tail [0, {tail_len})"
            ));
        }
        Ok(())
    }

    /// Whether the selection keeps the whole tail in order, i.e. the round was
    /// a full accept and there is nothing to compact.
    fn is_identity_selection(tail_len: i32, kept: &[i32]) -> bool {
        kept.len() as i32 == tail_len && kept.iter().enumerate().all(|(i, &p)| p == i as i32)
    }

    /// Rewrite `[tail_start, tail_start + kept_len)` with the selected slots of
    /// `[tail_start, tail_end)`, leaving the rest of the buffer as it is.
    ///
    /// The slots past the new end keep stale contents, exactly as they do
    /// after a `trim`: they are outside the live window and the next append
    /// overwrites them.
    fn compact_tail_in_place(
        arr: &UniquePtr<MlxArray>,
        index: &UniquePtr<MlxArray>,
        tail_start: i32,
        tail_end: i32,
        kept_len: i32,
    ) -> UniquePtr<MlxArray> {
        let s = ffi::array_shape(arr);
        let tail = ffi::slice(arr, &[0, 0, tail_start, 0], &[s[0], s[1], tail_end, s[3]]);
        let picked = ffi::take(&tail, index, 2);
        ffi::slice_update(
            arr,
            &picked,
            &[0, 0, tail_start, 0],
            &[s[0], s[1], tail_start + kept_len, s[3]],
        )
    }

    fn slice_keep_sink(arr: &MlxArray, keep: i32, n: i32, live_len: i32) -> UniquePtr<MlxArray> {
        let s = ffi::array_shape(arr);
        let head = ffi::slice(arr, &[0, 0, 0, 0], &[s[0], s[1], keep, s[3]]);
        let tail = ffi::slice(arr, &[0, 0, keep + n, 0], &[s[0], s[1], live_len, s[3]]);
        concatenate(&head, &tail, 2)
    }

    /// Update cache and return view of filled portion.
    ///
    /// In `KVCacheMode::Fp16` returns sliced FP16 keys/values directly.
    /// In `KVCacheMode::Int8` dequantizes the accumulated INT8 buffers back to
    /// FP16 before returning, so attention kernels always receive FP16 tensors.
    /// In `KVCacheMode::Turbo4Asym` returns FP16 keys (untouched) and a V tensor
    /// reconstructed from the packed 4-bit indices + per-token norms.
    /// In `KVCacheMode::Turbo4` (symmetric) **both** K and V are reconstructed
    /// from packed 4-bit indices using independent sign-vector pairs.
    /// In `KVCacheMode::Turbo4Delegated` (K unified) returns
    /// `slice(keys, 0, offset)` for K (no concat — same shape contract as
    /// `Fp16` mode) and
    /// `[dequant(v_packed[:cold_offset]); hot_values[:hot_offset]]` for V.
    /// SDPA always sees FP16; the packed cold V storage is internal. With
    /// `MLXCEL_TURBO4_DELEGATED_FP16_FAST_PATH=1`, V is already a unified FP16
    /// working set and this returns `slice(values, 0, offset)`.
    pub fn update_and_fetch(
        &mut self,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        // Transparent pool-backed path (`new_paged`). Writes the new K/V into
        // the shared `PagedBlockPool` and returns the gathered visible window,
        // so the model `forward` is unchanged. Returns early; the dense
        // `self.update(...)` below is intentionally skipped so we never
        // double-write or allocate dense buffers. See `new_paged`.
        if self.paged_backing.is_some() {
            return self.update_and_fetch_paged(&new_keys, &new_values);
        }

        // Cached flag first, so the default path pays nothing for the check.
        if diag_skip_decode_kv_write()
            && self.mode == KVCacheMode::Fp16
            && self.keys.is_some()
            && ffi::array_shape(&new_keys)[2] == 1
        {
            return self.live_window_without_write();
        }

        // A Q4 window dequantizes back to the dtype the rows arrived in.
        let incoming_dtype = ffi::array_dtype(&new_keys);
        self.update(new_keys, new_values);

        // After `update`, the live window length equals `buffer_idx()` —
        // i.e. `self.offset - self.live_start`. For all callers that never
        // trim (`live_start == 0`) this is bit-identical to the original
        // `self.offset`-based slicing.
        let live_len = self.buffer_idx();
        match self.mode {
            KVCacheMode::Q4 => self.q4_window(live_len, incoming_dtype),
            KVCacheMode::Int8 => {
                // Dequantize the filled portion of the INT8 buffers
                let k_int8 = self.keys.as_ref().unwrap();
                let v_int8 = self.values.as_ref().unwrap();
                let k_scales = self.key_scales.as_ref().unwrap();
                let v_scales = self.val_scales.as_ref().unwrap();

                let ks = ffi::array_shape(k_int8);
                let vs = ffi::array_shape(v_int8);
                let kss = ffi::array_shape(k_scales);
                let vss = ffi::array_shape(v_scales);

                let k_slice = ffi::slice(k_int8, &[0, 0, 0, 0], &[ks[0], ks[1], live_len, ks[3]]);
                let v_slice = ffi::slice(v_int8, &[0, 0, 0, 0], &[vs[0], vs[1], live_len, vs[3]]);
                let ks_slice = ffi::slice(k_scales, &[0, 0, 0, 0], &[kss[0], kss[1], live_len, 1]);
                let vs_slice = ffi::slice(v_scales, &[0, 0, 0, 0], &[vss[0], vss[1], live_len, 1]);

                (
                    dequantize(&k_slice, &ks_slice),
                    dequantize(&v_slice, &vs_slice),
                )
            }
            KVCacheMode::Turbo4Asym => {
                let k = self.keys.as_ref().unwrap();
                let vp = self.v_packed.as_ref().unwrap();
                let vn = self.v_norms.as_ref().unwrap();
                let params = self
                    .turbo_params
                    .as_ref()
                    .expect("turbo_params must be initialised after first update_turbo4_asym");

                let ks = ffi::array_shape(k);
                let vps = ffi::array_shape(vp);
                let vns = ffi::array_shape(vn);

                let k_slice = ffi::slice(k, &[0, 0, 0, 0], &[ks[0], ks[1], self.offset, ks[3]]);
                let vp_slice =
                    ffi::slice(vp, &[0, 0, 0, 0], &[vps[0], vps[1], self.offset, vps[3]]);
                let vn_slice = ffi::slice(vn, &[0, 0, 0, 0], &[vns[0], vns[1], self.offset, 1]);

                let v_dequantized = turbo::quant::dequantize_v_turbo4(&vp_slice, &vn_slice, params);
                (k_slice, v_dequantized)
            }
            KVCacheMode::Turbo4 => {
                let kp = self.k_packed.as_ref().unwrap();
                let kn = self.k_norms.as_ref().unwrap();
                let vp = self.v_packed.as_ref().unwrap();
                let vn = self.v_norms.as_ref().unwrap();
                let params = self
                    .turbo_params
                    .as_ref()
                    .expect("turbo_params must be initialised after first update_turbo4_sym");

                let kps = ffi::array_shape(kp);
                let kns = ffi::array_shape(kn);
                let vps = ffi::array_shape(vp);
                let vns = ffi::array_shape(vn);

                let kp_slice =
                    ffi::slice(kp, &[0, 0, 0, 0], &[kps[0], kps[1], self.offset, kps[3]]);
                let kn_slice = ffi::slice(kn, &[0, 0, 0, 0], &[kns[0], kns[1], self.offset, 1]);
                let vp_slice =
                    ffi::slice(vp, &[0, 0, 0, 0], &[vps[0], vps[1], self.offset, vps[3]]);
                let vn_slice = ffi::slice(vn, &[0, 0, 0, 0], &[vns[0], vns[1], self.offset, 1]);

                let k_dequantized = turbo::quant::dequantize_k_turbo4(&kp_slice, &kn_slice, params);
                let v_dequantized = turbo::quant::dequantize_v_turbo4(&vp_slice, &vn_slice, params);
                (k_dequantized, v_dequantized)
            }
            KVCacheMode::Turbo4Delegated => self.fetch_turbo4_delegated(),
            KVCacheMode::Turbo3Asym => {
                let k = self.keys.as_ref().unwrap();
                let vp = self.v_packed.as_ref().unwrap();
                let vn = self.v_norms.as_ref().unwrap();
                let params = self
                    .turbo3_params
                    .as_ref()
                    .expect("turbo3_params must be initialised after first update_turbo3_asym");

                let ks = ffi::array_shape(k);
                let vps = ffi::array_shape(vp);
                let vns = ffi::array_shape(vn);

                let k_slice = ffi::slice(k, &[0, 0, 0, 0], &[ks[0], ks[1], self.offset, ks[3]]);
                let vp_slice =
                    ffi::slice(vp, &[0, 0, 0, 0], &[vps[0], vps[1], self.offset, vps[3]]);
                let vn_slice = ffi::slice(vn, &[0, 0, 0, 0], &[vns[0], vns[1], self.offset, 1]);

                let v_dequantized =
                    turbo::quant3::dequantize_v_turbo3(&vp_slice, &vn_slice, params);
                (k_slice, v_dequantized)
            }
            KVCacheMode::Fp16 | KVCacheMode::Fp8E4m3 => {
                let k = self.keys.as_ref().unwrap();
                let v = self.values.as_ref().unwrap();
                let ks = ffi::array_shape(k);
                let vs = ffi::array_shape(v);
                (
                    ffi::slice(k, &[0, 0, 0, 0], &[ks[0], ks[1], live_len, ks[3]]),
                    ffi::slice(v, &[0, 0, 0, 0], &[vs[0], vs[1], live_len, vs[3]]),
                )
            }
        }
    }

    /// Transparent pool-backed `update_and_fetch` for single-stream
    /// (`B == 1`) sequences created with [`Self::new_paged`].
    ///
    /// Appends the new K/V tokens to this layer's tail inside the shared
    /// [`PagedBlockPool`] (`write_prefill` handles both bulk prefill and a
    /// single decode token), advances the monotonic `offset`, and returns the
    /// gathered visible window in the SDPA-ready shape
    /// `[1, n_kv_heads, visible_len, head_dim]` — byte-identical to what the
    /// dense Fp16 path would have returned. The dense `keys`/`values` buffers
    /// stay `None`.
    ///
    /// `offset` is advanced by `n_new` here for the same reason
    /// [`Self::update_fp16`] advances it: RoPE reads `cache.offset` *before*
    /// the next step's `update_and_fetch`, so it must reflect the
    /// pre-call position during RoPE and the post-call position afterward. The
    /// paged `state.layers[layer_idx].len` is bumped in lockstep by
    /// `write_prefill`, so with `live_start == 0` (no head-trim on this path)
    /// `buffer_idx() == offset == state len`.
    ///
    /// # Panics
    ///
    /// Panics (with a descriptive message) if the backing is missing, the K/V
    /// batch dim is not `1`, the pool `write_prefill`/`gather_visible` calls
    /// fail (see [`Self::write_paged`]), or the gather is unexpectedly empty after
    /// a non-empty write. The model `forward` signature returns a plain tuple,
    /// so there is no `Result` to thread these through; a misuse is a hard bug,
    /// not a recoverable condition.
    fn update_and_fetch_paged(
        &mut self,
        new_keys: &MlxArray,
        new_values: &MlxArray,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        // Append the new tokens (no-op for a zero-token call), then gather the
        // full visible window. Splitting the write into `write_paged` lets the
        // no-fetch `update` path reuse the exact same pool-append logic.
        self.write_paged(new_keys, new_values);

        let backing = self
            .paged_backing
            .clone()
            .expect("update_and_fetch_paged called without paged backing");
        let state = backing.state.borrow();
        let pool = backing.pool.borrow();
        let gathered = pool
            .gather_visible(&state, backing.layer_idx)
            .expect("PagedBlockPool::gather_visible failed for pool-backed cache")
            .expect("gather_visible returned None for a pool-backed cache");
        if pool.is_fp8() {
            // The tokens this call wrote are the tail of the visible window;
            // attend them at their computed precision and only the history
            // through the E4M3 round trip, as vLLM's prefill does (#3666).
            return paged_fp8_fresh_tail(gathered, new_keys, new_values);
        }
        gathered
    }

    /// [`Self::update_and_fetch`] for a cold cohort of pool-backed caches:
    /// row `b` of `keys` / `values` (`[B, Hkv, L, D]`) goes to `caches[b]`
    /// in one batched pool write per side and slab
    /// ([`PagedBlockPool::write_prefill_rows`]), and the windows the rows
    /// would fetch come back stacked. `None`, having changed nothing, unless
    /// every cache is pool-backed on one pool and layer with its own sequence
    /// state and no tokens yet, and the pool takes the batched write; the
    /// caller then writes row by row.
    ///
    /// A cold row's window is its own fresh tokens: the last
    /// `min(visible_len, L)` of them, at their computed precision on an FP8
    /// pool ([`paged_fp8_fresh_tail`]) and bit-identical to the stored rows on
    /// a float pool, so the window is a slice of `keys` and needs no gather.
    ///
    /// # Panics
    ///
    /// Panics if the pool write fails or the rows keep windows of different
    /// lengths. The write fails on an exhausted block budget. Mismatched
    /// geometry returns `None` instead, and the row-by-row write then panics
    /// (see [`Self::write_paged`]). Under a budget the caller must therefore reserve the
    /// blocks before the forward, as for [`Self::write_paged`]. The server
    /// scheduler does so in `run_padded_batched_prefill`, through
    /// `reclaim_idle_blocks` in `src/server/batch/scheduler/block_reclaim.rs`,
    /// with every row charged at the padded length. A caller that can handle a
    /// failure writes row by row with [`Self::try_append_paged`].
    ///
    /// Used by: `LayerState::update_and_fetch_rows` (Gemma 4 cohort prefill).
    pub(crate) fn update_and_fetch_paged_rows(
        caches: &mut [&mut KVCache],
        keys: &MlxArray,
        values: &MlxArray,
    ) -> Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)> {
        let first = caches.first()?.paged_backing.as_ref()?;
        let (pool_rc, layer_idx) = (first.pool.clone(), first.layer_idx);
        let mut states: Vec<Rc<RefCell<PagedSequenceState>>> = Vec::with_capacity(caches.len());
        for cache in caches.iter() {
            let backing = cache.paged_backing.as_ref()?;
            if cache.offset != 0
                || backing.layer_idx != layer_idx
                || !Rc::ptr_eq(&backing.pool, &pool_rc)
                || states.iter().any(|s| Rc::ptr_eq(s, &backing.state))
            {
                return None;
            }
            states.push(backing.state.clone());
        }
        let shape = ffi::array_shape(keys);
        let n_new = *shape.get(2)?;
        let mut guards: Vec<std::cell::RefMut<'_, PagedSequenceState>> =
            states.iter().map(|s| s.borrow_mut()).collect();
        let visible = {
            let mut refs: Vec<&mut PagedSequenceState> =
                guards.iter_mut().map(|g| &mut **g).collect();
            let wrote = pool_rc
                .borrow_mut()
                .write_prefill_rows(&mut refs, layer_idx, keys, values)
                .expect("PagedBlockPool::write_prefill_rows failed");
            if !wrote {
                return None;
            }
            let lens: Vec<i32> = refs
                .iter()
                .map(|s| s.layer(layer_idx).map_or(0, |l| l.visible_len() as i32))
                .collect();
            lens
        };
        drop(guards);
        for cache in caches.iter_mut() {
            cache.offset += n_new;
        }
        let keep = visible[0].min(n_new);
        assert!(
            keep > 0 && visible.iter().all(|&v| v.min(n_new) == keep),
            "cohort prefill: rows kept windows of different lengths ({visible:?})"
        );
        let tail = |a: &MlxArray| {
            ffi::slice(
                a,
                &[0, 0, n_new - keep, 0],
                &[shape[0], shape[1], n_new, shape[3]],
            )
        };
        Some((tail(keys), tail(values)))
    }

    /// Pool-write half of the pool-backed cache path: append the new K/V
    /// tokens to this layer's tail inside the shared [`PagedBlockPool`]
    /// (`write_prefill` handles both bulk prefill and a single decode token)
    /// and advance the monotonic `offset`.
    ///
    /// Shared by [`Self::update`] (no fetch) and
    /// [`Self::update_and_fetch_paged`] (which gathers the visible window
    /// afterward). A zero-token call is a no-op so callers can pass an empty
    /// update without special-casing. The pool/state borrows are scoped tightly
    /// to this method so they never nest with the gather in
    /// `update_and_fetch_paged` or any scheduler-side borrow.
    ///
    /// `offset` is advanced by `n_new` for the same reason
    /// [`Self::update_fp16`] advances it: RoPE reads `cache.offset` *before*
    /// the next step's update, so it must reflect the pre-call position during
    /// RoPE and the post-call position afterward. The paged
    /// `state.layers[layer_idx].len` is bumped in lockstep by `write_prefill`.
    ///
    /// # Panics
    ///
    /// Panics if the backing is missing, the K/V batch dim is not `1`, or the
    /// pool `write_prefill` fails. That write fails on mismatched geometry and
    /// on an exhausted block budget (no free block, or on planned slabs no room
    /// for another slab). The model `forward` returns plain values, so
    /// neither can be reported from here.
    ///
    /// Under a budget the caller must therefore reserve the blocks before the
    /// forward. The server scheduler does so in
    /// `src/server/batch/scheduler/block_reclaim.rs` before every prefill
    /// piece, decode step and speculative round. A caller that can handle a
    /// failure uses [`Self::try_append_paged`], which returns the error.
    fn write_paged(&mut self, new_keys: &MlxArray, new_values: &MlxArray) {
        let backing = self
            .paged_backing
            .clone()
            .expect("write_paged called without paged backing");
        let layer_idx = backing.layer_idx;

        let k_shape = ffi::array_shape(new_keys);
        assert_eq!(
            k_shape.len(),
            4,
            "write_paged: K must be [1, n_kv_heads, n_new, head_dim], got shape {k_shape:?}"
        );
        assert_eq!(
            k_shape[0], 1,
            "write_paged: only single-stream (B == 1) is supported, got batch {} (shape {k_shape:?})",
            k_shape[0]
        );
        let n_new = k_shape[2];
        if n_new <= 0 {
            // Nothing to append; leave the offset and pool untouched.
            return;
        }

        {
            let mut pool = backing.pool.borrow_mut();
            let mut state = backing.state.borrow_mut();
            pool.write_prefill(&mut state, layer_idx, new_keys, new_values)
                .expect("PagedBlockPool::write_prefill failed");
        }

        // Advance the monotonic write position. RoPE for the *next* step reads
        // `cache.offset` before calling back into the cache, so this mirrors
        // the dense `update_fp16` bump exactly.
        self.offset += n_new;
    }

    /// Append already-computed K/V for `n_new` positions to this pool-backed
    /// layer and advance `offset`, returning an error instead of panicking.
    ///
    /// Same pool write as [`Self::update`] on a [`Self::new_paged`] cache
    /// (`[1, n_kv_heads, n_new, head_dim]` inputs, appended at the layer's
    /// tail), for a caller that installs K/V it did not just compute and must
    /// be able to unwind: restoring a verified external prefix (issue #3699).
    /// On `Err` this layer is unchanged except for blocks a partially applied
    /// append already acquired; the caller releases the whole sequence.
    ///
    /// Used by: `server::batch::scheduler::external_prefix` (restore attach).
    pub fn try_append_paged(
        &mut self,
        new_keys: &MlxArray,
        new_values: &MlxArray,
    ) -> Result<(), String> {
        let backing = self
            .paged_backing
            .clone()
            .ok_or_else(|| "try_append_paged: cache has no paged backing".to_string())?;
        let k_shape = ffi::array_shape(new_keys);
        let &[1, _, n_new, _] = k_shape.as_slice() else {
            return Err(format!(
                "try_append_paged: K must be [1, n_kv_heads, n_new, head_dim], got {k_shape:?}"
            ));
        };
        if n_new <= 0 {
            return Ok(());
        }
        {
            let mut pool = backing.pool.borrow_mut();
            let mut state = backing.state.borrow_mut();
            pool.write_prefill(&mut state, backing.layer_idx, new_keys, new_values)?;
        }
        self.offset += n_new;
        Ok(())
    }

    /// Read path for `KVCacheMode::Turbo4Delegated` (K unified; cold-V dequant memo retired).
    ///
    /// K is a single unified FP16 buffer — returns
    /// `slice(keys, 0, offset)`, identical to `KVCacheMode::Fp16`. No
    /// per-step concat on the K side; that was the dominant residual cost
    /// vs FP16 mode (~7 ms/step at 4 K context).
    ///
    /// V still uses a packed cold body + FP16 hot ring: returns
    /// `concat(dequant(v_packed[:cold_offset]), hot_V)`. When
    /// `cold_offset == 0` (still in prefill or at the boundary before any
    /// fold has happened) this degrades to a plain hot V slice; when
    /// `hot_offset() == 0` (just after a full fold with no decode token yet)
    /// this returns just the dequantized cold V body.
    ///
    /// **Per-step cost.** This fallback rebuilds the full
    /// `dequantize_v_turbo4(v_packed[:cold_offset], v_norms[:cold_offset])`
    /// graph on every call — the earlier `cold_v_dequant_cache` memo was
    /// retired because the fused kernel path
    /// ([`Self::update_and_turbo4_delegated_attention`]) reads packed cold V
    /// directly without ever materialising the FP16 cold V tensor. This
    /// fallback is now only reached on the prefill-shaped path (multi-token
    /// `update_and_fetch`) or when callers have not been ported to the
    /// fused-attention API; on the decode hot path the fused kernel is the
    /// only consumer.
    ///
    /// With `delegated_fp16_fast_path`, `values` is a unified FP16 V buffer.
    /// In that mode this read path returns `slice(values, 0, offset)` and never
    /// materializes cold V from packed sidecars.
    fn fetch_turbo4_delegated(&mut self) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        // K side: unified buffer — same path as FP16 mode.
        let k = self.keys.as_ref().expect("unified keys must exist");
        let ks = ffi::array_shape(k);
        let k_slice = ffi::slice(k, &[0, 0, 0, 0], &[ks[0], ks[1], self.offset, ks[3]]);

        if self.delegated_fp16_fast_path {
            let v = self
                .values
                .as_ref()
                .expect("unified values must exist in Turbo4Delegated FP16 fast path");
            let vs = ffi::array_shape(v);
            let v_slice = ffi::slice(v, &[0, 0, 0, 0], &[vs[0], vs[1], self.offset, vs[3]]);
            return (k_slice, v_slice);
        }

        // V side: packed cold body + FP16 hot ring. Hot slice takes `hot_len`
        // tokens from the front of the hot ring.
        let hot_len = self.offset - self.cold_offset;
        let hot_v_slice = if hot_len > 0 {
            let v = self.values.as_ref().expect("hot values must exist");
            let vs = ffi::array_shape(v);
            Some(ffi::slice(
                v,
                &[0, 0, 0, 0],
                &[vs[0], vs[1], hot_len, vs[3]],
            ))
        } else {
            None
        };

        // No cold V body yet — just return the hot V slice (paired with the
        // unified K slice).
        if self.cold_offset == 0 {
            return (
                k_slice,
                hot_v_slice.expect("hot V must exist when cold_offset == 0 and offset > 0"),
            );
        }

        // Cold V dequant: rebuild from packed every call (retired the memo). On the fused-attention decode path the kernel reads
        // `v_packed` directly — this fallback only runs for prefill-shaped
        // calls and unported call sites.
        let vp = self.v_packed.as_ref().expect("v_packed must exist");
        let vn = self.v_norms.as_ref().expect("v_norms must exist");
        let params = self
            .turbo_params
            .as_ref()
            .expect("turbo_params must be set after first fold");
        let vp_shape = ffi::array_shape(vp);
        let vn_shape = ffi::array_shape(vn);
        let vp_slice = ffi::slice(
            vp,
            &[0, 0, 0, 0],
            &[vp_shape[0], vp_shape[1], self.cold_offset, vp_shape[3]],
        );
        let vn_slice = ffi::slice(
            vn,
            &[0, 0, 0, 0],
            &[vn_shape[0], vn_shape[1], self.cold_offset, 1],
        );
        let cold_v_dequant = turbo::quant::dequantize_v_turbo4(&vp_slice, &vn_slice, params);

        // V side: concatenate cold + hot. K is already a unified slice.
        let full_v = match hot_v_slice {
            Some(hot_v) => concatenate(&cold_v_dequant, &hot_v, 2),
            None => cold_v_dequant,
        };
        (k_slice, full_v)
    }

    /// Get the total memory size of the cached keys and values in bytes.
    ///
    /// In INT8 mode this includes both the INT8 buffers and the scale tensors.
    /// In Turbo4Asym mode this counts the FP16 keys plus the packed-V and
    /// V-norm sidecars; the original FP16 values tensor is not stored.
    /// In Turbo4 (symmetric) mode this counts only the K- and V-side packed
    /// sidecars; both the FP16 keys and FP16 values tensors are absent.
    /// In Turbo4Delegated mode (K unified; cold-V dequant memo retired) this counts the unified FP16 K buffer (under
    /// `keys`, identical footprint to `Fp16` mode), the FP16 V hot ring
    /// (under `values`), and the packed cold V sidecars
    /// (`v_packed`/`v_norms`/`v_rescale`). There is no separate cold-K
    /// buffer (removed it) and no FP16 cold-V working set (replaced the earlier memo with a fused kernel that reads packed cold V directly). When `MLXCEL_TURBO4_DELEGATED_FP16_FAST_PATH=1`,
    /// `values` is instead a unified FP16 V working set and `nbytes()` counts
    /// both that buffer and the packed sidecars by design.
    /// In Turbo3Asym mode this counts the FP16 keys plus the 3-bit packed-V
    /// and V-norm sidecars; the underlying `array_nbytes` already accounts
    /// for the smaller per-token byte count (`head_dim * 3 / 8` u8 vs the
    /// 4-bit path's `head_dim / 2`), so the headline number reflects the
    /// ~5.1× total compression vs FP16.
    pub fn nbytes(&self) -> usize {
        let k_bytes = self.keys.as_ref().map_or(0, |k| ffi::array_nbytes(k));
        let v_bytes = self.values.as_ref().map_or(0, |v| ffi::array_nbytes(v));
        let ks_bytes = self.key_scales.as_ref().map_or(0, |k| ffi::array_nbytes(k));
        let vs_bytes = self.val_scales.as_ref().map_or(0, |v| ffi::array_nbytes(v));
        let vp_bytes = self.v_packed.as_ref().map_or(0, |v| ffi::array_nbytes(v));
        let vn_bytes = self.v_norms.as_ref().map_or(0, |v| ffi::array_nbytes(v));
        let vr_bytes = self.v_rescale.as_ref().map_or(0, |v| ffi::array_nbytes(v));
        let kp_bytes = self.k_packed.as_ref().map_or(0, |v| ffi::array_nbytes(v));
        let kn_bytes = self.k_norms.as_ref().map_or(0, |v| ffi::array_nbytes(v));
        // retired the earlier `cold_v_dequant_cache` memo: the
        // fused kernel reads packed cold V directly so there is no longer a
        // FP16 cold-V working set to count here.
        k_bytes
            + v_bytes
            + ks_bytes
            + vs_bytes
            + vp_bytes
            + vn_bytes
            + vr_bytes
            + kp_bytes
            + kn_bytes
    }

    /// Force MLX to materialise the KV cache state without touching the logit
    /// tensors returned by the model's `forward` pass.
    ///
    /// Upstream mlx-lm evaluates `[c.state for c in cache]` after each
    /// chunked-prefill step (see https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py ~line 583). This method
    /// mirrors that pattern: it calls `ffi::eval` on every non-`None` tensor
    /// field that contributes to the cache state (`keys`, `values`,
    /// `key_scales`, `val_scales`, `v_packed`, `v_norms`, `v_rescale`,
    /// `k_packed`, `k_norms`), then returns. Evaluating only the cache state
    /// avoids forcing the LM-head matmul (and the resulting peak allocation)
    /// that would follow from evaluating the full `[1, step, vocab_size]`
    /// logits tensor.
    ///
    /// Used by: Diffusion Gemma prefill (`src/models/diffusion_gemma/generate.rs`), LLaDA2 MoE
    /// block decode (`src/models/llada2_moe/generate.rs`), Nemotron-Labs-Diffusion prefill and
    /// block commit (`src/models/nemotron_labs_diffusion/generate.rs`), and the LFM2 attention
    /// layers of the LFM2 media prefix (`src/models/lfm2_media_prefix.rs`) and the D1 decision
    /// model (`src/decision/d1.rs`). DeepSeek V4's `eval_state` calls
    /// (`src/models/deepseek_v4.rs`) act on `V4LayerCache` and `PoolingCache`, not `KVCache`.
    pub fn eval_state(&self) {
        for array in self.state_arrays() {
            ffi::eval(array);
        }
    }

    /// [`Self::eval_state`] through the fallible boundary: an MLX throw (an
    /// allocation failure on a long prompt, say) comes back as an `Err` and
    /// the evaluation stops at that array. Code on the server's scheduler
    /// thread must use this form, where `ffi::eval`'s throw would abort the
    /// process (#822).
    ///
    /// Used by: `speculative::full_model_drafter::FullModelDrafter`
    /// (catch-up chunks).
    pub fn try_eval_state(&self) -> Result<(), String> {
        for array in self.state_arrays() {
            crate::try_eval(array).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// The tensor fields that make up the cache state, present ones only, in
    /// a fixed order.
    ///
    /// Used by: [`Self::eval_state`], [`Self::try_eval_state`].
    fn state_arrays(&self) -> impl Iterator<Item = &MlxArray> {
        [
            self.keys.as_deref(),
            self.values.as_deref(),
            self.key_scales.as_deref(),
            self.val_scales.as_deref(),
            self.v_packed.as_deref(),
            self.v_norms.as_deref(),
            self.v_rescale.as_deref(),
            self.k_packed.as_deref(),
            self.k_norms.as_deref(),
        ]
        .into_iter()
        .flatten()
    }

    /// Returns `true` iff this cache holds a packed V (the Turbo4 family)
    /// and the sparse-V threshold is enabled (see
    /// [`turbo::sparse_v::is_enabled`]).
    ///
    /// Sparse-V is currently supported only for `KVCacheMode::Turbo4Asym`.
    /// `Turbo4Delegated` is *not* yet wired through `sparse_v_attention`
    /// because that mode splits the visible token range across cold packed
    /// V (`v_packed[0..cold_offset]`) and hot FP16 V (`hot_values[..]`),
    /// while the current dispatcher in [`Self::sparse_v_attention`] slices a
    /// single contiguous `0..self.offset` range. Wiring delegated mode
    /// through sparse-V requires a hot+cold composition pass and is
    /// deferred to a follow-up issue. Symmetric `Turbo4` (K also packed) is
    /// also not yet wired through the split-SDPA path. Callers that want to
    /// opt into the attention-gated dequant path should check this accessor
    /// and, if true, use [`Self::sparse_v_attention`] instead of the
    /// standard [`Self::update_and_fetch`] + `attention()` pair.
    ///
    /// Used by: future model attention call sites (integration deferred —
    /// see `cache/turbo/sparse_v.rs` module docs).
    pub fn sparse_v_available(&self) -> bool {
        if !turbo::sparse_v::is_enabled() {
            return false;
        }
        matches!(self.mode, KVCacheMode::Turbo4Asym)
    }

    /// Borrow the packed V indices for sparse-V attention.
    ///
    /// Returns `None` when sparse-V is not active (see
    /// [`Self::sparse_v_available`]) or before the first
    /// `update_and_fetch` call has populated the V sidecars.
    ///
    /// Used by: [`Self::sparse_v_attention`].
    pub fn v_packed(&self) -> Option<&MlxArray> {
        self.v_packed.as_deref()
    }

    /// Borrow the per-token V norms paired with [`Self::v_packed`].
    pub fn v_norms(&self) -> Option<&MlxArray> {
        self.v_norms.as_deref()
    }

    /// Borrow the per-token V Sparse-V kernel rescale paired with
    /// [`Self::v_packed`].
    ///
    /// Stores `norm[t] / max(|y_hat[t]|, 1e-10)` in fp16 — the exact value the
    /// fused kernel previously derived per-token via a threadgroup tree
    /// reduction. Populated by Turbo4Asym / Turbo4 / Turbo4Delegated update
    /// paths; `None` for non-Turbo4 modes.
    pub fn v_rescale(&self) -> Option<&MlxArray> {
        self.v_rescale.as_deref()
    }

    /// Borrow the cached `TurboQuantParams` (sign vectors + codebook).
    ///
    /// Returns `None` until the first Turbo4 update has lazy-initialised
    /// the params (head_dim is known only at that point).
    pub fn turbo_params(&self) -> Option<&turbo::TurboQuantParams> {
        self.turbo_params.as_ref()
    }

    /// Attention-gated SDPA dispatch: routes to the fused Sparse-V Metal
    /// kernel when available, otherwise falls back to the graph reference
    /// [`turbo::sparse_v::attention_sparse_v_turbo4`] path. Returns `None`
    /// when sparse-V is inactive so the caller can use the standard
    /// `attention()` path.
    ///
    /// **Contract.** This preserves the full-dequant attention result within
    /// FP16 round-off at `threshold=0`. At positive thresholds, positions with
    /// attention weight below the configured cutoff are skipped. On macOS with
    /// a supported power-of-two head dimension the skip happens inside the
    /// fused Metal kernel; elsewhere the graph fallback remains a correctness
    /// reference and still pays full V dequant cost.
    ///
    /// # Inputs
    ///
    /// - `q`: `[B, Hq, Tq, D]` query tensor
    /// - `k`: `[B, Hkv, Tk, D]` key tensor (already FP16 — Turbo4Asym
    ///   keeps K in FP16, Turbo4Delegated returns FP16 from the read path)
    /// - `scale`: attention scale factor (typically `1 / sqrt(d)`)
    /// - `mask`: optional additive mask
    ///
    /// # Output
    ///
    /// `Some([B, Hq, Tq, D])` FP16 attention output when sparse-V was
    /// applied, `None` otherwise (caller falls back to standard SDPA).
    ///
    /// Used by: future model attention call sites that have been ported
    /// to the split-SDPA path. Standard call sites continue to use
    /// `cache.update_and_fetch(...)` followed by `attention(...)`.
    /// Combined update + sparse-V attention dispatch.
    ///
    /// The standard `update_and_fetch + attention()` pair pays the full V
    /// dequant cost inside `update_and_fetch` even when sparse-V is enabled.
    /// This method side-steps that by:
    ///
    /// 1. Calling [`Self::update`] to fill the packed buffers (no V dequant).
    /// 2. Reading the K side (FP16 for `Turbo4Asym`).
    /// 3. Dispatching [`Self::sparse_v_attention`] directly with the packed
    ///    V buffers — the fused Metal kernel does the per-thread dequant +
    ///    skip in one pass.
    ///
    /// Returns:
    /// - `Some(attn_out)` when sparse-V is active and the kernel/graph path
    ///   handled the dispatch. The caller uses this output and skips the
    ///   standard `attention()` call.
    /// - `None` when sparse-V is *not* active. The caller falls back to
    ///   `update_and_fetch + attention()`.
    ///
    /// The Q tensor must already have RoPE / Q-norm applied; the caller is
    /// responsible for that, just as with the standard path.
    ///
    /// Used by: per-model attention call sites (Llama 3, Qwen 3, etc.)
    /// when the cache is in `Turbo4Asym` mode and
    /// `MLXCEL_SPARSE_V_THRESHOLD > 0`. `Turbo4Delegated` integration is
    /// deferred — see [`Self::sparse_v_available`].
    pub fn update_and_sparse_v_attention(
        &mut self,
        q: &MlxArray,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
        scale: f32,
        mask: Option<&MlxArray>,
    ) -> Option<UniquePtr<MlxArray>> {
        if !self.sparse_v_available() {
            return None;
        }
        // Fill the packed buffers; this also advances `self.offset`.
        self.update(new_keys, new_values);

        // For Turbo4Asym K stays FP16 in `self.keys` and the visible token
        // range is contiguous (`0..self.offset`). Slice it directly.
        // (`Turbo4` symmetric mode would need a packed K dequant here, and
        // `Turbo4Delegated` would need a hot+cold composition; both are
        // excluded from `sparse_v_available()`.)
        let k_buf = self.keys.as_ref()?;
        let ks = ffi::array_shape(k_buf);
        let k_slice = ffi::slice(k_buf, &[0, 0, 0, 0], &[ks[0], ks[1], self.offset, ks[3]]);

        self.sparse_v_attention(q, &k_slice, scale, mask)
    }

    pub fn sparse_v_attention(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        scale: f32,
        mask: Option<&MlxArray>,
    ) -> Option<UniquePtr<MlxArray>> {
        if !self.sparse_v_available() {
            return None;
        }
        let v_packed_buf = self.v_packed()?;
        let v_norms_buf = self.v_norms()?;
        let v_rescale_buf = self.v_rescale()?;
        let params = self.turbo_params()?;
        let threshold = turbo::sparse_v::threshold();

        // Slice the packed V buffers down to the visible token range. The
        // raw `v_packed`/`v_norms`/`v_rescale` accessors return the full
        // buffer, which includes pre-allocated capacity beyond `self.offset`.
        // Without the slice the kernel would sweep `Tk = buffer_seq_len`,
        // paying for dead capacity slots and producing wrong contributions.
        //
        // For Turbo4Asym the packed shapes are:
        //   v_packed:  [B, H, capacity, D/2] u8
        //   v_norms:   [B, H, capacity, 1]   f16
        //   v_rescale: [B, H, capacity, 1]   f16
        // We slice axis 2 (the token axis) to [0, self.offset).
        let vp_shape = ffi::array_shape(v_packed_buf);
        let vn_shape = ffi::array_shape(v_norms_buf);
        let vr_shape = ffi::array_shape(v_rescale_buf);
        let v_packed_owned = ffi::slice(
            v_packed_buf,
            &[0, 0, 0, 0],
            &[vp_shape[0], vp_shape[1], self.offset, vp_shape[3]],
        );
        let v_norms_owned = ffi::slice(
            v_norms_buf,
            &[0, 0, 0, 0],
            &[vn_shape[0], vn_shape[1], self.offset, 1],
        );
        let v_rescale_owned = ffi::slice(
            v_rescale_buf,
            &[0, 0, 0, 0],
            &[vr_shape[0], vr_shape[1], self.offset, 1],
        );

        // Prefer the fused Metal kernel path (+) when
        // available. Falls through to the graph-level reference path on
        // non-macOS, when the kernel is disabled via
        // `MLXCEL_SPARSE_V_KERNEL=0`, or when the model uses a non-power-of-2
        // head_dim (Gemma 4 192-dim heads).
        //
        // The fused kernel reads the precomputed `v_rescale` (norm/|y_hat|)
        // directly, eliminating the per-token threadgroup tree reduction
        // that previously dominated decode latency on M5 Max at 4 K context
        // The graph fallback continues to use `v_norms` only.
        if let Some(out) = turbo::sparse_v::attention_sparse_v_turbo4_fused(
            q,
            k,
            &v_packed_owned,
            &v_rescale_owned,
            params,
            scale,
            mask,
            threshold,
        ) {
            return Some(out);
        }
        Some(turbo::sparse_v::attention_sparse_v_turbo4(
            q,
            k,
            &v_packed_owned,
            &v_norms_owned,
            params,
            scale,
            mask,
            threshold,
        ))
    }

    /// Returns `true` iff this cache can route `Turbo4Asym` decode through the
    /// dequant-first native SDPA path.
    ///
    /// `Turbo4Asym` keeps K in FP16 and packs V into 4-bit PolarQuant indices.
    /// Unlike the sparse-V weighted-sum path
    /// ([`Self::update_and_sparse_v_attention`]), this route dequantizes V into
    /// its rotated codec basis and runs native MLX SDPA against the FP16 K, exact
    /// (no per-token attention-weight skipping) and far faster, mirroring how
    /// `int8` and symmetric `Turbo4` decode.
    ///
    /// Used by: per-model attention call sites (Llama 3 / Qwen 2 / Qwen 3
    /// family) when `mode == KVCacheMode::Turbo4Asym` and
    /// [`turbo::sparse_v::turbo4_asym_dequant_sdpa_enabled`] is true.
    pub fn turbo4_asym_dequant_sdpa_available(&self) -> bool {
        self.mode == KVCacheMode::Turbo4Asym
    }

    /// Combined update + `Turbo4Asym` dequant-first native SDPA dispatch.
    ///
    /// This is the asymmetric analogue of
    /// [`Self::update_and_turbo4_dequant_sdpa_attention`]: only the V side is
    /// packed, so K is sliced from the FP16 `keys` buffer as-is and only V is
    /// transiently dequantized into its rotated codec basis. Native SDPA runs
    /// against the FP16 K and the small output is inverse-rotated through the V
    /// basis (`rotate(SDPA(q,k,v)) == SDPA(q,k,rotate(v))`), skipping the
    /// per-token inverse WHT a full dequant pays. The persistent cache state
    /// stays packed; the rotated FP16 V is a transient SDPA workspace.
    ///
    /// The cache-state mutation is identical to the sparse-V path (both call
    /// [`Self::update`] and nothing else writes state), so swapping between the
    /// two routes is purely an attention-compute choice and leaves the packed V
    /// buffers and `offset` unchanged. The output differs from sparse-V because
    /// sparse-V is a lossy approximation (it skips low-attention V positions)
    /// whereas this path is the exact full-dequant attention.
    ///
    /// Native MLX SDPA handles the grouped-query (GQA) head broadcast and the
    /// optional additive mask internally, so the FP16 K/V are passed with their
    /// stored `n_kv_heads` and the standard causal/window mask the caller
    /// supplies.
    ///
    /// Used by: model attention call sites when `mode == KVCacheMode::Turbo4Asym`
    /// and [`turbo::sparse_v::turbo4_asym_dequant_sdpa_enabled`] is true.
    pub fn update_and_turbo4_asym_dequant_sdpa_attention(
        &mut self,
        q: &MlxArray,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
        scale: f32,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        assert!(
            self.turbo4_asym_dequant_sdpa_available(),
            "update_and_turbo4_asym_dequant_sdpa_attention called on a cache that is not in \
             Turbo4Asym mode (mode={:?})",
            self.mode
        );
        // Fill the packed buffers; this also advances `self.offset`. Identical
        // to the sparse-V path's state mutation.
        self.update(new_keys, new_values);

        // K stays FP16 in `self.keys` and the visible token range is contiguous
        // (`0..self.offset`); slice it directly. V is reconstructed from the
        // packed 4-bit indices + per-token norms via the exact dequant the
        // `update_and_fetch` Turbo4Asym arm uses.
        let k = self.keys.as_ref().expect("keys must exist for Turbo4Asym");
        let vp = self
            .v_packed
            .as_ref()
            .expect("v_packed must exist for Turbo4Asym");
        let vr = self
            .v_rescale
            .as_ref()
            .expect("v_rescale must exist for Turbo4Asym");
        let params = self
            .turbo_params
            .as_ref()
            .expect("turbo_params must be initialised after first update_turbo4_asym");

        let ks = ffi::array_shape(k);
        let vps = ffi::array_shape(vp);
        let vrs = ffi::array_shape(vr);

        let k_slice = ffi::slice(k, &[0, 0, 0, 0], &[ks[0], ks[1], self.offset, ks[3]]);
        let vp_slice = ffi::slice(vp, &[0, 0, 0, 0], &[vps[0], vps[1], self.offset, vps[3]]);
        let vr_slice = ffi::slice(vr, &[0, 0, 0, 0], &[vrs[0], vrs[1], self.offset, 1]);

        // #377 sparse-V skip-rate measurement: when MLXCEL_SPARSE_V_COUNT names
        // an output file, tally the post-softmax skip rate for this decode step
        // (single-token only). Off by default; a pure side computation that does
        // not affect the returned attention output.
        if turbo::sparse_v::sparse_v_count_enabled() {
            let q_shape = ffi::array_shape(q);
            if q_shape.len() == 4 && q_shape[2] == 1 {
                turbo::sparse_v::record_skip_rate(
                    q,
                    &k_slice,
                    scale,
                    mask,
                    turbo::sparse_v::threshold(),
                );
            }
        }

        // Rotated-codec-basis SDPA: dequantize V into its WHT-rotated basis (no
        // per-token inverse WHT), run native SDPA against the FP16 K, and
        // inverse-rotate only the small output. Exact (`rotate(SDPA(q,k,v)) ==
        // SDPA(q,k,rotate(v))`) and far faster than a full V dequant.
        if let Some(out) = turbo::sparse_v::packed_decode(
            self.mode,
            q,
            &k_slice,
            None,
            Some(&vp_slice),
            Some(&vr_slice),
            None,
            params,
            scale,
            mask,
        ) {
            return out;
        }
        turbo::sparse_v::attention_turbo4_asym_dequant_sdpa(
            q, &k_slice, &vp_slice, &vr_slice, params, scale, mask,
        )
    }

    /// Returns `true` iff this cache can route symmetric `Turbo4` through the
    /// Swift-LM-style dequant-first SDPA path.
    pub fn turbo4_dequant_sdpa_available(&self) -> bool {
        self.mode == KVCacheMode::Turbo4
    }

    /// Combined update + symmetric Turbo4 dequant-first SDPA dispatch.
    ///
    /// This mirrors `references/mlx-swift-lm`'s default compressed K/V route
    /// for the Rust symmetric `Turbo4` mode: cache state stays packed, K/V are
    /// transiently dequantized in their rotated codec bases for the current
    /// attention call, Q is forward-rotated into the K basis, and only the
    /// small output tensor is inverse-rotated through the V basis.
    ///
    /// Used by: model attention call sites when `mode == KVCacheMode::Turbo4`
    /// and [`turbo::sparse_v::turbo4_dequant_sdpa_enabled`] is true.
    pub fn update_and_turbo4_dequant_sdpa_attention(
        &mut self,
        q: &MlxArray,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
        scale: f32,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        assert!(
            self.turbo4_dequant_sdpa_available(),
            "update_and_turbo4_dequant_sdpa_attention called on a cache that is not in \
             Turbo4 mode (mode={:?})",
            self.mode
        );
        self.update(new_keys, new_values);

        let kp = self.k_packed.as_ref().expect("k_packed must exist");
        let kn = self.k_norms.as_ref().expect("k_norms must exist");
        let vp = self.v_packed.as_ref().expect("v_packed must exist");
        let vr = self.v_rescale.as_ref().expect("v_rescale must exist");
        let params = self
            .turbo_params
            .as_ref()
            .expect("turbo_params must be initialised after first update_turbo4_sym");

        let kp_shape = ffi::array_shape(kp);
        let kn_shape = ffi::array_shape(kn);
        let vp_shape = ffi::array_shape(vp);
        let vr_shape = ffi::array_shape(vr);
        let kp_slice = ffi::slice(
            kp,
            &[0, 0, 0, 0],
            &[kp_shape[0], kp_shape[1], self.offset, kp_shape[3]],
        );
        let kn_slice = ffi::slice(
            kn,
            &[0, 0, 0, 0],
            &[kn_shape[0], kn_shape[1], self.offset, 1],
        );
        let vp_slice = ffi::slice(
            vp,
            &[0, 0, 0, 0],
            &[vp_shape[0], vp_shape[1], self.offset, vp_shape[3]],
        );
        let vr_slice = ffi::slice(
            vr,
            &[0, 0, 0, 0],
            &[vr_shape[0], vr_shape[1], self.offset, 1],
        );

        if let Some(out) = turbo::sparse_v::packed_decode(
            self.mode,
            q,
            &kp_slice,
            Some(&kn_slice),
            Some(&vp_slice),
            Some(&vr_slice),
            None,
            params,
            scale,
            mask,
        ) {
            return out;
        }
        turbo::sparse_v::attention_turbo4_dequant_sdpa(
            q, &kp_slice, &kn_slice, &vp_slice, &vr_slice, params, scale, mask,
        )
    }

    /// Returns `true` iff this cache is in `KVCacheMode::Turbo4Delegated` mode
    /// and the fused dequant + SDPA decode path is reachable.
    ///
    /// The fused kernel is Apple-Silicon-only (the runtime JIT requires Metal)
    /// and supports the Turbo4Delegated mode regardless of whether
    /// `MLXCEL_SPARSE_V_THRESHOLD` is set — the threshold is an additional
    /// per-token skip optimisation, not a gate. Callers that want the kernel
    /// path should check this accessor and, if true, use
    /// [`Self::update_and_turbo4_delegated_attention`] in place of the
    /// standard [`Self::update_and_fetch`] + `attention()` pair.
    ///
    /// Used by: per-model attention call sites that have been ported to the
    /// fused-kernel path. Standard call sites continue to use
    /// `cache.update_and_fetch(...)` followed by `attention(...)`.
    pub fn turbo4_delegated_available(&self) -> bool {
        self.mode == KVCacheMode::Turbo4Delegated
    }

    /// Combined update + Turbo4Delegated attention dispatch.
    ///
    /// The standard `update_and_fetch + attention()` pair pays the full
    /// `dequantize_v_turbo4(v_packed[:cold_offset])` graph cost on every
    /// decode step, plus a `concat(cold_v_dequant, hot_v, axis=2)` that
    /// scales with `cold_offset`. The default compressed path now mirrors
    /// `references/mlx-swift-lm`: it dequantizes cold V only into the rotated
    /// codec basis, runs native SDPA, and inverse-rotates the small output.
    /// If `MLXCEL_TURBO4_DELEGATED_DEQUANT_SDPA=0`, the function falls back
    /// to the custom packed-V Metal kernels:
    ///
    /// 1. [`Self::update`] fills the unified K buffer, the V hot ring, and
    ///    (when `hot_offset > hot_threshold`) the packed cold V sidecars.
    /// 2. [`turbo::sparse_v::attention_turbo4_delegated_steel`] or
    ///    [`turbo::sparse_v::attention_turbo4_delegated_fused`] runs Q·K
    ///    against the unified K, softmax, the packed cold-V contribution, a
    ///    small hot-V contribution, and sums the two.
    ///
    /// When the fused kernel is gated off (non-macOS, non-power-of-2 head
    /// dim, or `MLXCEL_SPARSE_V_KERNEL=0`) this function falls through to a
    /// graph-only reference path inside the same call: it dequantises the
    /// cold V tokens transiently (no memo retention — the V-budget guard in
    /// [`crate::cache::turbo_tests::delegated_per_token_v_budget_after_issue_528`]
    /// continues to pass) and runs standard SDPA on the resulting FP16
    /// `[B, Hkv, T_total, D]` V tensor. Either way the cache state after the
    /// call is identical to the kernel-path state.
    ///
    /// **Panics.** This function is intended for callers that have already
    /// verified [`Self::turbo4_delegated_available`] returns `true`. It panics
    /// otherwise — that is a programming error.
    ///
    /// The Q tensor must already have RoPE / Q-norm applied; the caller is
    /// responsible for that, just as with the standard path.
    ///
    /// Used by: per-model attention call sites (Llama 3, Qwen 3, etc.) when
    /// the cache is in `Turbo4Delegated` mode and
    /// [`turbo::sparse_v::turbo4_delegated_compressed_attention_enabled`]
    /// returns `true`.
    pub fn update_and_turbo4_delegated_attention(
        &mut self,
        q: &MlxArray,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
        scale: f32,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        assert!(
            self.turbo4_delegated_available(),
            "update_and_turbo4_delegated_attention called on a cache that is not in \
             Turbo4Delegated mode (mode={:?})",
            self.mode
        );
        // Fill the unified K buffer + V hot ring (and possibly fold hot V
        // into cold packed storage). After this call `self.offset` and
        // `self.cold_offset` are up to date.
        self.update(new_keys, new_values);

        if self.delegated_fp16_fast_path {
            return self.delegated_graph_attention(q, scale, mask);
        }

        let cold_offset = self.cold_offset;
        let hot_offset = self.offset - cold_offset;
        debug_assert!(
            hot_offset >= 0,
            "hot_offset must be non-negative (offset={}, cold_offset={cold_offset})",
            self.offset
        );

        // turbo_params is initialised lazily on the first fold (inside
        // `update_turbo4_delegated`). Before the first fold (cold_offset == 0)
        // the kernel is not dispatched on the cold side but the rotation /
        // codebook references are still part of the call signature. Eagerly
        // initialise params here so we can pass them down without juggling
        // mutable borrows below; subsequent folds will reuse this instance.
        if self.turbo_params.is_none() {
            // Use the new_values head_dim we just stored. After `update` the
            // unified K head_dim equals the V head_dim only on Turbo4
            // (symmetric); for delegated the K and V head_dims may differ in
            // principle, so probe V from the hot ring or packed sidecars.
            let head_dim_u32 = self
                .values
                .as_ref()
                .map(|v| ffi::array_shape(v)[3] as u32)
                .or_else(|| {
                    self.v_packed
                        .as_ref()
                        .map(|vp| (ffi::array_shape(vp)[3] as u32) * 2)
                })
                .expect("either hot V ring or v_packed must exist after first update");
            self.turbo_params = Some(turbo::TurboQuantParams::new(head_dim_u32, self.turbo_seed));
        }

        // Slice the unified K buffer down to the visible token range
        // [0, offset). Same shape contract as `KVCacheMode::Fp16`.
        let k_buf = self
            .keys
            .as_ref()
            .expect("unified keys must exist after update on Turbo4Delegated");
        let ks = ffi::array_shape(k_buf);
        let k_slice = ffi::slice(k_buf, &[0, 0, 0, 0], &[ks[0], ks[1], self.offset, ks[3]]);

        // Slice the cold V packed sidecars down to [0, cold_offset). When
        // `cold_offset == 0` we skip these — the fused kernel only sweeps
        // the cold range, so empty cold means the kernel call is skipped on
        // the host side.
        let v_packed_owned = if cold_offset > 0 {
            let vp = self
                .v_packed
                .as_ref()
                .expect("v_packed must exist when cold_offset > 0");
            let vp_shape = ffi::array_shape(vp);
            Some(ffi::slice(
                vp,
                &[0, 0, 0, 0],
                &[vp_shape[0], vp_shape[1], cold_offset, vp_shape[3]],
            ))
        } else {
            None
        };
        let v_rescale_owned = if cold_offset > 0 {
            let vr = self
                .v_rescale
                .as_ref()
                .expect("v_rescale must exist when cold_offset > 0");
            let vr_shape = ffi::array_shape(vr);
            Some(ffi::slice(
                vr,
                &[0, 0, 0, 0],
                &[vr_shape[0], vr_shape[1], cold_offset, 1],
            ))
        } else {
            None
        };

        // Slice the V hot ring down to [0, hot_offset).
        let hot_v_owned = if hot_offset > 0 {
            let hv = self
                .values
                .as_ref()
                .expect("hot values must exist when hot_offset > 0");
            let hv_shape = ffi::array_shape(hv);
            Some(ffi::slice(
                hv,
                &[0, 0, 0, 0],
                &[hv_shape[0], hv_shape[1], hot_offset, hv_shape[3]],
            ))
        } else {
            None
        };

        let params = self
            .turbo_params
            .as_ref()
            .expect("turbo_params eagerly initialised above");

        let threshold = turbo::sparse_v::threshold();
        let v_packed_ref = v_packed_owned.as_deref();
        let v_rescale_ref = v_rescale_owned.as_deref();
        let hot_v_ref = hot_v_owned.as_deref();

        // Swift-LM reference path — dequant cold packed V in rotated value
        // basis, run native SDPA, then inverse-rotate only the small output.
        // This keeps persistent cold V compressed while avoiding an inverse
        // WHT over every cold token on each graph fallback. It is the default
        // compressed path; set `MLXCEL_TURBO4_DELEGATED_DEQUANT_SDPA=0` to
        // compare against the custom steel/cold-only order below.
        if turbo::sparse_v::turbo4_delegated_dequant_sdpa_enabled()
            && let Some(out) = turbo::sparse_v::packed_decode(
                self.mode,
                q,
                &k_slice,
                None,
                v_packed_ref,
                v_rescale_ref,
                hot_v_ref,
                params,
                scale,
                mask,
            )
        {
            return out;
        }
        if turbo::sparse_v::turbo4_delegated_dequant_sdpa_enabled()
            && let Some(out) = turbo::sparse_v::attention_turbo4_delegated_dequant_sdpa(
                q,
                &k_slice,
                v_packed_ref,
                v_rescale_ref,
                hot_v_ref,
                params,
                cold_offset,
                hot_offset,
                scale,
                mask,
            )
        {
            return out;
        }

        // Prefer the steel-attention-envelope kernel when
        // available. It collapses softmax + cold-V dequant + hot-V accum into
        // a single Metal dispatch, eliminating the per-step FFI / dispatch
        // overhead of the host composition path. The cold-only kernel from
        // remains as a fallback for the same correctness contract.
        if let Some(out) = turbo::sparse_v::attention_turbo4_delegated_steel(
            q,
            &k_slice,
            v_packed_ref,
            v_rescale_ref,
            hot_v_ref,
            params,
            cold_offset,
            hot_offset,
            scale,
            mask,
            threshold,
        ) {
            return out;
        }

        // Steel envelope unavailable (non-macOS, non-power-of-2 head_dim, or
        // `MLXCEL_SPARSE_V_KERNEL=0`). Try the cold-only fused composition
        // before falling all the way back to the graph SDPA.
        // The cold-only path keeps the V-budget guarantee and is still
        // measurably faster than the full graph fallback for some
        // configurations.
        if let Some(out) = turbo::sparse_v::attention_turbo4_delegated_fused(
            q,
            &k_slice,
            v_packed_ref,
            v_rescale_ref,
            hot_v_ref,
            params,
            cold_offset,
            hot_offset,
            scale,
            mask,
            threshold,
        ) {
            return out;
        }

        // All fused kernel paths rejected the dispatch. Cache state is
        // already up to date from the `self.update(...)` above, so we run the
        // same graph SDPA reference path the legacy `update_and_fetch +
        // attention()` pair would produce. The transient FP16 cold V dequant
        // materialised here is thrown away as soon as the SDPA call finishes
        // — no memo is retained.
        self.delegated_graph_attention(q, scale, mask)
    }

    /// Graph-only Turbo4Delegated attention reference (fallback).
    ///
    /// Computes attention against the **already-updated** Turbo4Delegated cache
    /// using the legacy compositional path:
    ///
    /// 1. [`Self::fetch_turbo4_delegated`] returns the unified K slice and a
    ///    fresh `concat(cold_v_dequant, hot_v, axis=2)` FP16 V tensor. The
    ///    cold dequant is materialised transiently for this call and not
    ///    retained anywhere on `self` — the V-budget guard
    ///    (`delegated_per_token_v_budget_after_issue_528`) continues to pass.
    /// 2. [`crate::layers::attention`] runs SDPA against that K/V pair with
    ///    the supplied scale and optional additive mask.
    ///
    /// Bit-equivalent (within FP16 round-off) to running
    /// `let (k, v) = cache.update_and_fetch(...); attention(&q, &k, &v, ...)`
    /// after a `cache.update(...)` has already been applied.
    ///
    /// Used by: [`Self::update_and_turbo4_delegated_attention`] when the
    /// fused Metal kernel is gated off, and by tests that need to verify the
    /// graph-fallback path without manipulating
    /// `MLXCEL_SPARSE_V_KERNEL` (which is cached in a `OnceLock` and cannot
    /// be flipped between cargo-test cases reliably).
    pub fn delegated_graph_attention(
        &mut self,
        q: &MlxArray,
        scale: f32,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        assert!(
            self.turbo4_delegated_available(),
            "delegated_graph_attention called on a cache that is not in \
             Turbo4Delegated mode (mode={:?})",
            self.mode
        );
        let (k_full, v_full) = self.fetch_turbo4_delegated();
        crate::layers::attention(q, &k_full, &v_full, scale, mask, 0.0, 0)
    }

    /// Estimated storage bytes per reserved token slot in the backing buffer.
    ///
    /// This uses the allocated buffer capacity rather than the visible offset
    /// so callers can mirror dense-cache physical storage into paged block
    /// accounting even when the buffer is step-allocated.
    pub fn bytes_per_reserved_token(&self) -> usize {
        let capacity = self.buffer_seq_len();
        if capacity <= 0 {
            return 0;
        }
        self.nbytes() / capacity as usize
    }
}

impl Default for KVCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Validate a config's sliding window for a family that builds
/// [`RotatingKVCache`]s from it (issue #2790): `0` would build a cache whose
/// ring arithmetic divides by zero, and a value above `i32::MAX` does not
/// fit the cache's `i32` size. Call it at load, before any cache is built,
/// and only when the config has a sliding layer.
///
/// Lives beside [`RotatingKVCache`] rather than in the model layer (issue
/// #2798) so the drafters and `mlxcel-xla` can share the same check.
pub fn validate_sliding_window(family: &str, window: usize) -> Result<i32, String> {
    i32::try_from(window)
        .ok()
        .filter(|window| *window > 0)
        .ok_or_else(|| {
            format!(
                "{family}: sliding_window must be between 1 and {}, got {window}",
                i32::MAX
            )
        })
}

/// The [`RotatingKVCache`] window of a family's sliding layers: validated
/// with [`validate_sliding_window`] when the model has a sliding layer, and
/// otherwise kept (unused, saturated to `i32`) so a config whose layers are
/// all full attention still loads.
pub fn cache_window(family: &str, window: usize, has_sliding_layer: bool) -> Result<i32, String> {
    if has_sliding_layer {
        validate_sliding_window(family, window)
    } else {
        Ok(i32::try_from(window).unwrap_or(i32::MAX))
    }
}

/// Rotating KV Cache for sliding window attention (e.g. Gemma 3, Ministral 3).
///
/// Maintains a fixed-size circular buffer for keys/values. Oversized prefill
/// is linearized before single-token decode so wraparound stays well-defined.
///
/// # KV Cache Quantization
///
/// `RotatingKVCache` supports the same `KVCacheMode` set as `KVCache`:
/// `Fp16` (default), `Int8`, and `Turbo4Asym`. The mode is selected at
/// construction time via [`RotatingKVCache::new_with_mode`].
///
/// In `KVCacheMode::Turbo4Asym` the V buffer is replaced by `v_packed`
/// (`[B, H, max_size, head_dim/2]` UINT8) plus `v_norms`
/// (`[B, H, max_size, 1]` FP16); the `values` field stays `None`. K stays
/// FP16 in the regular `keys` buffer.
///
/// ## Block alignment invariant (B9)
///
/// TurboQuant V quantization is **per-token**: each token's `head_dim` vector
/// is rotated and quantized independently along the last axis. There is no
/// cross-token shared state in the rotation pipeline (the `BLOCK_SIZE` = 32
/// constant only governs buffer growth granularity for the dense `KVCache`).
///
/// As a result, the ring-buffer wraparound at position `idx` is correct
/// **for any** `max_size` — single-token writes simply overwrite the packed
/// bytes and the per-token norm at `idx`, regardless of where `idx` falls.
///
/// However, we still require `max_size` to be a multiple of
/// [`turbo::BLOCK_SIZE`] (32) when `mode == Turbo4Asym` for two reasons:
///
/// 1. **Future-proofing**: B5 (3-bit packing) introduces 24-bit
///    groups that span byte boundaries. A non-32-aligned ring would force
///    partial-block re-quantization on every wraparound. Locking the
///    invariant here means B5 only has to revisit pack/unpack, not the cache.
/// 2. **Trim path simplicity**: the dense `KVCache::trim` path already
///    exploits 32-alignment to avoid mid-block re-quantize work. Holding the
///    same invariant in `RotatingKVCache` keeps speculative-decode rewinds
///    bit-identical between dense and rotating caches.
///
/// All sliding-window models we ship today (Gemma 3 4 K, Gemma 4 8 K,
/// Ministral 3 8 K, GPT-OSS 4 K / 16 K, RecurrentGemma 2 K, Exaone 4 K)
/// already use 32-divisible window sizes, so this constraint is non-binding
/// in practice. The constructor enforces it with a clear error message
/// rather than silently accepting an invalid configuration.
///
/// Used by: AFMoE, DeepSeek V4, Exaone4, Exaone MoE, Gemma3 (and its backbone
/// and embedding variants), Gemma4 (MTP target and verify rows included),
/// GPT-OSS, IQuestLoopCoder, Kolibri-1, Laguna, Llama4, Mellum, Ministral3, MiMo V2
/// Flash, Muse Glimmer, OpenAI privacy filter, RecurrentGemma, Ricursive, Step3.5
pub struct RotatingKVCache {
    pub keys: Option<UniquePtr<MlxArray>>,
    pub values: Option<UniquePtr<MlxArray>>,
    /// Logical sliding-window length used by attention.
    pub max_size: i32,
    /// Extra speculative rollback slack. When non-zero, the cache keeps a
    /// temporal prefix of up to `max_size + buffer_size` tokens and compacts
    /// from the front instead of destructively wrapping as soon as the logical
    /// sliding window is full.
    pub buffer_size: i32,
    pub offset: i32,
    /// Original (logical offset, next ring write slot) before buffering.
    /// Used by: Gemma 4 31B verify to preserve classic attention reduction order.
    speculative_ring_origin: Option<(i32, i32)>,
    /// Absolute logical position of `keys[..., 0, :]` when `buffer_size > 0`.
    start_position: i32,
    /// Current write position in the buffer (separate from offset to handle trim correctly)
    idx: i32,
    step: i32,
    /// Quantization mode for stored keys/values.
    pub mode: KVCacheMode,
    /// INT8-mode per-token K scale buffer: `[B, H, max_size, 1]` FP16.
    pub(crate) key_scales: Option<UniquePtr<MlxArray>>,
    /// INT8-mode per-token V scale buffer: `[B, H, max_size, 1]` FP16.
    pub(crate) val_scales: Option<UniquePtr<MlxArray>>,
    /// Turbo4Asym-mode V-side packed indices: `[B, H, max_size, head_dim/2]` u8.
    pub(crate) v_packed: Option<UniquePtr<MlxArray>>,
    /// Turbo4Asym-mode V-side per-token norms: `[B, H, max_size, 1]` fp16.
    pub(crate) v_norms: Option<UniquePtr<MlxArray>>,
    /// Turbo4-V precomputed Sparse-V kernel rescale `norm[t] / |y_hat[t]|`
    /// Same shape and lockstep lifecycle as `v_norms`. See the
    /// dense `KVCache::v_rescale` docs for the rationale.
    pub(crate) v_rescale: Option<UniquePtr<MlxArray>>,
    /// Cached PolarQuant params (sign vectors + codebook) for Turbo4Asym.
    /// Lazily initialised on the first Turbo4 update once V `head_dim` is
    /// known; deterministic given `turbo_seed` so detach/adopt round-trips
    /// without recomputing rotations.
    pub(crate) turbo_params: Option<turbo::TurboQuantParams>,
    /// Deterministic seed for the Turbo4 sign vectors. Set at construction
    /// time so detach/adopt round-trip without recomputing rotations.
    pub(crate) turbo_seed: u32,
    /// Same proof as [`KVCache::inplace_marker`], for the warmup phase
    /// (#1959 follow-up): while `offset < max_size` each decode token lands on
    /// a slot that was never valid, so it may be written in place when this
    /// cache's own last write produced the current buffers. Steady-state
    /// overwrites replace a slot that was valid a step ago and a snapshot may
    /// still hold it, so they keep the copying `slice_update`.
    inplace_marker: Option<InplaceWriteMarker>,
    /// Rows and cursors of the newest single-token writes, for an exact
    /// rewind after the ring wraps (issue #2159). `None` unless a caller
    /// opted in through [`Self::set_decode_undo_depth`].
    decode_undo: Option<decode_undo::DecodeUndoLog>,
}

/// Scalar state required to restore a [`RotatingKVCache`] snapshot.
///
/// The K/V tensors themselves travel separately through model-specific
/// snapshot containers; this metadata preserves the rotating write position
/// and buffered speculative-cache state so the next decode step writes to the
/// same physical slot as the source cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RotatingKVCacheSnapshotState {
    pub max_size: i32,
    pub buffer_size: i32,
    pub offset: i32,
    pub speculative_ring_origin: Option<(i32, i32)>,
    pub start_position: i32,
    pub idx: i32,
    pub step: i32,
    pub mode: KVCacheMode,
    pub turbo_seed: u32,
}

impl RotatingKVCacheSnapshotState {
    /// Whether the ring is still linear: every logical token `t` sits at
    /// physical slot `t`, and nothing has been overwritten or dropped.
    ///
    /// Two independent things can break linearity, and both must be excluded:
    ///
    /// * **Wrap.** Once `idx` has rolled over (`update_in_place` resets it to
    ///   `0` at `idx >= max_size`), the oldest live token no longer sits at
    ///   slot 0 and `idx` stops tracking `offset`. `idx == offset` is exactly
    ///   the not-yet-wrapped condition, and it stays true at the boundary
    ///   `offset == max_size`, where the buffer is full but the rollover has
    ///   not happened yet.
    /// * **Over-window prefill.** `update_concat` deliberately stores more
    ///   than `max_size` entries for one step after a prefill longer than the
    ///   window (on a first fill past the rewind slack, the newest `max_size +
    ///   FIRST_FILL_REWIND_SLACK` with `idx` at that length, #3062). That
    ///   buffer is temporary: the next single-token update re-slices it from
    ///   the back and pins `idx` to `max_size`. Trimming into that state would
    ///   desynchronize `idx` from the physical layout, so `offset <= max_size`
    ///   is required as well.
    ///
    /// Buffered speculative mode (`buffer_size > 0`) keeps its own compaction
    /// invariants and is excluded outright. Exact snapshots may retain that
    /// state, but partial restore cannot treat its chronological buffer as an
    /// unwrapped physical ring.
    pub fn is_unwrapped(&self) -> bool {
        self.buffer_size == 0 && self.idx == self.offset && self.offset <= self.max_size
    }

    /// Whether this rotating state can be restored covering only its first
    /// `target_len` tokens (issue #1145).
    ///
    /// Follows the upstream mlx-lm `can_trim_prompt_cache` precedent
    /// (https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py),
    /// which allows a rotating trim only while the cache is unwrapped.
    ///
    /// The mode that decides is the one the ring stores
    /// ([`RotatingKVCache::stored_mode`]), not its label: a ring labelled
    /// `Int8`, `Turbo4`, `Turbo4Delegated` or `Turbo3Asym` holds plain rows and
    /// truncates like an FP16 one (issue #3250). A storage mode a snapshot
    /// cannot carry declines.
    pub fn can_truncate_to(&self, target_len: i32) -> bool {
        self.stores_snapshotable_rows()
            && target_len >= 0
            && target_len <= self.offset
            && self.is_unwrapped()
    }

    /// Whether the ring this state describes stores rows a model-state
    /// snapshot carries: plain rows, or the `Turbo4Asym` packed-V layout.
    ///
    /// [`RotatingKVCache::stored_mode`] returns only those two today, so this
    /// holds for every ring that can be built. It is spelled out so that a
    /// storage mode added to the ring later declines until its snapshot
    /// exists.
    pub fn stores_snapshotable_rows(&self) -> bool {
        matches!(
            RotatingKVCache::stored_mode(self.max_size, self.mode),
            KVCacheMode::Fp16 | KVCacheMode::Turbo4Asym
        )
    }
}

impl RotatingKVCache {
    /// Create a new rotating KV cache with specified maximum size (FP16 mode).
    pub fn new(max_size: i32) -> Self {
        Self::new_with_mode_and_seed(max_size, KVCacheMode::Fp16, TURBO_DEFAULT_SEED)
    }

    /// Create a new rotating KV cache with the specified maximum size and
    /// quantization mode.
    ///
    /// `Turbo4Asym` requires `max_size` to be a positive multiple of
    /// [`turbo::BLOCK_SIZE`] — see the type-level docs for rationale.
    ///
    /// # Panics
    ///
    /// Panics if `mode == Turbo4Asym` and `max_size` is not a positive
    /// multiple of `turbo::BLOCK_SIZE`. Misconfiguring this would leave the
    /// trim path silently broken; failing fast at construction is the only
    /// correct contract.
    pub fn new_with_mode(max_size: i32, mode: KVCacheMode) -> Self {
        Self::new_with_mode_and_seed(max_size, mode, TURBO_DEFAULT_SEED)
    }

    /// Like [`RotatingKVCache::new_with_mode`] but lets the caller pin a
    /// specific Turbo4 sign-vector seed.
    ///
    /// Production callers should prefer `new_with_mode`; the explicit seed is
    /// exposed for tests, benchmarks, and the detach/adopt path which must
    /// preserve the original seed.
    pub fn new_with_mode_and_seed(max_size: i32, mode: KVCacheMode, turbo_seed: u32) -> Self {
        if mode == KVCacheMode::Turbo4Asym {
            assert!(
                max_size > 0 && max_size % turbo::BLOCK_SIZE == 0,
                "RotatingKVCache::new_with_mode: max_size must be a positive multiple of \
                 turbo::BLOCK_SIZE ({}); got {max_size}. See type docs for rationale.",
                turbo::BLOCK_SIZE
            );
        }
        Self {
            keys: None,
            values: None,
            max_size,
            buffer_size: 0,
            offset: 0,
            speculative_ring_origin: None,
            start_position: 0,
            idx: 0,
            step: 256,
            mode,
            key_scales: None,
            val_scales: None,
            v_packed: None,
            v_norms: None,
            v_rescale: None,
            turbo_params: None,
            turbo_seed,
            inplace_marker: None,
            decode_undo: None,
        }
    }

    /// Check if cache is empty
    pub fn is_empty(&self) -> bool {
        self.keys.is_none()
    }

    /// Get current sequence length in cache
    pub fn seq_len(&self) -> i32 {
        if self.buffer_size > 0 {
            return self.idx.max(0);
        }
        if let Some(ref keys) = self.keys {
            let shape = ffi::array_shape(keys);
            if shape.len() >= 3 { shape[2] } else { 0 }
        } else {
            0
        }
    }

    /// Dtype of the keys and values [`Self::update_and_fetch`] returns for
    /// an append of `incoming_dtype` K/V. `Turbo4Asym` casts K to FP16 and
    /// dequantizes V to FP16; every other mode stores (or falls back to
    /// storing) the incoming dtype unchanged.
    ///
    /// A model that plans its sliding-window SDPA route before the
    /// projections run reads this so its plan sees the K/V dtype the layer
    /// will attend over, not the activation dtype (issue #2621).
    ///
    /// Used by: Gemma 3 (`Gemma3Model`, `Gemma3StageModel`,
    /// `Gemma3Backbone`) and Gemma 4 (`Gemma4TextModel`) prefill planning.
    pub fn fetched_kv_dtype(&self, incoming_dtype: i32) -> i32 {
        match self.mode {
            KVCacheMode::Turbo4Asym => dtype::FLOAT16,
            KVCacheMode::Fp16
            | KVCacheMode::Fp8E4m3
            | KVCacheMode::Int8
            | KVCacheMode::Q4
            | KVCacheMode::Turbo4
            | KVCacheMode::Turbo4Delegated
            | KVCacheMode::Turbo3Asym => incoming_dtype,
        }
    }

    /// Storage mode a cache built with `max_size` and `requested` actually
    /// holds, mirroring the per-mode branches of [`Self::update_and_fetch`].
    ///
    /// Only `Turbo4Asym` on a positive multiple of [`turbo::BLOCK_SIZE`] is
    /// quantized; `Int8`, `Turbo4`, `Turbo4Delegated` and `Turbo3Asym` fall
    /// back to FP16 storage there, and a misaligned `Turbo4Asym` window cannot
    /// be built at all (see [`Self::new_with_mode`]), so model builders
    /// downgrade it to FP16. Keep this function and the `update_and_fetch`
    /// match in step: per-layer KV reports (issue #2783) count only the
    /// layers this returns a quantized mode for.
    pub const fn stored_mode(max_size: i32, requested: KVCacheMode) -> KVCacheMode {
        match requested {
            KVCacheMode::Turbo4Asym if max_size > 0 && max_size % turbo::BLOCK_SIZE == 0 => {
                KVCacheMode::Turbo4Asym
            }
            _ => KVCacheMode::Fp16,
        }
    }

    /// Update cache with new key/value, rotating if necessary.
    ///
    /// Returns the full cached keys/values, always in FP16 — the public
    /// contract is mode-independent. The `Turbo4Asym` path quantizes V on
    /// write and dequantizes the visible window on read so attention kernels
    /// see standard FP16 tensors regardless of stored representation.
    pub fn update_and_fetch(
        &mut self,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        match self.mode {
            KVCacheMode::Fp16 | KVCacheMode::Fp8E4m3 => {
                self.update_and_fetch_fp16(new_keys, new_values)
            }
            KVCacheMode::Int8 => {
                // INT8 support for RotatingKVCache is not part of B9 / issue
                // Fall back to FP16 storage so the path is correct, even
                // if mis-configured. A future sub-issue can wire INT8 in.
                self.update_and_fetch_fp16(new_keys, new_values)
            }
            KVCacheMode::Turbo4Asym => {
                self.clear_decode_undo();
                self.update_and_fetch_turbo4_asym(new_keys, new_values)
            }
            KVCacheMode::Turbo4 => {
                // Symmetric Turbo4 is not wired into RotatingKVCache
                // by B9 / (RotatingKVCache currently supports only
                // Fp16/Int8/Turbo4Asym). Fall back to FP16 so a mis-configured
                // sliding-window model does not panic; a future sub-issue can
                // wire symmetric K/V quantization in.
                self.update_and_fetch_fp16(new_keys, new_values)
            }
            KVCacheMode::Turbo4Delegated => {
                // Delegated hot/cold is not wired into RotatingKVCache
                // by B7 / (the delegated path targets dense caches).
                // Fall back to FP16 so a mis-configured sliding-window model does
                // not panic.
                self.update_and_fetch_fp16(new_keys, new_values)
            }
            KVCacheMode::Turbo3Asym => {
                // Turbo3Asym is not wired into RotatingKVCache in
                // this PR — wraparound + 3-bit re-pack alignment requires its
                // own analysis (mirrors B9 / for Turbo4Asym). Fall
                // back to FP16 so sliding-window models with `--kv-cache-mode
                // fp16+turbo3` do not panic; a follow-up sub-issue can wire
                // Turbo3 into the rotating path once dense Turbo3 is validated.
                self.update_and_fetch_fp16(new_keys, new_values)
            }
            KVCacheMode::Q4 => {
                // Q4 is a full-attention storage (issue #4134): a sliding
                // window stays FP16, as `stored_mode` reports.
                self.update_and_fetch_fp16(new_keys, new_values)
            }
        }
    }

    fn update_and_fetch_fp16(
        &mut self,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        if self.buffer_size > 0 {
            self.clear_decode_undo();
            return self.update_and_fetch_buffered_fp16(new_keys, new_values);
        }

        let new_seq_len = {
            let shape = ffi::array_shape(&new_keys);
            shape[2]
        };

        if new_seq_len > 1 {
            // A multi-token append rewrites the buffer layout, so no logged
            // decode write describes the cache after it.
            self.clear_decode_undo();
            return self.update_concat(new_keys, new_values, new_seq_len);
        }

        self.update_in_place(new_keys, new_values)
    }

    /// Enable upstream-style buffered rotating semantics for speculative
    /// verification bursts.
    ///
    /// This mirrors mlx-vlm's `BufferedRotatingKVCache`: the logical attention
    /// window remains `max_size`, but the backing buffer receives extra
    /// temporary slack (`buffer_size`) so an MTP verify block can append and
    /// then roll back without overwriting the oldest still-visible window
    /// entries. Existing ring contents are converted into temporal order.
    ///
    /// Used by: Gemma 4 MTP target caches near sliding-window rollover.
    pub fn enable_speculative_buffer(&mut self, buffer_size: i32) -> Result<(), String> {
        self.clear_decode_undo();
        let buffer_size = buffer_size.max(0);
        if buffer_size > 0 && self.max_size <= 0 {
            return Err("RotatingKVCache speculative buffering requires a positive window".into());
        }
        if buffer_size <= self.buffer_size && self.buffer_size > 0 {
            return Ok(());
        }
        if self.mode != KVCacheMode::Fp16 {
            return Err(format!(
                "RotatingKVCache::enable_speculative_buffer only supports FP16 storage; \
                 got {:?}",
                self.mode
            ));
        }

        if self.buffer_size == 0 && buffer_size > 0 {
            let oversized = self
                .keys
                .as_ref()
                .is_some_and(|keys| ffi::array_shape(keys)[2] > self.max_size);
            let cursor = if oversized {
                0
            } else {
                self.idx.rem_euclid(self.max_size)
            };
            self.speculative_ring_origin = Some((self.offset, cursor));
        }

        if self.keys.is_none() {
            self.buffer_size = self.buffer_size.max(buffer_size);
            self.idx = 0;
            self.start_position = self.offset;
            return Ok(());
        }
        if self.values.is_none() {
            return Err(
                "RotatingKVCache::enable_speculative_buffer requires a value buffer".into(),
            );
        }

        let (mut window, keep) = {
            let keys = self.keys.as_ref().expect("keys checked above");
            let values = self.values.as_ref().expect("values checked above");
            self.visible_window(&[keys, values], self.max_size)
        };
        let kept_values = window.pop().expect("one window slice per array");
        let kept_keys = window.pop().expect("one window slice per array");
        self.buffer_size = self.buffer_size.max(buffer_size);
        let k_shape = ffi::array_shape(&kept_keys);
        let v_shape = ffi::array_shape(&kept_values);

        let capacity = self.buffered_capacity_for(keep, 0);
        let k_zeros = ffi::zeros(
            &[k_shape[0], k_shape[1], capacity, k_shape[3]],
            ffi::array_dtype(&kept_keys),
        );
        let v_zeros = ffi::zeros(
            &[v_shape[0], v_shape[1], capacity, v_shape[3]],
            ffi::array_dtype(&kept_values),
        );

        self.keys = Some(if keep > 0 {
            ffi::slice_update(
                &k_zeros,
                &kept_keys,
                &[0, 0, 0, 0],
                &[k_shape[0], k_shape[1], keep, k_shape[3]],
            )
        } else {
            k_zeros
        });
        self.values = Some(if keep > 0 {
            ffi::slice_update(
                &v_zeros,
                &kept_values,
                &[0, 0, 0, 0],
                &[v_shape[0], v_shape[1], keep, v_shape[3]],
            )
        } else {
            v_zeros
        });
        self.idx = keep;
        self.start_position = self.offset - keep;
        Ok(())
    }

    fn buffered_target_size(&self, incoming: i32) -> i32 {
        self.max_size + self.buffer_size.max(incoming).max(0)
    }

    fn buffered_capacity_for(&self, needed: i32, incoming: i32) -> i32 {
        let target = needed.max(self.buffered_target_size(incoming));
        ((target + self.step - 1) / self.step) * self.step
    }

    fn buffered_planned_drop(&self, incoming: i32) -> i32 {
        let needed = self.idx + incoming;
        let target_size = self.buffered_target_size(incoming);
        if needed <= target_size {
            return 0;
        }
        let target_start = (self.offset - self.max_size + 1).max(0);
        (target_start - self.start_position).max(0).min(self.idx)
    }

    fn compact_buffered_prefix(&mut self, drop: i32) {
        if drop <= 0 || self.keys.is_none() {
            return;
        }
        let keep = self.idx - drop;
        let keys = self.keys.as_ref().unwrap();
        let values = self
            .values
            .as_ref()
            .expect("buffered rotating cache keeps values with keys");
        let k_shape = ffi::array_shape(keys);
        let v_shape = ffi::array_shape(values);
        let capacity = k_shape[2];
        let kept_keys = ffi::slice(
            keys,
            &[0, 0, drop, 0],
            &[k_shape[0], k_shape[1], self.idx, k_shape[3]],
        );
        let kept_values = ffi::slice(
            values,
            &[0, 0, drop, 0],
            &[v_shape[0], v_shape[1], self.idx, v_shape[3]],
        );
        let k_zeros = ffi::zeros(
            &[k_shape[0], k_shape[1], capacity, k_shape[3]],
            ffi::array_dtype(keys),
        );
        let v_zeros = ffi::zeros(
            &[v_shape[0], v_shape[1], capacity, v_shape[3]],
            ffi::array_dtype(values),
        );
        self.keys = Some(if keep > 0 {
            ffi::slice_update(
                &k_zeros,
                &kept_keys,
                &[0, 0, 0, 0],
                &[k_shape[0], k_shape[1], keep, k_shape[3]],
            )
        } else {
            k_zeros
        });
        self.values = Some(if keep > 0 {
            ffi::slice_update(
                &v_zeros,
                &kept_values,
                &[0, 0, 0, 0],
                &[v_shape[0], v_shape[1], keep, v_shape[3]],
            )
        } else {
            v_zeros
        });
        self.start_position += drop;
        self.idx = keep;
    }

    fn ensure_buffered_capacity(
        &mut self,
        new_keys: &MlxArray,
        new_values: &MlxArray,
        needed: i32,
        incoming: i32,
    ) {
        if let Some(keys) = self.keys.as_ref()
            && needed <= ffi::array_shape(keys)[2]
        {
            return;
        }

        let new_k_shape = ffi::array_shape(new_keys);
        let new_v_shape = ffi::array_shape(new_values);
        let capacity = self.buffered_capacity_for(needed, incoming);
        let k_zeros = ffi::zeros(
            &[new_k_shape[0], new_k_shape[1], capacity, new_k_shape[3]],
            ffi::array_dtype(new_keys),
        );
        let v_zeros = ffi::zeros(
            &[new_v_shape[0], new_v_shape[1], capacity, new_v_shape[3]],
            ffi::array_dtype(new_values),
        );

        if self.keys.is_none() || self.idx <= 0 {
            self.keys = Some(k_zeros);
            self.values = Some(v_zeros);
            return;
        }

        let keys = self.keys.as_ref().unwrap();
        let values = self
            .values
            .as_ref()
            .expect("buffered rotating cache keeps values with keys");
        let k_shape = ffi::array_shape(keys);
        let v_shape = ffi::array_shape(values);
        let live_keys = ffi::slice(
            keys,
            &[0, 0, 0, 0],
            &[k_shape[0], k_shape[1], self.idx, k_shape[3]],
        );
        let live_values = ffi::slice(
            values,
            &[0, 0, 0, 0],
            &[v_shape[0], v_shape[1], self.idx, v_shape[3]],
        );
        self.keys = Some(ffi::slice_update(
            &k_zeros,
            &live_keys,
            &[0, 0, 0, 0],
            &[k_shape[0], k_shape[1], self.idx, k_shape[3]],
        ));
        self.values = Some(ffi::slice_update(
            &v_zeros,
            &live_values,
            &[0, 0, 0, 0],
            &[v_shape[0], v_shape[1], self.idx, v_shape[3]],
        ));
    }

    fn update_and_fetch_buffered_fp16(
        &mut self,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let incoming = ffi::array_shape(&new_keys)[2];
        let drop = self.buffered_planned_drop(incoming);
        self.compact_buffered_prefix(drop);

        let needed = self.idx + incoming;
        self.ensure_buffered_capacity(
            new_keys.as_ref().unwrap(),
            new_values.as_ref().unwrap(),
            needed,
            incoming,
        );

        let mut k_buffer = self.keys.take().unwrap();
        let mut v_buffer = self.values.take().unwrap();
        let k_shape = ffi::array_shape(&k_buffer);
        let v_shape = ffi::array_shape(&v_buffer);
        let pos = self.idx;
        k_buffer = ffi::slice_update(
            &k_buffer,
            &new_keys,
            &[0, 0, pos, 0],
            &[k_shape[0], k_shape[1], needed, k_shape[3]],
        );
        v_buffer = ffi::slice_update(
            &v_buffer,
            &new_values,
            &[0, 0, pos, 0],
            &[v_shape[0], v_shape[1], needed, v_shape[3]],
        );

        self.idx = needed;
        self.offset += incoming;

        let k_out = ffi::slice(
            &k_buffer,
            &[0, 0, 0, 0],
            &[k_shape[0], k_shape[1], self.idx, k_shape[3]],
        );
        let v_out = ffi::slice(
            &v_buffer,
            &[0, 0, 0, 0],
            &[v_shape[0], v_shape[1], self.idx, v_shape[3]],
        );
        self.keys = Some(k_buffer);
        self.values = Some(v_buffer);
        (k_out, v_out)
    }

    fn update_concat(
        &mut self,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
        new_seq_len: i32,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        if self.keys.is_none() {
            self.offset += new_seq_len;
            // A fill past the window stores only its newest positions as a
            // fresh buffer, so every sliding layer stops holding its whole
            // prompt until decode; attention still gets every key (#3062).
            if let Some(keep) = self.first_fill_keep(new_seq_len) {
                self.idx = keep;
                self.keys = Some(Self::first_fill_tail(&new_keys, keep));
                self.values = Some(Self::first_fill_tail(&new_values, keep));
            } else {
                self.idx = new_seq_len;
                self.keys = Some(ffi::contiguous(&new_keys, false));
                self.values = Some(ffi::contiguous(&new_values, false));
            }
            return (new_keys, new_values);
        }

        let keys = self.keys.as_ref().expect("keys checked above");
        let values = self
            .values
            .as_ref()
            .expect("values lockstep with keys in update_concat");
        let (mut prior, kept_len) = self.visible_window(&[keys, values], self.max_size - 1);
        let base_v = prior.pop().expect("one window slice per array");
        let base_k = prior.pop().expect("one window slice per array");

        let concat_k = concatenate(&base_k, &new_keys, 2);
        let concat_v = concatenate(&base_v, &new_values, 2);

        self.offset += new_seq_len;
        self.idx = kept_len + new_seq_len;
        self.keys = Some(ffi::contiguous(&concat_k, false));
        self.values = Some(ffi::contiguous(&concat_v, false));
        (concat_k, concat_v)
    }

    /// Physical range `[start, end)` a single-token update keeps from an
    /// over-window (longer than `max_size`) buffer: the newest `max_size`
    /// slots before `idx`. Only a multi-token append leaves such a buffer, and
    /// it stores the slots in chronological order, so `idx` is the end of the
    /// live tokens; a `trim` since then moved it back past rolled-back keys,
    /// which the physical end would still include.
    ///
    /// Used by: [`Self::update_in_place`], [`Self::update_turbo4_in_place`].
    fn over_window_keep_range(&self, physical_len: i32) -> (i32, i32) {
        let end = self.idx.clamp(0, physical_len);
        ((end - self.max_size).max(0), end)
    }

    /// The newest `max_keep` visible slots, in chronological order, sliced
    /// identically from every array in `arrays`.
    ///
    /// `arrays` are buffers that hold one slot per token along axis 2 in the
    /// key buffer's layout: `keys`/`values` for FP16 storage, and `keys` plus
    /// the `v_packed`/`v_norms`/`v_rescale` sidecars for Turbo4Asym, so both
    /// storage modes keep exactly the same prior tokens. The first array sets
    /// the physical length. Returns one slice per input, in input order, and
    /// the number of slots kept.
    ///
    /// A multi-token append passes `max_keep = max_size - 1`; converting the
    /// ring for speculative buffering passes `max_size`. For an append, two
    /// rules pick the window:
    ///
    /// - Only the `visible_len()` prior slots, rotated into chronological
    ///   order after a wrap (`logical_start`). The physical buffer can be
    ///   longer: decode grows it by `step` zero slots ahead of `offset`, and
    ///   `trim` (speculative rollback, truncated snapshot restore) mirrors
    ///   upstream and only rewinds `offset`/`idx`, leaving rolled-back keys
    ///   in place. The caller's mask is sized from `visible_len()`
    ///   (`first_cache_live_len` in Gemma 4, `live_len` in Gemma 3), so a
    ///   window wider than that attends zero-filled or stale slots and leaves
    ///   the mask shorter than the keys (#1793).
    /// - At most `max_size - 1` of them, dropping the oldest. This mirrors
    ///   upstream `RotatingKVCache._update_concat`, which keeps `max_size - 1`
    ///   prior tokens and appends ALL new ones: the return must include every
    ///   key the incoming rows can attend, and clamping it to `max_size`
    ///   starves the earliest rows of a continuation chunk at least
    ///   `max_size` long of their window (all-masked rows, NaN, `<pad>`
    ///   decode, #678, the chunked-prefill sibling of #401/#413).
    ///
    /// Used by: [`Self::update_concat`], [`Self::update_turbo4_concat`],
    /// [`Self::enable_speculative_buffer`].
    fn visible_window(
        &self,
        arrays: &[&MlxArray],
        max_keep: i32,
    ) -> (Vec<UniquePtr<MlxArray>>, i32) {
        let physical_len = arrays.first().map_or(0, |first| ffi::array_shape(first)[2]);
        let visible_len = self.visible_len().min(physical_len).max(0);
        let logical_start = self.logical_start().min(physical_len).max(0);
        // Chronological slot `i` of the visible window lives at physical
        // `logical_start + i` for `i < tail_len` (the part before the wrap
        // point), and at physical `i - tail_len` after it.
        let tail_len = (physical_len - logical_start).min(visible_len);
        let head_len = visible_len - tail_len;
        let drop = (visible_len - max_keep.max(0)).clamp(0, visible_len);
        let kept_len = visible_len - drop;

        let slice_range = |arr: &MlxArray, start: i32, stop: i32| {
            let shape = ffi::array_shape(arr);
            ffi::slice(
                arr,
                &[0, 0, start, 0],
                &[shape[0], shape[1], stop, shape[3]],
            )
        };
        let tail = (drop < tail_len).then_some((logical_start + drop, logical_start + tail_len));
        let head_from = (drop - tail_len).max(0);
        let head = (head_from < head_len).then_some((head_from, head_len));

        let window = arrays
            .iter()
            .map(|arr| match (tail, head) {
                (Some((t0, t1)), Some((h0, h1))) => {
                    concatenate(&slice_range(arr, t0, t1), &slice_range(arr, h0, h1), 2)
                }
                (Some((start, stop)), None) | (None, Some((start, stop))) => {
                    slice_range(arr, start, stop)
                }
                (None, None) => slice_range(arr, 0, 0),
            })
            .collect();
        (window, kept_len)
    }

    /// The newest `max_keep` live positions as `(keys, values)` in
    /// chronological order, without changing the cache: what a forward that
    /// must not write (a diffusion canvas, a speculative verify) attends in
    /// front of its own rows. `None` when there is nothing to keep, or when
    /// the ring does not store plain keys and values.
    ///
    /// Used by: DeepSeekV4 (MIR block diffusion and self-speculation).
    pub fn peek_window(&self, max_keep: i32) -> Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)> {
        let (keys, values) = (self.keys.as_ref()?, self.values.as_ref()?);
        let (mut window, kept) = self.visible_window(&[keys, values], max_keep);
        if kept == 0 {
            return None;
        }
        let values = window.pop()?;
        let keys = window.pop()?;
        Some((keys, values))
    }

    fn update_in_place(
        &mut self,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        if let Some(ref keys) = self.keys {
            let shape = ffi::array_shape(keys);
            let buffer_size = shape[2];
            if buffer_size > self.max_size {
                // Re-slicing an over-window buffer moves every slot; only a
                // multi-token append (which already cleared the log) leaves
                // one, but never keep an entry across a layout change.
                self.clear_decode_undo();
                // Keep the newest `max_size` slots before `idx`, not before
                // the physical end: a `trim` after the over-window append
                // rewound `idx` past rolled-back keys that must not survive.
                let (start, end) = self.over_window_keep_range(buffer_size);
                let ks = ffi::array_shape(self.keys.as_ref().unwrap());
                let vs = ffi::array_shape(self.values.as_ref().unwrap());
                self.keys = Some(ffi::contiguous(
                    &ffi::slice(
                        self.keys.as_ref().unwrap(),
                        &[0, 0, start, 0],
                        &[ks[0], ks[1], end, ks[3]],
                    ),
                    false,
                ));
                self.values = Some(ffi::contiguous(
                    &ffi::slice(
                        self.values.as_ref().unwrap(),
                        &[0, 0, start, 0],
                        &[vs[0], vs[1], end, vs[3]],
                    ),
                    false,
                ));
                self.idx = end - start;
            }
        }

        if self.keys.is_none() {
            let shape = ffi::array_shape(&new_keys);
            let batch = shape[0];
            let heads = shape[1];
            let head_dim = shape[3];
            let value_shape = ffi::array_shape(&new_values);
            let value_head_dim = value_shape[3];

            let k_zeros = ffi::zeros(
                &[batch, heads, self.max_size, head_dim],
                ffi::array_dtype(&new_keys),
            );
            let v_zeros = ffi::zeros(
                &[batch, heads, self.max_size, value_head_dim],
                ffi::array_dtype(&new_values),
            );

            let k = ffi::slice_update(
                &k_zeros,
                &new_keys,
                &[0, 0, 0, 0],
                &[batch, heads, 1, head_dim],
            );
            let v = ffi::slice_update(
                &v_zeros,
                &new_values,
                &[0, 0, 0, 0],
                &[batch, heads, 1, value_head_dim],
            );

            self.offset = 1;
            self.idx = 1;
            self.keys = Some(ffi::contiguous(&k, false));
            self.values = Some(ffi::contiguous(&v, false));

            let k_out = ffi::slice(&k, &[0, 0, 0, 0], &[batch, heads, 1, head_dim]);
            let v_out = ffi::slice(&v, &[0, 0, 0, 0], &[batch, heads, 1, value_head_dim]);
            return (k_out, v_out);
        }

        let mut k_buffer = self.keys.take().unwrap();
        let mut v_buffer = self.values.take().unwrap();

        let shape = ffi::array_shape(&k_buffer);
        let batch = shape[0];
        let heads = shape[1];
        let buffer_size = shape[2];
        let head_dim = shape[3];
        let value_shape = ffi::array_shape(&v_buffer);
        let value_head_dim = value_shape[3];

        if self.idx >= buffer_size && buffer_size < self.max_size {
            let grow_by = self.step.min(self.max_size - buffer_size).max(0);
            if grow_by > 0 {
                let k_zeros = ffi::zeros(
                    &[batch, heads, grow_by, head_dim],
                    ffi::array_dtype(&new_keys),
                );
                let v_zeros = ffi::zeros(
                    &[batch, heads, grow_by, value_head_dim],
                    ffi::array_dtype(&new_values),
                );
                k_buffer = concatenate(&k_buffer, &k_zeros, 2);
                v_buffer = concatenate(&v_buffer, &v_zeros, 2);
            }
        }

        let idx_before = self.idx;
        if self.idx >= self.max_size {
            self.idx = 0;
        }

        let pos = self.idx;
        if self.decode_undo.is_some() {
            self.record_decode_write(&k_buffer, &v_buffer, pos, self.offset, idx_before);
        }
        // Warmup slot that was never valid, in buffers this cache's own last
        // write produced (a growth concat or trim above gives new handles and
        // fails the check): write it in place (see `inplace_marker`).
        let inplace = kv_inplace_write_enabled()
            && self.offset < self.max_size
            && pos == self.offset
            && match &self.inplace_marker {
                Some(m) => {
                    m.live_len == pos
                        && ffi::array_same_handle(&m.keys, &k_buffer)
                        && ffi::array_same_handle(&m.values, &v_buffer)
                }
                None => false,
            }
            && ffi::default_device_is_gpu();
        let (k_buffer, v_buffer) = if inplace {
            let start = [0, 0, pos, 0];
            (
                ffi::inplace_slice_write(&k_buffer, &new_keys, &start),
                ffi::inplace_slice_write(&v_buffer, &new_values, &start),
            )
        } else {
            (
                ffi::slice_update(
                    &k_buffer,
                    &new_keys,
                    &[0, 0, pos, 0],
                    &[batch, heads, pos + 1, head_dim],
                ),
                ffi::slice_update(
                    &v_buffer,
                    &new_values,
                    &[0, 0, pos, 0],
                    &[batch, heads, pos + 1, value_head_dim],
                ),
            )
        };
        self.inplace_marker = Some(InplaceWriteMarker {
            keys: ffi::array_handle_clone(&k_buffer),
            values: ffi::array_handle_clone(&v_buffer),
            live_len: pos + 1,
        });

        self.offset += 1;
        self.idx += 1;

        if self.offset < self.max_size {
            let k_out = ffi::slice(
                &k_buffer,
                &[0, 0, 0, 0],
                &[batch, heads, self.offset, head_dim],
            );
            let v_out = ffi::slice(
                &v_buffer,
                &[0, 0, 0, 0],
                &[batch, heads, self.offset, value_head_dim],
            );
            self.keys = Some(k_buffer);
            self.values = Some(v_buffer);
            (k_out, v_out)
        } else {
            let k_out = ffi::contiguous(&k_buffer, false);
            let v_out = ffi::contiguous(&v_buffer, false);
            self.keys = Some(k_buffer);
            self.values = Some(v_buffer);
            (k_out, v_out)
        }
    }

    // -----------------------------------------------------------------------
    // Turbo4Asym update path (B9)
    //
    // Storage layout when `mode == KVCacheMode::Turbo4Asym`:
    //   - keys     : [B, H, max_size, K_dim]    FP16 — same as Fp16 path
    //   - v_packed : [B, H, max_size, V_dim/2]  UINT8 — nibble-packed indices
    //   - v_norms  : [B, H, max_size, 1]        FP16 — per-token V L2 norms
    //   - values   : None — Turbo4Asym never stores fp16 V
    //
    // Block alignment invariant: `max_size % BLOCK_SIZE == 0` (asserted by
    // `new_with_mode`). Quantization is per-token along `head_dim`, so each
    // ring-buffer slot is independent — wraparound at any 32-aligned `idx`
    // lands on a fresh slot whose packed bytes can be overwritten without
    // disturbing neighbours.
    // -----------------------------------------------------------------------

    fn update_and_fetch_turbo4_asym(
        &mut self,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let new_seq_len = {
            let shape = ffi::array_shape(&new_keys);
            shape[2]
        };

        // Cast incoming K/V to FP16 to match the cache contract, then quantize
        // V before any cache mutation.
        let new_keys_f16 = ffi::astype(&new_keys, dtype::FLOAT16);
        let new_values_f16 = ffi::astype(&new_values, dtype::FLOAT16);

        // Lazy-init TurboQuantParams once V head_dim is known.
        if self.turbo_params.is_none() {
            let v_shape = ffi::array_shape(&new_values_f16);
            let v_head_dim = v_shape[3] as u32;
            self.turbo_params = Some(turbo::TurboQuantParams::new(v_head_dim, self.turbo_seed));
        }
        let params = self
            .turbo_params
            .as_ref()
            .expect("turbo_params just initialised");
        let (v_packed_new, v_norms_new, v_rescale_new) =
            turbo::quant::quantize_v_turbo4(&new_values_f16, params);

        if new_seq_len > 1 {
            self.update_turbo4_concat(
                new_keys_f16,
                v_packed_new,
                v_norms_new,
                v_rescale_new,
                new_seq_len,
            )
        } else {
            self.update_turbo4_in_place(new_keys_f16, v_packed_new, v_norms_new, v_rescale_new)
        }
    }

    /// Multi-token (prefill) path for Turbo4Asym. Mirrors
    /// `update_concat` but operates on the V sidecars instead of an FP16 V
    /// buffer. K side is identical to the FP16 path.
    fn update_turbo4_concat(
        &mut self,
        new_keys_f16: UniquePtr<MlxArray>,
        v_packed_new: UniquePtr<MlxArray>,
        v_norms_new: UniquePtr<MlxArray>,
        v_rescale_new: UniquePtr<MlxArray>,
        new_seq_len: i32,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        // First update: just install (Same shape semantics as Fp16 path.)
        if self.keys.is_none() {
            self.offset += new_seq_len;
            // Window-only first fill, as in `update_concat` (#3062). The V
            // sidecars are quantized per token, so they slice like the keys.
            if let Some(keep) = self.first_fill_keep(new_seq_len) {
                self.idx = keep;
                self.keys = Some(Self::first_fill_tail(&new_keys_f16, keep));
                self.v_packed = Some(Self::first_fill_tail(&v_packed_new, keep));
                self.v_norms = Some(Self::first_fill_tail(&v_norms_new, keep));
                self.v_rescale = Some(Self::first_fill_tail(&v_rescale_new, keep));
            } else {
                self.idx = new_seq_len;
                self.keys = Some(ffi::contiguous(&new_keys_f16, false));
                self.v_packed = Some(ffi::contiguous(&v_packed_new, false));
                self.v_norms = Some(ffi::contiguous(&v_norms_new, false));
                self.v_rescale = Some(ffi::contiguous(&v_rescale_new, false));
            }
            // Build fp16 V output by dequantizing the packed slice we just stored.
            let params = self
                .turbo_params
                .as_ref()
                .expect("turbo_params populated by caller");
            let v_out = turbo::quant::dequantize_v_turbo4(&v_packed_new, &v_norms_new, params);
            return (new_keys_f16, v_out);
        }

        // Same prior window as the FP16 `update_concat`: the `visible_len()`
        // prior keys in chronological order, at most `max_size - 1` of them,
        // with the identical slices applied to every V sidecar. Concatenating
        // the whole physical buffer instead returned decode-growth zero slots
        // and rolled-back draft keys, more keys than the `visible_len()`-sized
        // mask covers (#1793).
        let (mut prior, kept_len) = {
            let keys = self.keys.as_ref().expect("keys checked above");
            let v_packed = self
                .v_packed
                .as_ref()
                .expect("v_packed lockstep with keys in rotating cache");
            let v_norms = self
                .v_norms
                .as_ref()
                .expect("v_norms lockstep with keys in rotating cache");
            let v_rescale = self
                .v_rescale
                .as_ref()
                .expect("v_rescale lockstep with v_norms in rotating cache");
            self.visible_window(&[keys, v_packed, v_norms, v_rescale], self.max_size - 1)
        };
        let base_vr = prior.pop().expect("one window slice per array");
        let base_vn = prior.pop().expect("one window slice per array");
        let base_vp = prior.pop().expect("one window slice per array");
        let base_k = prior.pop().expect("one window slice per array");

        let concat_k = concatenate(&base_k, &new_keys_f16, 2);
        let concat_vp = concatenate(&base_vp, &v_packed_new, 2);
        let concat_vn = concatenate(&base_vn, &v_norms_new, 2);
        let concat_vr = concatenate(&base_vr, &v_rescale_new, 2);

        let total_len = kept_len + new_seq_len;
        self.offset += new_seq_len;

        // Return and store every concatenated key, exactly as FP16 does
        // (#678): the earliest incoming rows need their full window. An
        // over-window result is a temporary oversized buffer that the next
        // single-token update pre-trims back to `max_size`. Block alignment is
        // preserved: per-token quantization means slicing a packed buffer
        // along axis=2 always yields valid packed tokens.
        let params = self
            .turbo_params
            .as_ref()
            .expect("turbo_params populated by caller");
        let v_out = turbo::quant::dequantize_v_turbo4(&concat_vp, &concat_vn, params);
        self.idx = total_len;
        self.keys = Some(ffi::contiguous(&concat_k, false));
        self.v_packed = Some(ffi::contiguous(&concat_vp, false));
        self.v_norms = Some(ffi::contiguous(&concat_vn, false));
        self.v_rescale = Some(ffi::contiguous(&concat_vr, false));
        (concat_k, v_out)
    }

    /// Single-token (decode) path for Turbo4Asym. Mirrors `update_in_place`,
    /// writing the new packed token + norm into the ring buffer at `self.idx`.
    /// Wraparound at `idx == max_size` resets `idx` to 0 — because each token
    /// is independently quantized, the overwrite is byte-correct without any
    /// re-quantize work.
    fn update_turbo4_in_place(
        &mut self,
        new_keys_f16: UniquePtr<MlxArray>,
        v_packed_new: UniquePtr<MlxArray>,
        v_norms_new: UniquePtr<MlxArray>,
        v_rescale_new: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        // First-call init mirrors the FP16 path: pre-allocate the ring buffer.
        if self.keys.is_none() {
            let shape = ffi::array_shape(&new_keys_f16);
            let batch = shape[0];
            let heads = shape[1];
            let head_dim = shape[3];
            let vp_shape = ffi::array_shape(&v_packed_new);
            let v_packed_dim = vp_shape[3];

            let k_zeros = ffi::zeros(
                &[batch, heads, self.max_size, head_dim],
                ffi::array_dtype(&new_keys_f16),
            );
            let vp_zeros = ffi::zeros(&[batch, heads, self.max_size, v_packed_dim], dtype::UINT8);
            let vn_zeros = ffi::zeros(&[batch, heads, self.max_size, 1], dtype::FLOAT16);
            let vr_zeros = ffi::zeros(&[batch, heads, self.max_size, 1], dtype::FLOAT16);

            let k = ffi::slice_update(
                &k_zeros,
                &new_keys_f16,
                &[0, 0, 0, 0],
                &[batch, heads, 1, head_dim],
            );
            let vp = ffi::slice_update(
                &vp_zeros,
                &v_packed_new,
                &[0, 0, 0, 0],
                &[batch, heads, 1, v_packed_dim],
            );
            let vn = ffi::slice_update(
                &vn_zeros,
                &v_norms_new,
                &[0, 0, 0, 0],
                &[batch, heads, 1, 1],
            );
            let vr = ffi::slice_update(
                &vr_zeros,
                &v_rescale_new,
                &[0, 0, 0, 0],
                &[batch, heads, 1, 1],
            );

            self.offset = 1;
            self.idx = 1;
            self.keys = Some(ffi::contiguous(&k, false));
            self.v_packed = Some(ffi::contiguous(&vp, false));
            self.v_norms = Some(ffi::contiguous(&vn, false));
            self.v_rescale = Some(ffi::contiguous(&vr, false));

            // Build the FP16 V view from the single packed token.
            let params = self
                .turbo_params
                .as_ref()
                .expect("turbo_params populated by caller");
            let vp_slice = ffi::slice(&vp, &[0, 0, 0, 0], &[batch, heads, 1, v_packed_dim]);
            let vn_slice = ffi::slice(&vn, &[0, 0, 0, 0], &[batch, heads, 1, 1]);
            let v_out = turbo::quant::dequantize_v_turbo4(&vp_slice, &vn_slice, params);
            let k_out = ffi::slice(&k, &[0, 0, 0, 0], &[batch, heads, 1, head_dim]);
            return (k_out, v_out);
        }

        let mut k_buffer = self.keys.take().unwrap();
        let mut vp_buffer = self.v_packed.take().unwrap();
        let mut vn_buffer = self.v_norms.take().unwrap();
        let mut vr_buffer = self
            .v_rescale
            .take()
            .expect("v_rescale lockstep with v_norms in rotating cache");

        // Pre-trim an over-window buffer to its newest `max_size` slots, as
        // the FP16 `update_in_place` does. A first multi-token install longer
        // than the window stores every token (the earliest rows needed them),
        // and without this trim the ring below would wrap inside the longer
        // buffer: every decode step returned the surplus slots too, and slots
        // past `max_size` were never overwritten.
        let physical = ffi::array_shape(&k_buffer)[2];
        if physical > self.max_size {
            let (start, end) = self.over_window_keep_range(physical);
            let newest = |arr: &MlxArray| {
                let shape = ffi::array_shape(arr);
                ffi::contiguous(
                    &ffi::slice(arr, &[0, 0, start, 0], &[shape[0], shape[1], end, shape[3]]),
                    false,
                )
            };
            k_buffer = newest(&k_buffer);
            vp_buffer = newest(&vp_buffer);
            vn_buffer = newest(&vn_buffer);
            vr_buffer = newest(&vr_buffer);
            self.idx = end - start;
        }

        let shape = ffi::array_shape(&k_buffer);
        let batch = shape[0];
        let heads = shape[1];
        let buffer_size = shape[2];
        let head_dim = shape[3];
        let vp_shape = ffi::array_shape(&vp_buffer);
        let v_packed_dim = vp_shape[3];

        // Lazy buffer growth (mirrors fp16 path). For Turbo4Asym this only
        // fires before the first wraparound; once `buffer_size == max_size`
        // we stay there forever.
        if self.idx >= buffer_size && buffer_size < self.max_size {
            let grow_by = self.step.min(self.max_size - buffer_size).max(0);
            if grow_by > 0 {
                let k_zeros = ffi::zeros(
                    &[batch, heads, grow_by, head_dim],
                    ffi::array_dtype(&new_keys_f16),
                );
                let vp_zeros = ffi::zeros(&[batch, heads, grow_by, v_packed_dim], dtype::UINT8);
                let vn_zeros = ffi::zeros(&[batch, heads, grow_by, 1], dtype::FLOAT16);
                let vr_zeros = ffi::zeros(&[batch, heads, grow_by, 1], dtype::FLOAT16);
                k_buffer = concatenate(&k_buffer, &k_zeros, 2);
                vp_buffer = concatenate(&vp_buffer, &vp_zeros, 2);
                vn_buffer = concatenate(&vn_buffer, &vn_zeros, 2);
                vr_buffer = concatenate(&vr_buffer, &vr_zeros, 2);
            }
        }

        // Wraparound. Per-token independence makes this a simple in-place
        // overwrite; no block-edge re-quantization is required.
        if self.idx >= self.max_size {
            self.idx = 0;
        }

        let pos = self.idx;
        let k_buffer = ffi::slice_update(
            &k_buffer,
            &new_keys_f16,
            &[0, 0, pos, 0],
            &[batch, heads, pos + 1, head_dim],
        );
        let vp_buffer = ffi::slice_update(
            &vp_buffer,
            &v_packed_new,
            &[0, 0, pos, 0],
            &[batch, heads, pos + 1, v_packed_dim],
        );
        let vn_buffer = ffi::slice_update(
            &vn_buffer,
            &v_norms_new,
            &[0, 0, pos, 0],
            &[batch, heads, pos + 1, 1],
        );
        let vr_buffer = ffi::slice_update(
            &vr_buffer,
            &v_rescale_new,
            &[0, 0, pos, 0],
            &[batch, heads, pos + 1, 1],
        );

        self.offset += 1;
        self.idx += 1;

        // Build the FP16 V view from the visible window and return.
        let params = self
            .turbo_params
            .as_ref()
            .expect("turbo_params populated by caller");
        let result = if self.offset < self.max_size {
            let visible = self.offset;
            let k_out = ffi::slice(&k_buffer, &[0, 0, 0, 0], &[batch, heads, visible, head_dim]);
            let vp_view = ffi::slice(
                &vp_buffer,
                &[0, 0, 0, 0],
                &[batch, heads, visible, v_packed_dim],
            );
            let vn_view = ffi::slice(&vn_buffer, &[0, 0, 0, 0], &[batch, heads, visible, 1]);
            let v_out = turbo::quant::dequantize_v_turbo4(&vp_view, &vn_view, params);
            (k_out, v_out)
        } else {
            // Ring is full — return the contiguous full buffer view (matches
            // fp16 semantics: callers see the complete sliding window).
            let k_out = ffi::contiguous(&k_buffer, false);
            let v_out = turbo::quant::dequantize_v_turbo4(&vp_buffer, &vn_buffer, params);
            (k_out, v_out)
        };
        self.keys = Some(k_buffer);
        self.v_packed = Some(vp_buffer);
        self.v_norms = Some(vn_buffer);
        self.v_rescale = Some(vr_buffer);
        result
    }

    /// Get the current offset
    pub fn get_offset(&self) -> i32 {
        self.offset
    }

    /// Visible length exposed to decode attention.
    pub fn visible_len(&self) -> i32 {
        if self.buffer_size > 0 {
            return self.idx.max(0);
        }
        self.seq_len().min(self.offset).max(0)
    }

    /// Physical start index of the logical oldest token in the ring buffer.
    ///
    /// Before the cache wraps, the visible region starts at index 0. After
    /// wrapping, `idx` tracks the next write position, which is also the
    /// oldest logical token in the ring.
    pub fn logical_start(&self) -> i32 {
        if self.buffer_size > 0 {
            return 0;
        }
        let visible_len = self.visible_len();
        if visible_len == 0 || self.offset <= visible_len {
            0
        } else {
            self.idx.rem_euclid(visible_len)
        }
    }

    /// Next write slot of the ordinary unbuffered M=1 reference cache.
    /// Logical offset makes append, tail rollback and buffer compaction share
    /// one derivation; the anchor survives scheduler slices and snapshots.
    /// Used by: Gemma 4 31B MTP attention.
    pub fn speculative_ring_cursor(&self) -> Option<i32> {
        self.speculative_ring_origin.map(|(offset, cursor)| {
            (i64::from(cursor) + i64::from(self.offset) - i64::from(offset))
                .rem_euclid(i64::from(self.max_size)) as i32
        })
    }

    /// Re-anchor [`Self::speculative_ring_cursor`] after a multi-row append
    /// that classic decode also makes as one block: a prompt prefill, not a
    /// verify block. The unbuffered reference cache stores such a block in
    /// chronological order, so its next write slot is the block's end while
    /// the window has room and slot 0 once it is full or oversized, which is
    /// what [`Self::enable_speculative_buffer`] derives for a cache armed
    /// after its prefill. A cache armed before its prefill would otherwise
    /// carry the empty-cache anchor forward as if every prompt row had been
    /// decoded one at a time (issue #4172). A no-op on an unarmed cache.
    ///
    /// Used by: the Muse Glimmer speculative prefill.
    pub fn reanchor_speculative_ring_after_prefill(&mut self) {
        if self.speculative_ring_origin.is_some() && self.max_size > 0 {
            let cursor = if self.offset < self.max_size {
                self.offset
            } else {
                0
            };
            self.speculative_ring_origin = Some((self.offset, cursor));
        }
    }

    /// Internal write position in the ring buffer.
    ///
    /// Mirrors Python `mlx_lm.models.cache.RotatingKVCache._idx`. Used by the
    /// Gemma 4 MTP `rollback_speculative_cache` hook to compute
    /// `kv_len` for per-row tail zeroing of partial-accept verify passes.
    /// Equal to `self.offset` while the cache has not yet wrapped, and
    /// otherwise tracks the next physical write slot in the rotating buffer.
    pub fn buffer_write_idx(&self) -> i32 {
        self.idx
    }

    /// Return the scalar metadata needed to restore this rotating cache from
    /// copied K/V tensors.
    ///
    /// Used by: Gemma 4 exact-prefix model-owned snapshot prompt-cache reuse.
    pub fn snapshot_state(&self) -> RotatingKVCacheSnapshotState {
        RotatingKVCacheSnapshotState {
            max_size: self.max_size,
            buffer_size: self.buffer_size,
            offset: self.offset,
            speculative_ring_origin: self.speculative_ring_origin,
            start_position: self.start_position,
            idx: self.idx,
            step: self.step,
            mode: self.mode,
            turbo_seed: self.turbo_seed,
        }
    }

    /// Restore this cache from a snapshot's ring buffers and scalar metadata.
    ///
    /// The mode the ring stores ([`Self::stored_mode`]), not its label, says
    /// which buffers are expected (issue #3250). A ring that stores plain rows
    /// takes `keys` and `values`; that is every label but an aligned
    /// `Turbo4Asym`, since `Int8`, `Turbo4`, `Turbo4Delegated` and
    /// `Turbo3Asym` fall back to FP16 storage here. An aligned `Turbo4Asym`
    /// ring takes FP16 `keys` and the packed-V sidecars and no `values`. The
    /// label itself is kept as the snapshot recorded it.
    ///
    /// Everything is validated before anything is assigned, so an `Err`
    /// leaves the cache as it was.
    ///
    /// Used by: `models::kv_snapshot::restore_rotating` (the sliding-window
    /// layers of Gemma 3, AFMoE, Kolibri-1, Gemma 4 and Muse Glimmer).
    pub fn restore_snapshot_state(
        &mut self,
        state: RotatingKVCacheSnapshotState,
        mut buffers: RotatingKVCacheSnapshotBuffers,
    ) -> Result<(), String> {
        let stored = Self::stored_mode(state.max_size, state.mode);
        if state.mode == KVCacheMode::Turbo4Asym && stored != KVCacheMode::Turbo4Asym {
            return Err(format!(
                "RotatingKVCache::restore_snapshot_state: a Turbo4Asym ring cannot have a window of {}",
                state.max_size
            ));
        }
        if state.max_size <= 0 {
            return Err(format!(
                "RotatingKVCache::restore_snapshot_state requires positive max_size; got {}",
                state.max_size
            ));
        }
        if state.buffer_size < 0 {
            return Err(format!(
                "RotatingKVCache::restore_snapshot_state requires non-negative buffer_size; got {}",
                state.buffer_size
            ));
        }
        if state.offset < 0 || state.idx < 0 || state.start_position < 0 {
            return Err(format!(
                "RotatingKVCache::restore_snapshot_state requires non-negative offset/start/idx; got offset={}, start_position={}, idx={}",
                state.offset, state.start_position, state.idx
            ));
        }
        if let Some((origin, cursor)) = state.speculative_ring_origin
            && (origin < 0 || origin > state.offset || cursor < 0 || cursor >= state.max_size)
        {
            return Err("RotatingKVCache snapshot has an invalid speculative ring origin".into());
        }
        if state.buffer_size > 0
            && state.start_position.checked_add(state.idx) != Some(state.offset)
        {
            return Err("RotatingKVCache buffered snapshot has inconsistent logical bounds".into());
        }
        if state.step <= 0 {
            return Err(format!(
                "RotatingKVCache::restore_snapshot_state requires positive step; got {}",
                state.step
            ));
        }
        // `enable_speculative_buffer` refuses every label but FP16, so a
        // buffered ring under another label was not written by this cache.
        if state.mode != KVCacheMode::Fp16
            && (state.buffer_size != 0 || state.speculative_ring_origin.is_some())
        {
            return Err(format!(
                "RotatingKVCache snapshot of a {:?} ring carries speculative buffer state",
                state.mode
            ));
        }

        let physical_len = snapshot_parts::check_ring_layout(
            stored,
            buffers.keys.as_deref(),
            buffers.values.as_deref(),
            [
                buffers.v_packed.as_deref(),
                buffers.v_norms.as_deref(),
                buffers.v_rescale.as_deref(),
            ],
        )?;
        // The write position has to land inside the buffer it is being
        // restored against, and that is the whole of the constraint. It is
        // deliberately not `idx <= max_size`: `update_concat` stores more
        // than the window after a prefill longer than it and pins `idx` to
        // the stored length, so a snapshot captured between that prefill
        // and the next single-token step legitimately carries
        // `idx == physical_len > max_size` (#1335). Rejecting that shape
        // sent every over-window first turn down a cold prefill. The
        // physical bound still catches a genuinely corrupt idx, and it is
        // the tighter check while the buffer is still growing towards
        // `max_size`.
        if let Some(physical_len) = physical_len
            && state.idx > physical_len
        {
            return Err(format!(
                "RotatingKVCache::restore_snapshot_state idx {} exceeds physical length {}",
                state.idx, physical_len
            ));
        }

        if state.buffer_size > 0 && state.speculative_ring_origin.is_none() {
            return Err("RotatingKVCache buffered snapshot lacks its reference ring origin".into());
        }
        self.clear_decode_undo();
        self.keys = buffers.keys.take();
        self.values = buffers.values.take();
        self.max_size = state.max_size;
        self.buffer_size = state.buffer_size;
        self.speculative_ring_origin = state.speculative_ring_origin;
        self.offset = state.offset;
        self.start_position = state.start_position;
        self.idx = state.idx;
        self.step = state.step;
        self.mode = state.mode;
        self.install_snapshot_sidecars(&mut buffers, state.turbo_seed);
        self.turbo_seed = state.turbo_seed;
        // The restored buffers are shared with the snapshot, so they are not
        // rows this cache's own last write produced.
        self.inplace_marker = None;
        Ok(())
    }

    /// Trim the last `n` entries from the rotating cache by rewinding the
    /// monotonic offset and the buffer write index.
    ///
    /// Mirrors Python `mlx_lm.models.cache.RotatingKVCache.trim`
    /// (`n = min(self.offset, n); self.offset -= n; self._idx -= n`). The
    /// stored buffer is intentionally not re-sliced: subsequent
    /// `update_and_fetch` calls overwrite the trimmed window in place at the
    /// rewound `idx`, exactly matching the rotating-cache semantics in
    /// upstream mlx-lm. The fetched `[..., :self.offset, :]` view returned
    /// by the next update reflects only the live region.
    ///
    /// The function is bit-identical to Python's helper for non-wrapped
    /// caches (the typical Gemma 4 MTP rollback case, where `n` is
    /// `block_size - accepted - 1`, far below the sliding window's
    /// `max_size`).
    ///
    /// Used by: Gemma 4 MTP `rollback_speculative_cache`.
    /// Whether this cache currently supports trimming.
    ///
    /// Mirrors upstream mlx-lm `RotatingKVCache.is_trimmable`, which gates on
    /// the ring still being linear. Unlike [`KVCache::is_trimmable`] (always
    /// `true`), a rotating cache that has wrapped has genuinely lost the
    /// tokens a trim would need to expose, so the answer is state-dependent.
    ///
    /// Used by: `can_trim_prompt_cache`-style validation, and the Gemma 4
    /// partial snapshot restore (issue #1145).
    pub fn is_trimmable(&self) -> bool {
        self.snapshot_state().is_unwrapped()
    }

    pub fn trim(&mut self, n: i32) -> i32 {
        // A plain trim does not restore overwritten rows, so the logged
        // writes stop describing the cache (use `rewind_decode_writes`).
        self.clear_decode_undo();
        self.trim_cursors(n)
    }

    /// Cursor rewind shared by [`Self::trim`] and
    /// [`Self::rewind_decode_writes`]; leaves the undo log alone.
    fn trim_cursors(&mut self, n: i32) -> i32 {
        let n = if self.buffer_size > 0 {
            n.min(self.idx).min(self.offset)
        } else {
            n.min(self.offset)
        };
        if n <= 0 {
            return 0;
        }
        self.offset -= n;
        self.idx -= n;
        // Truncating an unwrapped prompt snapshot can move before the
        // original anchor; re-anchor without changing the derived cursor.
        if self
            .speculative_ring_origin
            .is_some_and(|(origin, _)| origin > self.offset)
        {
            self.speculative_ring_origin = self
                .speculative_ring_cursor()
                .map(|cursor| (self.offset, cursor));
        }
        n
    }

    /// Keep only the tail slots named by `kept`, compacting them to the front
    /// of the tail region.
    ///
    /// The rotating counterpart of [`KVCache::gather_within_tail`], and what a
    /// draft tree needs from Gemma 4: its sliding-window layers hold this
    /// cache, and [`Self::trim`] cannot serve a scattered accept set because
    /// it moves no data at all, it only rewinds `offset` and `idx` and lets
    /// the next append overwrite. A tail that has to be compacted has to be
    /// written (issue #1204).
    ///
    /// Requires the ring to still be linear ([`Self::is_trimmable`]). That is
    /// the precondition the speculative rollback path already runs under:
    /// `enable_speculative_buffer` exists so the verify block append plus its
    /// rollback stay inside the unwrapped region. Once the ring has wrapped,
    /// physical slot order is not logical order, the tail is not contiguous,
    /// and a selection expressed as tail offsets does not mean what it says.
    ///
    /// `start_position` is untouched, because compacting a tail does not move
    /// slot `0`.
    pub fn gather_within_tail(&mut self, tail_len: i32, kept: &[i32]) -> Result<(), String> {
        const WHO: &str = "RotatingKVCache::gather_within_tail";
        self.clear_decode_undo();
        if !self.tail_is_in_logical_order() {
            return Err(format!(
                "{WHO}: the ring has wrapped, so the tail is not contiguous and a selection \
                 expressed as tail offsets cannot be compacted in place"
            ));
        }
        if self.mode == KVCacheMode::Turbo4Delegated {
            return Err(format!(
                "{WHO}: Turbo4Delegated splits V across packed cold storage and a hot ring, and \
                 rebuilding cold_offset for a selection spanning both is not implemented"
            ));
        }
        KVCache::validate_tail_selection(WHO, tail_len, kept, self.idx)?;
        if KVCache::is_identity_selection(tail_len, kept) {
            return Ok(());
        }

        let tail_end = self.idx;
        let tail_start = tail_end - tail_len;
        let kept_len = kept.len() as i32;
        let index = ffi::from_slice_i32(kept, &[kept_len]);
        let compact = |arr: &UniquePtr<MlxArray>| -> UniquePtr<MlxArray> {
            KVCache::compact_tail_in_place(arr, &index, tail_start, tail_end, kept_len)
        };
        self.keys = self.keys.as_ref().map(&compact);
        self.values = self.values.as_ref().map(&compact);
        self.key_scales = self.key_scales.as_ref().map(&compact);
        self.val_scales = self.val_scales.as_ref().map(&compact);
        self.v_packed = self.v_packed.as_ref().map(&compact);
        self.v_norms = self.v_norms.as_ref().map(&compact);
        self.v_rescale = self.v_rescale.as_ref().map(&compact);

        let dropped = tail_len - kept_len;
        self.offset -= dropped;
        self.idx -= dropped;
        Ok(())
    }

    /// Whether the last `n` physical slots are the last `n` logical tokens, in
    /// order, for any `n` within the live window.
    ///
    /// Two regimes qualify, for different reasons. Buffered speculative mode
    /// (`buffer_size > 0`) compacts from the front rather than wrapping, so
    /// slot order is logical order by construction and `idx` is the live
    /// length. Without the buffer the ring wraps in place, and only an
    /// unwrapped one qualifies.
    ///
    /// [`Self::is_trimmable`] is **not** the right question here, despite
    /// looking like it. It excludes buffered mode outright, deliberately, for
    /// a snapshot-restore reason that has nothing to do with whether a tail is
    /// contiguous. Gating on it refuses every MTP round, because
    /// `enable_speculative_buffer` is what puts the cache in buffered mode in
    /// the first place, and tree drafting runs in exactly that regime
    /// (issue #1204).
    pub fn tail_is_in_logical_order(&self) -> bool {
        self.buffer_size > 0 || self.is_trimmable()
    }

    /// Whether [`Self::gather_within_tail`] can serve this cache **right now**.
    ///
    /// State-dependent, and that is the property a caller has to respect: a
    /// tree rollback available this round can be unavailable the next one, as
    /// soon as an unbuffered ring wraps. Ask before appending a verify block,
    /// not after. A refusal once the block is on the cache leaves a state only
    /// a tree-aware rollback could undo (issue #1204).
    pub fn can_gather_within_tail(&self) -> bool {
        self.tail_is_in_logical_order() && self.mode != KVCacheMode::Turbo4Delegated
    }
}

impl Default for RotatingKVCache {
    fn default() -> Self {
        Self::new(4096)
    }
}

/// Chunked KV Cache for Llama 4's iGQA (Interleaved GQA) attention.
///
/// Maintains a sliding window cache that trims from the front when exceeding
/// `chunk_size`, while still tracking the global start position for mask logic.
pub struct ChunkedKVCache {
    pub keys: Option<UniquePtr<MlxArray>>,
    pub values: Option<UniquePtr<MlxArray>>,
    pub chunk_size: i32,
    pub offset: i32,
    pub start_position: i32,
    step: i32,
}

impl ChunkedKVCache {
    /// Create a new chunked KV cache with specified chunk size
    pub fn new(chunk_size: i32) -> Self {
        Self {
            keys: None,
            values: None,
            chunk_size,
            offset: 0,
            start_position: 0,
            step: 256,
        }
    }

    /// Check if cache is empty
    pub fn is_empty(&self) -> bool {
        self.keys.is_none()
    }

    /// Get the global offset (total tokens processed)
    pub fn get_offset(&self) -> i32 {
        self.offset
    }

    /// Get the start position (where visible window begins)
    pub fn get_start_position(&self) -> i32 {
        self.start_position
    }

    /// Trim the front of the cache if it exceeds chunk_size.
    ///
    /// This should be called before processing each layer.
    pub fn maybe_trim_front(&mut self) {
        if let Some(ref keys) = self.keys {
            let shape = ffi::array_shape(keys);
            let seq_len = (self.offset - self.start_position).min(shape[2]);

            if seq_len > self.chunk_size {
                let trim_amount = seq_len - self.chunk_size;
                self.start_position += trim_amount;

                let k_shape = ffi::array_shape(self.keys.as_ref().unwrap());
                let v_shape = ffi::array_shape(self.values.as_ref().unwrap());

                self.keys = Some(ffi::slice(
                    self.keys.as_ref().unwrap(),
                    &[0, 0, trim_amount, 0],
                    &[k_shape[0], k_shape[1], seq_len, k_shape[3]],
                ));
                self.values = Some(ffi::slice(
                    self.values.as_ref().unwrap(),
                    &[0, 0, trim_amount, 0],
                    &[v_shape[0], v_shape[1], seq_len, v_shape[3]],
                ));
            }
        }
    }

    /// Update cache with new key/value and return the visible portion
    pub fn update_and_fetch(
        &mut self,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let new_shape = ffi::array_shape(&new_keys);
        let new_seq_len = new_shape[2];
        let prev = self.offset - self.start_position;

        if self.keys.is_none() || (prev + new_seq_len) > self.get_buffer_size() {
            let b = new_shape[0];
            let n_kv_heads = new_shape[1];
            let k_head_dim = new_shape[3];
            let v_shape = ffi::array_shape(&new_values);
            let v_head_dim = v_shape[3];

            let n_steps = (self.step + new_seq_len - 1) / self.step;
            let new_buffer_size = n_steps * self.step;

            let new_k = ffi::zeros(
                &[b, n_kv_heads, new_buffer_size, k_head_dim],
                ffi::array_dtype(&new_keys),
            );
            let new_v = ffi::zeros(
                &[b, n_kv_heads, new_buffer_size, v_head_dim],
                ffi::array_dtype(&new_values),
            );

            if self.keys.is_some() {
                if prev % self.step != 0 {
                    let k_shape = ffi::array_shape(self.keys.as_ref().unwrap());
                    let v_shape = ffi::array_shape(self.values.as_ref().unwrap());
                    self.keys = Some(ffi::slice(
                        self.keys.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[k_shape[0], k_shape[1], prev, k_shape[3]],
                    ));
                    self.values = Some(ffi::slice(
                        self.values.as_ref().unwrap(),
                        &[0, 0, 0, 0],
                        &[v_shape[0], v_shape[1], prev, v_shape[3]],
                    ));
                }
                self.keys = Some(concatenate(self.keys.as_ref().unwrap(), &new_k, 2));
                self.values = Some(concatenate(self.values.as_ref().unwrap(), &new_v, 2));
            } else {
                self.keys = Some(new_k);
                self.values = Some(new_v);
            }
        }

        self.offset += new_seq_len;
        let end = self.offset - self.start_position;

        let k_shape = ffi::array_shape(self.keys.as_ref().unwrap());
        let v_shape = ffi::array_shape(self.values.as_ref().unwrap());

        if prev > 0 {
            let k_before = ffi::slice(
                self.keys.as_ref().unwrap(),
                &[0, 0, 0, 0],
                &[k_shape[0], k_shape[1], prev, k_shape[3]],
            );
            let v_before = ffi::slice(
                self.values.as_ref().unwrap(),
                &[0, 0, 0, 0],
                &[v_shape[0], v_shape[1], prev, v_shape[3]],
            );

            if end < k_shape[2] {
                let k_after = ffi::slice(
                    self.keys.as_ref().unwrap(),
                    &[0, 0, end, 0],
                    &[k_shape[0], k_shape[1], k_shape[2], k_shape[3]],
                );
                let v_after = ffi::slice(
                    self.values.as_ref().unwrap(),
                    &[0, 0, end, 0],
                    &[v_shape[0], v_shape[1], v_shape[2], v_shape[3]],
                );
                self.keys = Some(concatenate(
                    &concatenate(&k_before, &new_keys, 2),
                    &k_after,
                    2,
                ));
                self.values = Some(concatenate(
                    &concatenate(&v_before, &new_values, 2),
                    &v_after,
                    2,
                ));
            } else {
                self.keys = Some(concatenate(&k_before, &new_keys, 2));
                self.values = Some(concatenate(&v_before, &new_values, 2));
            }
        } else if end < k_shape[2] {
            let k_after = ffi::slice(
                self.keys.as_ref().unwrap(),
                &[0, 0, end, 0],
                &[k_shape[0], k_shape[1], k_shape[2], k_shape[3]],
            );
            let v_after = ffi::slice(
                self.values.as_ref().unwrap(),
                &[0, 0, end, 0],
                &[v_shape[0], v_shape[1], v_shape[2], v_shape[3]],
            );
            self.keys = Some(concatenate(&new_keys, &k_after, 2));
            self.values = Some(concatenate(&new_values, &v_after, 2));
        } else {
            self.keys = Some(ffi::contiguous(&new_keys, false));
            self.values = Some(ffi::contiguous(&new_values, false));
        }

        (
            ffi::slice(
                self.keys.as_ref().unwrap(),
                &[0, 0, 0, 0],
                &[k_shape[0], k_shape[1], end, k_shape[3]],
            ),
            ffi::slice(
                self.values.as_ref().unwrap(),
                &[0, 0, 0, 0],
                &[v_shape[0], v_shape[1], end, v_shape[3]],
            ),
        )
    }

    fn get_buffer_size(&self) -> i32 {
        if let Some(ref keys) = self.keys {
            let shape = ffi::array_shape(keys);
            shape[2]
        } else {
            0
        }
    }
}

/// Structure-of-arrays metadata for batched decode position handling.
///
/// This keeps per-sequence offsets, query lengths, visible KV lengths, and
/// window sizes in a kernel-friendly representation instead of relying on
/// scalar `cache.offset` assumptions inside batched model code.
///
/// # Invariant
///
/// All four `Vec<i32>` fields **must** have the same length, equal to the
/// active batch size. This holds even when the batch is uniform (e.g. every
/// sequence has the same offset) — there is no scalar fast-path that
/// collapses the per-row state to a single value. This invariant exists for
/// two reasons:
///
/// 1. Downstream kernel and graph code (paged decode, fused RoPE, padded
///    SDPA) indexes per batch row directly. A scalar fallback would break
///    those callers silently.
/// 2. It mirrors the upstream `mlx-vlm` PR #1110 fix pattern (in this repo) for `BatchTurboQuantKVCache`. There, an "init-time scalar
///    fast-path when all `left_padding` entries are equal" caused
///    `extend()` and `filter()` to crash later when the batch composition
///    changed mid-decode and the still-scalar `offset` was passed to
///    `mx.concatenate`. Rust's static typing prevents the literal Python
///    crash, but the *semantic* hazard — code that assumes uniform batches
///    and silently degrades when composition changes — is what the
///    `extend` / `filter` / `assert_consistent` helpers below guard
///    against.
///
/// Use [`assert_consistent`](Self::assert_consistent) at debug time when
/// constructing instances directly via the public fields to catch any
/// future regression that re-introduces a uniformity-collapsing
/// optimization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchedAttentionMetadata {
    pub rope_offsets: Vec<i32>,
    pub query_lens: Vec<i32>,
    pub kv_lens: Vec<i32>,
    pub window_sizes: Vec<i32>,
}

impl BatchedAttentionMetadata {
    /// Build heterogeneous per-sequence metadata from standard KV caches.
    ///
    /// Always emits per-row `Vec<i32>` arrays of length `caches.len()`,
    /// even when every cache has the same offset. See the struct-level docs
    /// for the rationale (upstream `mlx-vlm` PR #1110).
    pub fn from_kv_caches(
        caches: &[&mut KVCache],
        query_lens: &[i32],
        window_sizes: &[i32],
    ) -> Result<Self, String> {
        let batch = caches.len();
        if query_lens.len() != batch {
            return Err(format!(
                "expected {} query lengths for batched attention metadata, got {}",
                batch,
                query_lens.len()
            ));
        }
        if window_sizes.len() != batch {
            return Err(format!(
                "expected {} window sizes for batched attention metadata, got {}",
                batch,
                window_sizes.len()
            ));
        }

        let mut rope_offsets = Vec::with_capacity(batch);
        let mut kv_lens = Vec::with_capacity(batch);
        for (cache, &query_len) in caches.iter().zip(query_lens.iter()) {
            if query_len < 0 {
                return Err(format!(
                    "query length must be non-negative for batched attention metadata, got {query_len}"
                ));
            }
            // `rope_offsets` must stay on the monotonic position axis so the
            // newly-projected Q/K rows receive the same RoPE positions they
            // would have seen before any `--max-kv-size` trim. `kv_lens`,
            // however, describes the **visible** KV window passed to the
            // attention kernel. After `KVCache::trim_front` advances
            // `live_start`, the visible prefix is `live_len()` rather than the
            // monotonic offset. Keeping `kv_lens = offset + query_len` after a
            // trim would make paged/dense-compatible batched attention believe
            // the cache arrays are much longer than they actually are.
            let offset = cache.offset;
            let live_len = cache.live_len();
            rope_offsets.push(offset);
            kv_lens.push(live_len + query_len);
        }

        Ok(Self {
            rope_offsets,
            query_lens: query_lens.to_vec(),
            kv_lens,
            window_sizes: window_sizes.to_vec(),
        })
    }

    /// Build uniform metadata for full-attention batched decode/prefill paths.
    ///
    /// Despite the "uniform" name, this still produces full per-row
    /// `Vec<i32>` arrays of length `caches.len()`. The "uniform" refers
    /// only to the caller-supplied `query_len` and `window_size` being the
    /// same for every batch row; per-row offsets are still read from each
    /// cache. **Do not** add a scalar fast-path here — see the
    /// [`BatchedAttentionMetadata`] struct-level docs for
    /// why.
    pub fn uniform_kv_caches(
        caches: &[&mut KVCache],
        query_len: i32,
        window_size: i32,
    ) -> Result<Self, String> {
        let query_lens = vec![query_len; caches.len()];
        let window_sizes = vec![window_size; caches.len()];
        Self::from_kv_caches(caches, &query_lens, &window_sizes)
    }

    pub fn len(&self) -> usize {
        self.rope_offsets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rope_offsets.is_empty()
    }

    /// Verify the invariant that all per-row vectors have the same length.
    ///
    /// Returns `Ok(())` when the four `Vec<i32>` fields agree on a single
    /// batch size, and an error message identifying the mismatched lengths
    /// otherwise. The struct fields are public for kernel-friendly slice
    /// access, so any code path that constructs a metadata instance
    /// directly (rather than going through [`Self::from_kv_caches`] or
    /// [`Self::uniform_kv_caches`]) should call this method in debug
    /// builds.
    ///
    /// This mirrors the upstream `mlx-vlm` PR #1110 pattern of
    /// keeping per-row offset state shape-stable across batch grow / shrink
    /// transitions. See the struct-level docs for the full rationale.
    ///
    /// Used by: [`Self::extend`], [`Self::filter_in_place`], and any model
    /// code that constructs metadata via direct field assignment.
    pub fn assert_consistent(&self) -> Result<(), String> {
        let n = self.rope_offsets.len();
        if self.query_lens.len() != n {
            return Err(format!(
                "BatchedAttentionMetadata: query_lens length {} differs from rope_offsets length {n}",
                self.query_lens.len()
            ));
        }
        if self.kv_lens.len() != n {
            return Err(format!(
                "BatchedAttentionMetadata: kv_lens length {} differs from rope_offsets length {n}",
                self.kv_lens.len()
            ));
        }
        if self.window_sizes.len() != n {
            return Err(format!(
                "BatchedAttentionMetadata: window_sizes length {} differs from rope_offsets length {n}",
                self.window_sizes.len()
            ));
        }
        Ok(())
    }

    /// Extend the metadata with another batch's per-row state, preserving
    /// the per-row vector shape.
    ///
    /// This is the mlxcel analogue of upstream `mlx-vlm` PR #1110's
    /// `BatchTurboQuantKVCache.extend()`: when the batch
    /// scheduler grows the active batch by adopting one or more newly
    /// prefilled sequences, the resulting metadata must remain a per-row
    /// `Vec<i32>` even when both halves were uniform. The Python upstream
    /// crash mode — `mx.concatenate([scalar_int, mx_array])` — is
    /// statically impossible in Rust because the field type is already
    /// `Vec<i32>`, but this method centralises the merge so callers do not
    /// reach for ad-hoc `extend_from_slice` calls that could miss one of
    /// the four parallel vectors.
    ///
    /// Used by: future scheduler paths that compose two batches' attention
    /// metadata before a fused decode call. The current decode path
    /// rebuilds metadata from scratch on every step via
    /// [`Self::from_kv_caches`], which already preserves the invariant; this
    /// helper is provided as a stable seam for upcoming continuous-batching
    /// fusion work and as a regression target.
    pub fn extend(&mut self, other: &Self) -> Result<(), String> {
        self.assert_consistent()?;
        other.assert_consistent()?;
        self.rope_offsets.extend_from_slice(&other.rope_offsets);
        self.query_lens.extend_from_slice(&other.query_lens);
        self.kv_lens.extend_from_slice(&other.kv_lens);
        self.window_sizes.extend_from_slice(&other.window_sizes);
        Ok(())
    }

    /// Drop rows not in `indices`, preserving the per-row vector shape.
    ///
    /// The mlxcel analogue of upstream `mlx-vlm` PR #1110's
    /// `BatchTurboQuantKVCache.filter()`. Indexing is
    /// position-based: `indices[k] = i` means "row `i` of the current
    /// batch becomes row `k` of the filtered batch".
    ///
    /// Errors if any index is out of range or duplicated, or if the
    /// per-row vectors are not already consistent (the latter would mean
    /// somebody bypassed the public constructors and produced an
    /// inconsistent state).
    ///
    /// Used by: regression coverage for batch-shrink transitions
    /// not yet wired into the live decode path because the
    /// scheduler currently rebuilds metadata each step rather than
    /// filtering in place. Provided as a stable seam for upcoming
    /// continuous-batching fusion work.
    pub fn filter_in_place(&mut self, indices: &[usize]) -> Result<(), String> {
        self.assert_consistent()?;
        let n = self.rope_offsets.len();
        // Reject out-of-range and duplicate indices up front so the merge
        // cannot leave the four parallel vectors in inconsistent partial
        // states on error.
        let mut seen = vec![false; n];
        for &i in indices {
            if i >= n {
                return Err(format!(
                    "BatchedAttentionMetadata::filter_in_place: index {i} out of range for batch size {n}"
                ));
            }
            if seen[i] {
                return Err(format!(
                    "BatchedAttentionMetadata::filter_in_place: duplicate index {i}"
                ));
            }
            seen[i] = true;
        }

        let new_rope_offsets: Vec<i32> = indices.iter().map(|&i| self.rope_offsets[i]).collect();
        let new_query_lens: Vec<i32> = indices.iter().map(|&i| self.query_lens[i]).collect();
        let new_kv_lens: Vec<i32> = indices.iter().map(|&i| self.kv_lens[i]).collect();
        let new_window_sizes: Vec<i32> = indices.iter().map(|&i| self.window_sizes[i]).collect();

        self.rope_offsets = new_rope_offsets;
        self.query_lens = new_query_lens;
        self.kv_lens = new_kv_lens;
        self.window_sizes = new_window_sizes;
        Ok(())
    }
}

impl Default for ChunkedKVCache {
    fn default() -> Self {
        Self::new(8192)
    }
}

// --- Per-sequence cache isolation for continuous batching ---

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Unique identifier for a sequence in the batch.
///
/// Each active generation sequence receives a unique monotonically increasing
/// ID from the owning `CachePool`. The inner `u64` never wraps within any
/// reasonable server lifetime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SequenceId(u64);

impl SequenceId {
    /// Construct a `SequenceId` from a raw `u64` value.
    ///
    /// In production code, IDs are assigned by `CachePool::allocate`. This
    /// constructor is provided for tests, builders, and deserialization.
    pub fn from_raw(id: u64) -> Self {
        Self(id)
    }

    /// Return the raw numeric identifier.
    pub fn as_u64(self) -> u64 {
        self.0
    }
}

impl std::fmt::Display for SequenceId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "seq-{}", self.0)
    }
}

/// Tokens per block of a paged sliding sequence allocated without a paged
/// layout (issue #3256). Matches the server's paged decode block size so a
/// pool shared with paged decode keeps one layout.
pub const PAGED_SLIDING_BLOCK_SIZE: usize = 32;

/// Logical owner/backend for one sequence's runtime state.
///
/// Phase 0 keeps all backends represented through the existing `Vec<KVCache>`
/// surface so behavior stays unchanged while the control plane gains an
/// explicit seam for future paged and model-owned state backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceStateBackend {
    /// Standard per-layer external KV caches stored directly in the sequence.
    DenseKvCache,
    /// Paged block tables plus logical sequence metadata.
    PagedKvCache,
    /// Model-owned/internal state. The exposed `Vec<KVCache>` acts only as a
    /// compatibility placeholder for existing generation and scheduler paths.
    ModelOwned,
    /// Per-layer [`LayerState`] owned by the pool entry and handed to the
    /// model's forward (issue #3254, ADR 0010). The `Vec<KVCache>` is an
    /// empty placeholder, as for `ModelOwned`.
    SchedulerOwned,
}

impl SequenceStateBackend {
    /// Whether a family's per-token state lives outside the pool entry's
    /// `Vec<KVCache>`: inside the model (`ModelOwned`) or in the entry's
    /// [`LayerState`] vector (`SchedulerOwned`). Trimming or detaching that
    /// `KVCache` slice reaches nothing for such a family.
    pub const fn keeps_state_outside_kv_slice(self) -> bool {
        matches!(self, Self::ModelOwned | Self::SchedulerOwned)
    }
}

/// Backend/layout descriptor for allocating one sequence's runtime state.
///
/// Used by: `LanguageModel::sequence_state_layout()`, `CachePool::allocate()`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SequenceStateLayout {
    pub backend: SequenceStateBackend,
    pub num_layers: usize,
    pub paged_layout: Option<PagedKvLayout>,
}

impl SequenceStateLayout {
    /// Allocate per-layer dense external KV caches for this sequence.
    pub const fn dense_kv_cache(num_layers: usize) -> Self {
        Self {
            backend: SequenceStateBackend::DenseKvCache,
            num_layers,
            paged_layout: None,
        }
    }

    /// Allocate per-layer paged KV state for this sequence.
    pub fn paged_kv_cache(paged_layout: PagedKvLayout) -> Self {
        Self {
            backend: SequenceStateBackend::PagedKvCache,
            num_layers: paged_layout.num_layers,
            paged_layout: Some(paged_layout),
        }
    }

    /// Allocate model-owned/internal sequence state with placeholder KV slots.
    pub const fn model_owned(num_layers: usize) -> Self {
        Self {
            backend: SequenceStateBackend::ModelOwned,
            num_layers,
            paged_layout: None,
        }
    }

    /// Allocate per-layer [`LayerState`] owned by the pool entry, built from
    /// the model's [`crate::generate::LanguageModel::make_layer_state`].
    pub const fn scheduler_owned(num_layers: usize) -> Self {
        Self {
            backend: SequenceStateBackend::SchedulerOwned,
            num_layers,
            paged_layout: None,
        }
    }
}

/// One sequence's full set of layer caches.
///
/// Created by `CachePool::allocate` and tied to a single generation request.
/// The caller owns mutable access while the sequence is active and must call
/// `CachePool::release` when generation finishes.
pub struct SequenceCacheSet {
    /// Logical owner/backend for this sequence's state.
    pub backend: SequenceStateBackend,
    /// Per-layer KV caches (one entry per model layer).
    pub caches: Vec<KVCache>,
    /// Paged block-table state when `backend == PagedKvCache`.
    ///
    /// Wrapped in `Rc<RefCell<…>>` so a pool-backed sequence can share the
    /// SAME state handle with every per-layer [`KVCache`] (each cache's
    /// [`PagedBacking`] holds a cheap `Rc` clone). The pool-backed caches and
    /// this set therefore observe one authoritative block table. Dense and
    /// model-owned sequences leave this `None`. The interior mutability is only
    /// ever exercised at request boundaries (allocate / sync / release) and
    /// inside `update_and_fetch` during forward — never both at once — so the
    /// borrows stay non-overlapping (see the borrow-discipline notes on the
    /// `CachePool` paged methods).
    pub paged: Option<Rc<RefCell<PagedSequenceState>>>,
    /// Per-layer state of a scheduler-owned family (issue #3254), `None` for
    /// every other family. Present whatever `backend` says: under the paged
    /// decode override the entry is a `PagedKvCache` shadow for accounting
    /// while the real state lives here.
    layer_state: Option<Vec<LayerState>>,
    /// Unique identifier assigned by the pool.
    pub seq_id: SequenceId,
    /// Number of prompt tokens originally prefilled.
    pub prompt_len: usize,
    /// Current generation position (incremented during decode).
    pub current_offset: i32,
    /// Wall-clock time when this cache set was allocated.
    pub created_at: Instant,
    paged_layout: Option<PagedKvLayout>,
}

impl SequenceCacheSet {
    fn with_backend(
        seq_id: SequenceId,
        backend: SequenceStateBackend,
        caches: Vec<KVCache>,
        paged: Option<Rc<RefCell<PagedSequenceState>>>,
        paged_layout: Option<PagedKvLayout>,
    ) -> Self {
        Self {
            backend,
            caches,
            paged,
            layer_state: None,
            seq_id,
            prompt_len: 0,
            current_offset: 0,
            created_at: Instant::now(),
            paged_layout,
        }
    }

    /// Allocate a sequence state backed by standard external KV caches.
    pub fn dense_external(seq_id: SequenceId, caches: Vec<KVCache>) -> Self {
        Self::with_backend(
            seq_id,
            SequenceStateBackend::DenseKvCache,
            caches,
            None,
            None,
        )
    }

    /// Allocate a sequence state backed by paged block tables.
    pub fn paged(seq_id: SequenceId, paged_layout: PagedKvLayout) -> Self {
        let paged = PagedSequenceState::new(&paged_layout);
        Self::with_backend(
            seq_id,
            SequenceStateBackend::PagedKvCache,
            Vec::new(),
            Some(Rc::new(RefCell::new(paged))),
            Some(paged_layout),
        )
    }

    /// Allocate a sequence state for model-owned/internal caches.
    pub fn model_owned(seq_id: SequenceId) -> Self {
        Self::with_backend(
            seq_id,
            SequenceStateBackend::ModelOwned,
            Vec::new(),
            None,
            None,
        )
    }

    /// Attach the per-layer state of a scheduler-owned family.
    fn with_layer_state(mut self, layer_state: Option<Vec<LayerState>>) -> Self {
        self.layer_state = layer_state;
        self
    }

    /// The per-layer state of a scheduler-owned sequence, `None` for every
    /// other family.
    pub fn layer_state(&self) -> Option<&[LayerState]> {
        self.layer_state.as_deref()
    }

    /// Mutable per-layer state of a scheduler-owned sequence: what the
    /// model's forward and the prompt cache's restore write.
    pub fn layer_state_mut(&mut self) -> Option<&mut [LayerState]> {
        self.layer_state.as_deref_mut()
    }

    /// Replace the whole per-layer state (a snapshot restore builds a fresh
    /// vector and installs it only once every layer validated).
    ///
    /// # Errors
    ///
    /// The sequence is not scheduler-owned, or the layer count differs.
    pub fn install_layer_state(&mut self, layer_state: Vec<LayerState>) -> Result<(), String> {
        let Some(current) = self.layer_state.as_mut() else {
            return Err(format!(
                "sequence {} holds no scheduler-owned layer state",
                self.seq_id
            ));
        };
        if current.len() != layer_state.len() {
            return Err(format!(
                "sequence {}: {} layers of state cannot replace {}",
                self.seq_id,
                layer_state.len(),
                current.len()
            ));
        }
        *current = layer_state;
        Ok(())
    }

    /// Bytes held by a scheduler-owned sequence's per-layer state. Not part
    /// of [`Self::nbytes`], which keeps reporting what it reported while the
    /// same state lived inside the model.
    pub fn layer_state_nbytes(&self) -> usize {
        self.layer_state
            .as_deref()
            .map_or(0, |layers| layers.iter().map(LayerState::nbytes).sum())
    }

    /// Total memory footprint of all layer caches in bytes.
    pub fn nbytes(&self) -> usize {
        let dense_bytes: usize = self.caches.iter().map(|c| c.nbytes()).sum();
        let paged_bytes = self
            .paged
            .as_ref()
            .zip(self.paged_layout.as_ref())
            .map_or(0, |(state, layout)| state.borrow().used_bytes(layout));
        dense_bytes + paged_bytes
    }

    /// Borrow this sequence's paged block-table state for reading.
    ///
    /// Returns a [`Ref`] guard; the borrow must be released before any code
    /// path mutates the same state (e.g. `update_and_fetch` during forward or
    /// `CachePool::sync_paged_state_with_*`). `None` for dense / model-owned
    /// sequences.
    pub fn paged_state(&self) -> Option<Ref<'_, PagedSequenceState>> {
        self.paged.as_ref().map(|rc| rc.borrow())
    }

    /// Mutably borrow this sequence's paged block-table state.
    ///
    /// Returns a [`RefMut`] guard. See [`Self::paged_state`] for the borrow
    /// discipline; never hold this across a call that re-borrows the same
    /// state.
    pub fn paged_state_mut(&mut self) -> Option<RefMut<'_, PagedSequenceState>> {
        self.paged.as_ref().map(|rc| rc.borrow_mut())
    }

    pub fn paged_stats(&self) -> Option<PagedCacheStats> {
        self.paged
            .as_ref()
            .zip(self.paged_layout.as_ref())
            .map(|(state, layout)| {
                let state = state.borrow();
                PagedCacheStats {
                    allocated_blocks: state.reserved_blocks(),
                    live_blocks: state.reserved_blocks(),
                    free_blocks: 0,
                    bytes_reserved: state.reserved_bytes(layout),
                    bytes_in_use: state.used_bytes(layout),
                    ..PagedCacheStats::default()
                }
            })
    }

    pub fn paged_layout(&self) -> Option<&PagedKvLayout> {
        self.paged_layout.as_ref()
    }
}

/// Pool that allocates and recycles per-sequence cache sets.
///
/// Designed for use by a continuous-batching scheduler. The pool assigns
/// monotonically increasing `SequenceId` values and enforces a hard upper
/// bound on concurrent active sequences.
///
/// Thread safety: `CachePool` itself is **not** `Sync`; callers in async
/// server code should wrap it in an appropriate lock (`Mutex` or `RwLock`).
pub struct CachePool {
    next_id: AtomicU64,
    active: HashMap<SequenceId, SequenceCacheSet>,
    max_sequences: usize,
    /// Shared paged block pool, lazily created on first paged allocation.
    ///
    /// Wrapped in `Rc<RefCell<…>>` so pool-backed [`KVCache`]s can hold a cheap
    /// `Rc` clone and write/read the pool transparently from inside
    /// `update_and_fetch` during forward, while the scheduler borrows the same
    /// pool at request boundaries. The two never nest: the per-request pool
    /// borrows here all drop before the model forward runs, and the forward's
    /// `update_and_fetch` borrows drop before control returns to the scheduler.
    paged_pool: Option<Rc<RefCell<PagedBlockPool>>>,
    /// Detached cache sets parked inside the pool during cross-request
    /// handoffs. See [`detach`] for the full design.
    detached: detach::DetachedMap,
    /// Paged block budget remembered across lazy pool creation. The pool is
    /// built on the first paged allocation, which may happen after the
    /// scheduler sets the budget, so the value is stored here and applied in
    /// [`CachePool::ensure_paged_pool`] when the pool is born (and immediately
    /// to a live pool in [`CachePool::set_paged_block_budget`]). `None` =
    /// unbounded (the default).
    paged_block_budget: Option<usize>,
    /// Paged slab size (physical block rows per pool slab tensor) remembered
    /// across lazy pool creation, exactly like [`Self::paged_block_budget`].
    /// `None` leaves [`PagedBlockPool`] on its default, which is the pre-#899
    /// behaviour. The scheduler sets it when decode storage is paged, so the
    /// fused decode kernels can serve a layer whose rows all live in one slab.
    paged_slab_blocks: Option<usize>,
    /// Per-layer slab sizes from the startup memory plan (issue #3664). Wins
    /// over [`Self::paged_slab_blocks`] when set; applied at pool creation the
    /// same way.
    paged_layer_slab_blocks: Option<Vec<usize>>,
    /// Byte budget of the planned slabs (issue #4314), applied at pool
    /// creation the same way.
    paged_slab_budget: Option<PagedSlabBudget>,
    /// Full-size sliding-window retention (`--swa-full`, issue #3257)
    /// remembered across lazy pool creation.
    swa_full: bool,
    /// Paged pool K/V storage dtype and per-layer scales (issue #3666),
    /// remembered across lazy pool creation like the slab size.
    paged_kv_dtype: PagedKvDtype,
    paged_kv_scales: Option<Vec<PagedKvScale>>,
}

impl CachePool {
    /// Create a new pool allowing up to `max_sequences` concurrent cache sets.
    pub fn new(max_sequences: usize) -> Self {
        Self {
            next_id: AtomicU64::new(0),
            active: HashMap::new(),
            max_sequences,
            paged_pool: None,
            detached: HashMap::new(),
            paged_block_budget: None,
            paged_slab_blocks: None,
            paged_layer_slab_blocks: None,
            paged_slab_budget: None,
            swa_full: false,
            paged_kv_dtype: PagedKvDtype::Native,
            paged_kv_scales: None,
        }
    }

    /// Allocate a fresh cache set for a new sequence.
    ///
    /// For batching models, calls `model.make_caches()` to build per-layer
    /// caches and enforces the `max_sequences` capacity limit.
    ///
    /// For non-batching models (internal RefCell/SSM caches), allocates a
    /// lightweight placeholder entry with dummy caches — without calling
    /// `make_caches()` — so that requests can be queued while another
    /// sequence is still generating.  The scheduler resets the model's
    /// internal caches at prefill time, not at enqueue time.
    pub fn allocate(
        &mut self,
        model: &dyn crate::generate::LanguageModel,
    ) -> Result<SequenceId, String> {
        self.allocate_with_layout(model, None)
    }

    /// Allocate a fresh cache set using either the model default layout or an
    /// explicit server-side override.
    pub fn allocate_with_layout(
        &mut self,
        model: &dyn crate::generate::LanguageModel,
        layout_override: Option<SequenceStateLayout>,
    ) -> Result<SequenceId, String> {
        let layout = layout_override.unwrap_or_else(|| model.sequence_state_layout());
        if layout.backend == SequenceStateBackend::DenseKvCache
            && self.active.len() >= self.max_sequences
        {
            return Err(format!(
                "CachePool: max capacity ({}) reached, cannot allocate new sequence",
                self.max_sequences
            ));
        }

        // A scheduler-owned family's state is built from the model's own
        // table whatever backend the entry is allocated on: under the paged
        // decode override the entry is a `PagedKvCache` shadow for
        // accounting, and the real state is still this vector (issue #3254).
        let natural_backend = model.sequence_state_layout().backend;
        if natural_backend == SequenceStateBackend::SchedulerOwned
            && model.supports_paged_sliding_state()
            && let Some(kinds) = model.layer_state_kinds()
            && kinds
                .iter()
                .any(|kind| matches!(kind, LayerStateKind::Sliding { .. }))
        {
            return self.allocate_paged_sliding(&kinds, Some(layout));
        }
        let layer_state = if natural_backend == SequenceStateBackend::SchedulerOwned {
            Some(model.make_layer_state().ok_or_else(|| {
                "CachePool: the model reports a scheduler-owned layout but builds no layer state"
                    .to_string()
            })?)
        } else if layout.backend == SequenceStateBackend::SchedulerOwned {
            return Err(
                "CachePool: a scheduler-owned layout needs a model that reports layer_state_kinds()"
                    .to_string(),
            );
        } else {
            None
        };

        let id = SequenceId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let entry = match layout.backend {
            SequenceStateBackend::DenseKvCache => {
                SequenceCacheSet::dense_external(id, model.make_caches())
            }
            SequenceStateBackend::PagedKvCache => {
                let paged_layout = layout.paged_layout.ok_or_else(|| {
                    "CachePool: paged backend requires a paged layout".to_string()
                })?;
                self.ensure_paged_pool(&paged_layout)?;
                let state_rc = Rc::new(RefCell::new(PagedSequenceState::new(&paged_layout)));

                // Build the per-layer caches. Pool-backed caches are wired only
                // when BOTH hold:
                //
                //  * the model's NATURAL backend is the dense external KVCache
                //    slice (`supports_batching()` transformers — qwen3 / llama3).
                //    These actually read/write the caches handed to `forward`, so
                //    pool-backing routes their `update_and_fetch` straight into
                //    the shared `PagedBlockPool` (`write_prefill` + `gather_visible`).
                //    Model-owned families (llama4 / gemma4) ignore the caller's
                //    slice and drive their own `ModelOwnedSequenceState`, and
                //    scheduler-owned ones (gemma3 / qwen3_5) run on the entry's
                //    layer state;
                //    the scheduler still routes them through the paged backend for
                //    shadow block-table accounting (`sync_paged_state_with_lengths`),
                //    so their placeholders stay dense — byte-identical to before.
                //    Paged-natural test stubs likewise keep dense placeholders.
                //
                //  * the paged layout is Fp16. The pool-backed `update_and_fetch`
                //    intercept stores raw Fp16 K/V (the #152-validated path);
                //    Turbo4 paged layouts carry their own `cache_mode` and keep
                //    the existing dense quantized path untouched.
                let pool_backed = natural_backend == SequenceStateBackend::DenseKvCache
                    && paged_layout.cache_mode == KVCacheMode::Fp16;
                let caches = if pool_backed {
                    let pool_rc = self
                        .paged_pool
                        .as_ref()
                        .expect("paged pool exists after ensure_paged_pool")
                        .clone();
                    (0..paged_layout.num_layers)
                        .map(|layer_idx| {
                            KVCache::new_paged(pool_rc.clone(), state_rc.clone(), layer_idx)
                        })
                        .collect()
                } else {
                    model.make_caches()
                };

                SequenceCacheSet::with_backend(
                    id,
                    SequenceStateBackend::PagedKvCache,
                    caches,
                    Some(state_rc),
                    Some(paged_layout),
                )
            }
            SequenceStateBackend::ModelOwned => SequenceCacheSet::model_owned(id),
            SequenceStateBackend::SchedulerOwned => SequenceCacheSet::with_backend(
                id,
                SequenceStateBackend::SchedulerOwned,
                Vec::new(),
                None,
                None,
            ),
        };
        self.active.insert(id, entry.with_layer_state(layer_state));
        Ok(id)
    }

    /// Allocate a scheduler-owned sequence whose layers live in the shared
    /// paged pool (issue #3256): one backend for the whole sequence, full
    /// layers pool-backed and sliding layers window-bounded.
    ///
    /// The layout is the override's when it is an FP16 paged layout for this
    /// model, else the live pool's, else a uniform one with
    /// [`PAGED_SLIDING_BLOCK_SIZE`]-token blocks.
    fn allocate_paged_sliding(
        &mut self,
        kinds: &[LayerStateKind],
        layout_override: Option<SequenceStateLayout>,
    ) -> Result<SequenceId, String> {
        let num_layers = kinds.len();
        let fits = |layout: &PagedKvLayout| {
            layout.cache_mode == KVCacheMode::Fp16 && layout.num_layers == num_layers
        };
        let paged_layout = match layout_override
            .and_then(|layout| layout.paged_layout)
            .filter(|layout| fits(layout))
        {
            Some(layout) => layout,
            None => match self.paged_pool.as_ref() {
                Some(pool) if fits(pool.borrow().layout()) => pool.borrow().layout().clone(),
                _ => PagedKvLayout::uniform(
                    num_layers,
                    PAGED_SLIDING_BLOCK_SIZE,
                    PAGED_SLIDING_BLOCK_SIZE,
                )?,
            },
        };
        self.ensure_paged_pool(&paged_layout)?;
        let pool_rc = self
            .paged_pool
            .as_ref()
            .expect("paged pool exists after ensure_paged_pool")
            .clone();
        let mut sequence = PagedSequenceState::new(&paged_layout);
        for (layer, kind) in sequence.layers.iter_mut().zip(kinds) {
            if let LayerStateKind::Sliding { window } = *kind {
                *layer = PagedLayerState::sliding(window.max(1) as usize);
            }
        }
        let state_rc = Rc::new(RefCell::new(sequence));
        let layer_state = LayerState::pool_backed(kinds, &pool_rc, &state_rc)?;
        let id = SequenceId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let entry = SequenceCacheSet::with_backend(
            id,
            SequenceStateBackend::PagedKvCache,
            Vec::new(),
            Some(state_rc),
            Some(paged_layout),
        )
        .with_layer_state(Some(layer_state));
        self.active.insert(id, entry);
        Ok(id)
    }

    /// Return an immutable reference to the full `SequenceCacheSet` for the
    /// given sequence, or `None` if the ID is not active.
    pub fn get(&self, id: SequenceId) -> Option<&SequenceCacheSet> {
        self.active.get(&id)
    }

    /// Return a mutable reference to the full `SequenceCacheSet` for the
    /// given sequence, or `None` if the ID is not active.
    pub fn get_mut(&mut self, id: SequenceId) -> Option<&mut SequenceCacheSet> {
        self.active.get_mut(&id)
    }

    pub fn get_paged_state(&self, id: SequenceId) -> Option<Ref<'_, PagedSequenceState>> {
        self.active.get(&id)?.paged_state()
    }

    pub fn get_paged_state_mut(
        &mut self,
        id: SequenceId,
    ) -> Option<RefMut<'_, PagedSequenceState>> {
        self.active.get_mut(&id)?.paged_state_mut()
    }

    /// Return a mutable slice of the per-layer KV caches for direct use
    /// in `model.forward()`, or `None` if the ID is not active.
    pub fn get_caches_mut(&mut self, id: SequenceId) -> Option<&mut [KVCache]> {
        self.active.get_mut(&id).map(|s| s.caches.as_mut_slice())
    }

    /// The per-layer state of a scheduler-owned sequence, `None` when the id
    /// is not active or the family is not scheduler-owned.
    pub fn layer_state(&self, id: SequenceId) -> Option<&[LayerState]> {
        self.active.get(&id)?.layer_state()
    }

    /// Mutable per-layer state of a scheduler-owned sequence.
    pub fn layer_state_mut(&mut self, id: SequenceId) -> Option<&mut [LayerState]> {
        self.active.get_mut(&id)?.layer_state_mut()
    }

    /// Per-layer state slices for several scheduler-owned sequences in one
    /// call, the [`Self::get_batch_caches_mut`] of scheduler-owned state.
    ///
    /// # Errors
    ///
    /// A duplicate id, an inactive id, or a sequence with no layer state.
    pub fn batch_layer_state_mut<'a>(
        &'a mut self,
        ids: &[SequenceId],
    ) -> Result<Vec<&'a mut [LayerState]>, String> {
        // Reject aliases before collecting raw pointers, for the same reason
        // as `get_batch_caches_mut`.
        let mut unique = HashSet::with_capacity(ids.len());
        for &id in ids {
            if !unique.insert(id) {
                return Err(format!(
                    "CachePool: duplicate sequence {id} in layer-state batch"
                ));
            }
        }

        let mut state_ptrs: Vec<(*mut LayerState, usize)> = Vec::with_capacity(ids.len());
        for &id in ids {
            let layers = self
                .active
                .get_mut(&id)
                .ok_or_else(|| format!("CachePool: sequence {id} not found"))?
                .layer_state_mut()
                .ok_or_else(|| format!("CachePool: sequence {id} holds no layer state"))?;
            state_ptrs.push((layers.as_mut_ptr(), layers.len()));
        }

        // SAFETY: each `SequenceId` maps to a distinct `SequenceCacheSet`, and
        // each set owns its own `Vec<LayerState>` allocation, so the slices
        // are disjoint; duplicates were rejected above. The slices are tied
        // to the lifetime of `&mut self`, and `self.active` is not mutated
        // between pointer extraction and slice reconstruction.
        Ok(state_ptrs
            .iter()
            .map(|&(ptr, len)| unsafe { std::slice::from_raw_parts_mut(ptr, len) })
            .collect())
    }

    /// Mirror a scheduler-owned sequence's visible lengths into the paged
    /// shadow state. A no-op for every other sequence and for a pool with no
    /// paged shadow.
    pub fn sync_paged_state_with_layer_state(&mut self, id: SequenceId) -> Result<(), String> {
        // A paged sliding sequence's layers write the block table themselves
        // (issue #3256); there is no shadow to mirror.
        if self
            .layer_state(id)
            .is_some_and(|layers| layers.iter().any(LayerState::is_pool_backed))
        {
            return Ok(());
        }
        let Some(visible_lens) = self.layer_state(id).map(|layers| {
            layers
                .iter()
                .map(LayerState::visible_len)
                .collect::<Vec<_>>()
        }) else {
            return Ok(());
        };
        self.sync_paged_state_with_lengths(id, &visible_lens)
    }

    /// Return cache slices for multiple active sequences in one call.
    ///
    /// This centralizes the aliasing/unsafe boundary so scheduler code does
    /// not need to reconstruct `&mut [KVCache]` slices from raw pointers.
    pub fn get_batch_caches_mut<'a>(
        &'a mut self,
        ids: &[SequenceId],
    ) -> Result<Vec<&'a mut [KVCache]>, String> {
        // Reject aliases before collecting raw pointers. Reconstructing two
        // mutable slices for the same cache allocation would violate Rust's
        // aliasing contract even if the caller never used both slices.
        let mut unique = HashSet::with_capacity(ids.len());
        for &id in ids {
            if !unique.insert(id) {
                return Err(format!("CachePool: duplicate sequence {id} in cache batch"));
            }
        }

        let mut cache_ptrs: Vec<(*mut KVCache, usize)> = Vec::with_capacity(ids.len());
        for &id in ids {
            let (ptr, len) = {
                let caches = self
                    .get_caches_mut(id)
                    .ok_or_else(|| format!("CachePool: sequence {id} not found"))?;
                (caches.as_mut_ptr(), caches.len())
            };
            cache_ptrs.push((ptr, len));
        }

        // SAFETY: each `SequenceId` maps to a distinct `SequenceCacheSet`
        // allocation inside the HashMap, and callers ensure the same id is not
        // requested twice in one batch. The returned slices are tied to the
        // lifetime of `&mut self` and no mutation of `self.active` occurs
        // between pointer extraction and slice reconstruction.
        Ok(cache_ptrs
            .iter()
            .map(|&(ptr, len)| unsafe { std::slice::from_raw_parts_mut(ptr, len) })
            .collect())
    }

    /// Release a sequence's caches, reclaiming the pool slot.
    ///
    /// This is a no-op if `id` is not currently active.
    pub fn release(&mut self, id: SequenceId) {
        if let Some(sequence) = self.active.remove(&id) {
            // Borrow the pool and this sequence's state through their shared
            // cells. The released sequence's pool-backed caches (if any) hold
            // sibling `Rc` clones of `state`, but they are never forwarded at
            // release time, so `borrow_mut` here cannot collide. Both borrows
            // drop before `sequence` (and thus those caches) drop.
            if let (Some(pool), Some(state)) = (self.paged_pool.as_ref(), sequence.paged.as_ref()) {
                let _ = pool.borrow_mut().release_sequence(&mut state.borrow_mut());
            }
        }
    }

    /// Number of sequences currently holding active cache sets.
    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    /// Sum of `nbytes()` across all active cache sets, plus any detached
    /// cache sets currently parked inside the pool.
    ///
    /// Parked sets are tensors the pool still physically holds in-flight
    /// during cross-request handoffs (see `detach` / `adopt`), so including
    /// them here keeps memory accounting consistent for schedulers that
    /// admission-control on `memory_usage_bytes()`.
    ///
    /// Used by: `BatchScheduler::update_gauges` (server observability), any
    /// admission-control path that caps KV memory before accepting new work.
    pub fn memory_usage_bytes(&self) -> usize {
        let active_bytes: usize = self.active.values().map(|s| s.nbytes()).sum();
        let parked_bytes: usize = self.detached.values().map(|d| d.nbytes()).sum();
        // Per-page Turbo4 sidecars and physical main-K/V pool tensors in the
        // paged pool are owned by the pool itself rather than by any individual
        // `SequenceCacheSet`, so they are not visible to the per-sequence
        // `nbytes()` walk above. Add them explicitly so admission-control sees
        // the true KV footprint for paged deployments. The main-K/V pool
        // tensors are lazily allocated, so this contributes 0 until a writer is
        // wired (#120) and never perturbs the layout-derived scheduling budgets
        // (`reserved_bytes`/`used_bytes`).
        let pool_bytes: usize = self
            .paged_pool
            .as_ref()
            .map(|pool| {
                let pool = pool.borrow();
                pool.turbo_sidecar_bytes() + pool.pool_tensor_bytes()
            })
            .unwrap_or(0);
        active_bytes + parked_bytes + pool_bytes
    }

    /// Run `f` with mutable access to both the shared block pool and one
    /// sequence's paged state, borrowing each cell exactly once.
    ///
    /// Centralizes the dual `borrow_mut` so the public paged-token mutators
    /// keep tight, non-overlapping borrow scopes (the pool and the per-sequence
    /// state are distinct `RefCell`s, so the two `borrow_mut`s never collide).
    /// The closure must not re-borrow either cell.
    fn with_pool_and_state<R>(
        &self,
        id: SequenceId,
        f: impl FnOnce(&mut PagedBlockPool, &mut PagedSequenceState) -> Result<R, String>,
    ) -> Result<R, String> {
        let pool = self
            .paged_pool
            .as_ref()
            .ok_or_else(|| "CachePool: paged backend is not initialized".to_string())?;
        let state = self
            .active
            .get(&id)
            .ok_or_else(|| format!("CachePool: sequence {id} not found"))?
            .paged
            .as_ref()
            .ok_or_else(|| format!("CachePool: sequence {id} is not paged"))?;
        let mut pool = pool.borrow_mut();
        let mut state = state.borrow_mut();
        f(&mut pool, &mut state)
    }

    pub fn append_paged_tokens(
        &mut self,
        id: SequenceId,
        layer_idx: usize,
        token_count: usize,
    ) -> Result<(), String> {
        self.with_pool_and_state(id, |pool, state| {
            pool.append_tokens(state, layer_idx, token_count)
        })
    }

    pub fn trim_paged_tokens(
        &mut self,
        id: SequenceId,
        layer_idx: usize,
        token_count: usize,
    ) -> Result<usize, String> {
        self.with_pool_and_state(id, |pool, state| {
            pool.trim_tokens(state, layer_idx, token_count)
        })
    }

    pub fn rewind_paged_tokens(
        &mut self,
        id: SequenceId,
        layer_idx: usize,
        token_count: usize,
    ) -> Result<usize, String> {
        self.with_pool_and_state(id, |pool, state| {
            pool.rewind_tokens(state, layer_idx, token_count)
        })
    }

    pub fn paged_stats(&self) -> Option<PagedCacheStats> {
        // Pool-wide stats (#226): block counts and REAL slab bytes come from
        // the pool itself, covering active sequences and parked prompt-cache
        // pins alike, so no per-sequence borrows are needed anymore.
        self.paged_pool.as_ref().map(|pool| pool.borrow().stats())
    }

    /// Retired sliding blocks pinned by live sequences, as `(blocks, bytes)`
    /// (issue #3256). Stored prompt-cache entries are counted separately by
    /// [`Self::detached_retired_footprint`].
    pub fn sliding_retired_footprint(&self) -> (usize, usize) {
        let Some(pool) = self.paged_pool.as_ref() else {
            return (0, 0);
        };
        let pool = pool.borrow();
        self.active
            .values()
            .filter_map(|sequence| sequence.paged.as_ref())
            .map(|state| pool.retired_footprint(&state.borrow()))
            .fold((0, 0), |(b, n), (bb, nn)| (b + bb, n + nn))
    }

    /// Retired sliding blocks a detached set pins, as `(blocks, bytes)`.
    pub fn detached_retired_footprint(&self, set: &DetachedPagedCacheSet) -> (usize, usize) {
        match self.paged_pool.as_ref() {
            Some(pool) => pool.borrow().retired_footprint(&set.paged_state),
            None => (set.retired_block_count(), 0),
        }
    }

    /// Configure retired-block retention for paged sliding sequences (issue
    /// #3256): on with a per-layer cap while the prompt cache is enabled,
    /// off (release past the rewind reserve) otherwise.
    pub fn configure_sliding_retention(&mut self, retain: bool, cap_blocks: usize) {
        if let Some(pool) = self.paged_pool.as_ref() {
            let mut pool = pool.borrow_mut();
            pool.set_retain_retired(retain);
            pool.set_retired_cap_blocks(cap_blocks);
            pool.set_swa_full(self.swa_full);
        }
    }

    /// Enable or disable `--swa-full` full-size sliding-window retention
    /// (issue #3257). Remembered across lazy pool creation and applied
    /// immediately to a live paged pool.
    pub fn set_swa_full(&mut self, swa_full: bool) {
        self.swa_full = swa_full;
        if let Some(pool) = self.paged_pool.as_ref() {
            pool.borrow_mut().set_swa_full(swa_full);
        }
    }

    /// Whether `--swa-full` full-size sliding-window retention is enabled.
    #[must_use]
    pub fn swa_full(&self) -> bool {
        self.swa_full
    }

    /// Record prefix lengths a later request is expected to reuse on every
    /// sliding layer of `id`, so retirement and donation keep the blocks
    /// their windows need (issue #3256).
    pub fn set_sliding_anchors(&mut self, id: SequenceId, anchors: &[usize]) {
        if let Some(state) = self.active.get(&id).and_then(|s| s.paged.as_ref()) {
            for layer in state.borrow_mut().layers.iter_mut() {
                if layer.window.is_some() {
                    layer.anchors.extend_from_slice(anchors);
                    layer.anchors.sort_unstable();
                    layer.anchors.dedup();
                }
            }
        }
    }

    /// Prune a detached set's unanchored retired blocks down to
    /// `keep_unanchored` per layer, oldest first (issue #3256).
    pub fn prune_detached_retired(
        &mut self,
        set: &mut DetachedPagedCacheSet,
        keep_unanchored: usize,
    ) -> Result<usize, String> {
        let Some(pool) = self.paged_pool.as_ref() else {
            return Ok(0);
        };
        let mut pool = pool.borrow_mut();
        let mut released_ids = Vec::new();
        let mut released_bytes = 0;
        for (layer_idx, layer) in set.paged_state.layers.iter_mut().enumerate() {
            let before: Vec<PagedBlockId> = layer.retired.iter().map(|(_, id)| *id).collect();
            // Each retired block carries two references in a detached set:
            // the sequence's own pin and the detach pin.
            let released = pool.prune_retired(layer, keep_unanchored)?;
            if released > 0 {
                let after: std::collections::HashSet<PagedBlockId> =
                    layer.retired.iter().map(|(_, id)| *id).collect();
                for id in before.into_iter().filter(|id| !after.contains(id)) {
                    pool.release_block(id)?;
                    released_ids.push(id);
                }
                released_bytes += released * pool.real_block_bytes(layer_idx).unwrap_or(0);
            }
        }
        set.forget_retained(&released_ids, released_bytes);
        Ok(released_ids.len())
    }

    /// Release individual retired blocks evicted from a stored
    /// [`DetachedPagedCacheSet`] by the prompt-cache store (issue #3256).
    ///
    /// Each retired block in a detached set carries two pool references (the
    /// origin allocation pin and the detach pin), so each id is released twice.
    pub fn release_detached_block_ids(&mut self, block_ids: &[PagedBlockId]) {
        let Some(pool) = self.paged_pool.as_ref() else {
            return;
        };
        let mut pool = pool.borrow_mut();
        for &block_id in block_ids {
            for _ in 0..2 {
                if let Err(err) = pool.release_block(block_id) {
                    eprintln!(
                        "[mlxcel::cache] CachePool::release_detached_block_ids: failed to release block {block_id}: {err}"
                    );
                }
            }
        }
    }

    pub fn paged_block_size(&self) -> Option<usize> {
        self.paged_pool
            .as_ref()
            .map(|pool| pool.borrow().layout().block_size)
    }

    /// Set (or clear, with `None`) the paged pool's global block budget — the
    /// cap on distinct physical blocks the pool may allocate. Opt-in; `None`
    /// (the default) leaves the pool unbounded. No-op when there is no paged
    /// pool (dense-only configuration). The scheduler derives the value from
    /// the configured / estimated KV byte budget (#122).
    pub fn set_paged_block_budget(&mut self, max_blocks: Option<usize>) {
        self.paged_block_budget = max_blocks;
        if let Some(pool) = self.paged_pool.as_ref() {
            pool.borrow_mut().set_block_budget(max_blocks);
        }
    }

    /// The configured paged block budget, or `None` when unbounded. This is the
    /// stored intent, so it is correct even before the pool is lazily created
    /// (the value is applied to the pool on creation).
    pub fn paged_block_budget(&self) -> Option<usize> {
        self.paged_block_budget
    }

    /// Set the paged pool's slab size in physical block rows (issue #899).
    ///
    /// Stored intent: the pool is created lazily on the first paged
    /// allocation, so the value is applied there. Setting it after the pool
    /// exists is rejected by [`PagedBlockPool::set_slab_blocks`] once storage
    /// has been allocated, because the slab shape is baked into the row
    /// mapping; this returns that error rather than silently ignoring it.
    ///
    /// `None` leaves the pool's default in place.
    pub fn set_paged_slab_blocks(&mut self, slab_blocks: Option<usize>) -> Result<(), String> {
        self.paged_slab_blocks = slab_blocks;
        match (self.paged_pool.as_ref(), slab_blocks) {
            (Some(pool), Some(n)) => pool.borrow_mut().set_slab_blocks(n),
            _ => Ok(()),
        }
    }

    /// The configured paged slab size, or `None` when the pool default applies.
    pub fn paged_slab_blocks(&self) -> Option<usize> {
        self.paged_slab_blocks
    }

    /// Set each layer's paged slab size from the startup memory plan (issue
    /// #3664). Stored like [`Self::set_paged_slab_blocks`] and applied when
    /// the pool is born; on a live pool it is forwarded to
    /// [`PagedBlockPool::set_layer_slab_blocks`], which rejects it once storage
    /// exists. `None` falls back to the uniform value.
    pub fn set_paged_layer_slab_blocks(
        &mut self,
        per_layer: Option<Vec<usize>>,
    ) -> Result<(), String> {
        let result = match (self.paged_pool.as_ref(), per_layer.as_deref()) {
            (Some(pool), Some(blocks)) => pool.borrow_mut().set_layer_slab_blocks(blocks),
            _ => Ok(()),
        };
        self.paged_layer_slab_blocks = per_layer;
        result
    }

    /// Hold the planned slabs to a byte budget (issue #4314, see
    /// [`PagedBlockPool::set_slab_budget`]). Stored and applied with
    /// [`Self::set_paged_layer_slab_blocks`].
    pub fn set_paged_slab_budget(&mut self, budget: Option<PagedSlabBudget>) -> Result<(), String> {
        let result = match self.paged_pool.as_ref() {
            Some(pool) => pool.borrow_mut().set_slab_budget(budget.clone()),
            None => Ok(()),
        };
        self.paged_slab_budget = budget;
        result
    }

    /// Set the paged pool's K/V storage dtype and per-layer scales (issue
    /// #3666). Stored like [`Self::set_paged_slab_blocks`] and applied when
    /// the pool is born; on a live pool it is forwarded to
    /// [`PagedBlockPool::set_kv_dtype`], which rejects a change once storage
    /// exists.
    pub fn set_paged_kv_dtype(
        &mut self,
        kv_dtype: PagedKvDtype,
        scales: Option<Vec<PagedKvScale>>,
    ) -> Result<(), String> {
        // Reject bad scale values now, not at the first allocation; the length
        // is checked against the pool layout when the pool is built.
        if let Some(values) = scales.as_deref() {
            validate_paged_kv_scales(values, values.len())?;
        }
        let result = match self.paged_pool.as_ref() {
            Some(pool) => pool.borrow_mut().set_kv_dtype(kv_dtype, scales.as_deref()),
            None => Ok(()),
        };
        self.paged_kv_dtype = kv_dtype;
        self.paged_kv_scales = scales;
        result
    }

    /// The configured paged pool K/V storage dtype.
    pub fn paged_kv_dtype(&self) -> PagedKvDtype {
        self.paged_kv_dtype
    }

    /// The planned per-layer slab sizes, if a plan installed them.
    pub fn paged_layer_slab_blocks(&self) -> Option<&[usize]> {
        self.paged_layer_slab_blocks.as_deref()
    }

    /// Blocks still **acquirable** before the paged budget is hit, counted
    /// per layer (see [`PagedBlockPool::free_block_budget`]), or `None` when
    /// unbounded / no paged pool. `Some(0)`
    /// means every budgeted block is in use; the admission gate must reclaim
    /// (evict cold prefixes, then preempt) or defer. Eviction raises this even
    /// though allocated rows are retained, because freed blocks are reusable.
    pub fn free_paged_block_budget(&self) -> Option<usize> {
        self.paged_pool
            .as_ref()
            .and_then(|pool| pool.borrow().free_block_budget())
    }

    /// Pool blocks appending `token_count` tokens to every layer of sequence
    /// `id` would acquire (see [`PagedBlockPool::blocks_to_append`]). `0` for a
    /// dense or model-owned sequence, an unknown id, or when no paged pool
    /// exists. The scheduler uses it to reserve decode budget (issue #1982).
    pub fn paged_blocks_to_append(&self, id: SequenceId, token_count: usize) -> usize {
        let Some(pool) = self.paged_pool.as_ref() else {
            return 0;
        };
        let Some(state) = self.active.get(&id).and_then(|seq| seq.paged.as_ref()) else {
            return 0;
        };
        pool.borrow().blocks_to_append(&state.borrow(), token_count)
    }

    /// Pool blocks a prefill growing every layer of sequence `id` to
    /// `total_len` positions would acquire (see
    /// [`PagedBlockPool::blocks_to_reach`]). A sequence that adopted a cached
    /// prefix is charged only for its suffix. `None` when `id` has no paged
    /// state or no paged pool exists, so callers can fall back to a
    /// whole-prompt estimate (issue #2088).
    pub fn paged_blocks_to_reach(&self, id: SequenceId, total_len: usize) -> Option<usize> {
        let pool = self.paged_pool.as_ref()?;
        let state = self.active.get(&id).and_then(|seq| seq.paged.as_ref())?;
        Some(pool.borrow().blocks_to_reach(&state.borrow(), total_len))
    }

    /// What appending `token_count` tokens to sequence `id` in one forward
    /// takes from the pool (see [`PagedBlockPool::need_to_append`]). Zero in
    /// the cases [`Self::paged_blocks_to_append`] is.
    ///
    /// Used by: `BatchScheduler`'s block reservations.
    pub fn paged_need_to_append(&self, id: SequenceId, token_count: usize) -> PagedBlockNeed {
        let state = self.active.get(&id).and_then(|seq| seq.paged.as_ref());
        match (self.paged_pool.as_ref(), state) {
            (Some(pool), Some(state)) => pool.borrow().need_to_append(&state.borrow(), token_count),
            _ => PagedBlockNeed::default(),
        }
    }

    /// What `token_count` more positions of sequence `id` take when no forward
    /// writes more than `max_piece` (see
    /// [`PagedBlockPool::need_to_append_in_pieces`]).
    ///
    /// Used by: `BatchScheduler`'s set-aside for a parked prefill.
    pub fn paged_need_to_append_in_pieces(
        &self,
        id: SequenceId,
        token_count: usize,
        max_piece: usize,
    ) -> PagedBlockNeed {
        let state = self.active.get(&id).and_then(|seq| seq.paged.as_ref());
        match (self.paged_pool.as_ref(), state) {
            (Some(pool), Some(state)) => {
                pool.borrow()
                    .need_to_append_in_pieces(&state.borrow(), token_count, max_piece)
            }
            _ => PagedBlockNeed::default(),
        }
    }

    /// What growing sequence `id` to `total_len` positions takes when no
    /// forward writes more than `max_piece` (see
    /// [`PagedBlockPool::need_to_reach`]). `None` in the cases
    /// [`Self::paged_blocks_to_reach`] is.
    ///
    /// Used by: `BatchScheduler`'s prefill admission.
    pub fn paged_need_to_reach(
        &self,
        id: SequenceId,
        total_len: usize,
        max_piece: usize,
    ) -> Option<PagedBlockNeed> {
        let pool = self.paged_pool.as_ref()?;
        let state = self.active.get(&id).and_then(|seq| seq.paged.as_ref())?;
        Some(
            pool.borrow()
                .need_to_reach(&state.borrow(), total_len, max_piece),
        )
    }

    /// Whether the sequences `(id, total_len, max_piece)` could all grow to
    /// `total_len` positions, at most `max_piece` per forward, if the planned
    /// slabs held nothing else (see
    /// [`PagedBlockPool::slab_rows_can_ever_fit`]). `true` when nothing limits
    /// the slabs. One without paged state needs nothing.
    ///
    /// Used by: `BatchScheduler`'s prefill admission and speculative start.
    pub fn paged_slabs_could_hold(
        &self,
        sequences: impl IntoIterator<Item = (SequenceId, usize, usize)>,
    ) -> bool {
        let Some(pool) = self.paged_pool.as_ref() else {
            return true;
        };
        let pool = pool.borrow();
        let needs = sequences.into_iter().filter_map(|(id, len, piece)| {
            let state = self.active.get(&id)?.paged.as_ref()?;
            Some(pool.cold_need_to_reach(&state.borrow(), len, piece))
        });
        pool.slab_rows_can_ever_fit(&needs.sum())
    }

    /// Whether a budget limits the planned slabs, so that a write can be
    /// refused a slab row (issue #4314).
    pub fn paged_slabs_limited(&self) -> bool {
        self.paged_pool
            .as_ref()
            .is_some_and(|pool| pool.borrow().slab_limit().is_some())
    }

    /// Whether sliding layers keep the blocks behind their window for
    /// prompt-cache donation.
    pub fn retains_sliding_history(&self) -> bool {
        self.paged_pool
            .as_ref()
            .is_some_and(|pool| pool.borrow().retains_retired())
    }

    /// Whether the planned slabs can hold `need` next to every live block
    /// (see [`PagedBlockPool::slab_rows_fit`]). `true` without a paged pool.
    pub fn paged_slab_rows_fit(&self, need: &PagedBlockNeed) -> bool {
        self.paged_pool
            .as_ref()
            .is_none_or(|pool| pool.borrow().slab_rows_fit(need))
    }

    /// Whether `need` would fit once every cached prefix is evicted and the
    /// window history released, with the sequences of this pool left alone
    /// (see [`PagedBlockPool::need_fits_beside`]). `true` without a paged
    /// pool. Walks every held block, so ask only when room is short.
    ///
    /// Used by: `BatchScheduler`'s optional reservations.
    pub fn paged_need_fits_beside_sequences(&self, need: &PagedBlockNeed) -> bool {
        self.paged_pool.as_ref().is_none_or(|pool| {
            let states = self.active.values().filter_map(|seq| seq.paged.as_ref());
            pool.borrow()
                .need_fits_beside(states.map(|state| state.borrow()), need)
        })
    }

    /// Release the blocks every active sequence keeps behind its sliding
    /// windows for prompt-cache donation (see
    /// [`PagedBlockPool::release_window_history`]). Returns how many were let
    /// go. Call it only between forwards, with no lookahead in flight.
    ///
    /// Used by: `BatchScheduler`'s block reclaim.
    pub fn release_paged_window_history(&mut self) -> Result<usize, String> {
        let Some(pool) = self.paged_pool.as_ref() else {
            return Ok(0);
        };
        let mut pool = pool.borrow_mut();
        let mut released = 0;
        for state in self.active.values().filter_map(|seq| seq.paged.as_ref()) {
            released += pool.release_window_history(&mut state.borrow_mut())?;
        }
        Ok(released)
    }

    /// Read-only access to the underlying [`PagedBlockPool`].
    ///
    /// Returns a [`Ref`] guard; release it before any path that mutates the
    /// pool. Used by: tests and read-only diagnostics that need to peek at
    /// per-page Turbo4 sidecar state without going through the higher-level
    /// `CachePool` API.
    pub fn paged_pool_ref(&self) -> Option<Ref<'_, PagedBlockPool>> {
        self.paged_pool.as_ref().map(|pool| pool.borrow())
    }

    /// Mutable access to the underlying [`PagedBlockPool`].
    ///
    /// Returns a [`RefMut`] guard tied to `&mut self`, so the compiler still
    /// enforces exclusive pool access at the borrow site. Used by: scheduler /
    /// model code that installs Turbo4 sidecar pages directly on the pool, and
    /// by unit tests for the same purpose.
    pub fn paged_pool_mut(&mut self) -> Option<RefMut<'_, PagedBlockPool>> {
        self.paged_pool.as_ref().map(|pool| pool.borrow_mut())
    }

    /// Mirror the visible dense-cache offsets into the paged backend state for
    /// one sequence.
    ///
    /// This keeps server decode/pre-fill lifecycle bookkeeping aligned while
    /// the actual model execution still runs on dense compatibility caches.
    pub fn sync_paged_state_with_dense(&mut self, id: SequenceId) -> Result<(), String> {
        let target_lens = {
            let sequence = self
                .active
                .get(&id)
                .ok_or_else(|| format!("CachePool: sequence {id} not found"))?;
            // Pool-backed paged sequences are authoritative: `write_prefill`
            // advances each layer's `len` in lockstep with the cache offset
            // during forward, so mirroring the dense-cache lengths here is
            // redundant — and the dense placeholder buffers are empty, so the
            // mirror would trim the live block table to zero. Skip them.
            // Model-owned families never reach this path; they override
            // `sync_sequence_storage` to call `sync_paged_state_with_lengths`
            // with their own model-owned cache lengths.
            if sequence.caches.iter().any(|cache| cache.is_paged_backed()) {
                return Ok(());
            }
            sequence
                .caches
                .iter()
                .map(|cache| cache.seq_len().max(0) as usize)
                .collect::<Vec<usize>>()
        };
        self.sync_paged_state_with_lengths(id, &target_lens)
    }

    /// Mirror explicit visible lengths into the paged backend state for one sequence.
    pub fn sync_paged_state_with_lengths(
        &mut self,
        id: SequenceId,
        target_lens: &[usize],
    ) -> Result<(), String> {
        let pool = match self.paged_pool.as_ref() {
            Some(pool) => pool,
            None => return Ok(()),
        };
        let state_cell = match self.active.get(&id) {
            Some(sequence) => match sequence.paged.as_ref() {
                Some(state) => state,
                None => return Ok(()),
            },
            None => return Err(format!("CachePool: sequence {id} not found")),
        };

        // The pool and the per-sequence state live in distinct `RefCell`s, so
        // both `borrow_mut`s coexist. For model-owned models (gemma3/llama4/
        // qwen3_5) this is the authoritative length sync; for the pool-backed
        // dense-natural path (qwen3/llama3) the lengths already match because
        // `write_prefill` advanced them in lockstep, so the loop is a no-op.
        let mut pool = pool.borrow_mut();
        let mut state = state_cell.borrow_mut();

        // An empty length list is the model-owned "nothing to mirror yet" no-op.
        // The model-owned paged families (gemma3/gemma4/llama4/qwen3_5/qwen3_next)
        // build `target_lens` from their per-sequence `sequence_caches`, which are
        // empty for a seq whose model-owned caches are not yet populated (a
        // just-admitted or speculative/draft row before its first model-owned
        // forward). There is genuinely no shadow paged state to update on this
        // tick, so return Ok rather than treating it as a length divergence. This
        // is distinct from a NONZERO count that differs from `state.layers.len()`,
        // which is a real desync and still errors below.
        if target_lens.is_empty() {
            return Ok(());
        }

        if target_lens.len() != state.layers.len() {
            return Err(format!(
                "CachePool: expected {} paged layer lengths for {id}, got {}",
                state.layers.len(),
                target_lens.len()
            ));
        }

        for (layer_idx, target_len) in target_lens.iter().copied().enumerate() {
            let current_len = state.layers[layer_idx].len;
            if target_len > current_len {
                pool.append_tokens(&mut state, layer_idx, target_len - current_len)?;
            } else if target_len < current_len {
                pool.trim_tokens(&mut state, layer_idx, current_len - target_len)?;
            }
        }
        Ok(())
    }

    /// Restore externally serialized paged state into an active sequence and
    /// register its blocks with the shared allocator.
    pub fn restore_paged_state(
        &mut self,
        id: SequenceId,
        restored: PagedSequenceState,
    ) -> Result<(), String> {
        let layout = {
            let sequence = self
                .active
                .get(&id)
                .ok_or_else(|| format!("CachePool: sequence {id} not found"))?;
            if sequence.backend != SequenceStateBackend::PagedKvCache {
                return Err(format!(
                    "CachePool: sequence {id} is not using the paged backend"
                ));
            }

            sequence
                .paged_layout
                .clone()
                .ok_or_else(|| format!("CachePool: sequence {id} is missing paged layout"))?
        };
        if restored.block_size != layout.block_size {
            return Err(format!(
                "CachePool: restored block size {} does not match layout block size {}",
                restored.block_size, layout.block_size
            ));
        }
        if restored.layers.len() != layout.num_layers {
            return Err(format!(
                "CachePool: restored layer count {} does not match layout layer count {}",
                restored.layers.len(),
                layout.num_layers
            ));
        }

        let existing = {
            let sequence = self
                .active
                .get_mut(&id)
                .ok_or_else(|| format!("CachePool: sequence {id} not found"))?;
            sequence.paged.take()
        };

        self.ensure_paged_pool(&layout)?;
        {
            let pool = self
                .paged_pool
                .as_ref()
                .expect("paged pool must exist after ensure_paged_pool");
            let mut pool = pool.borrow_mut();
            if let Some(existing) = existing.as_ref() {
                pool.release_sequence(&mut existing.borrow_mut())?;
            }
            pool.restore_sequence(&restored)?;
        }

        let sequence = self
            .active
            .get_mut(&id)
            .ok_or_else(|| format!("CachePool: sequence {id} not found"))?;
        sequence.paged = Some(Rc::new(RefCell::new(restored)));
        Ok(())
    }

    /// Extract the live K/V contents of every pool block backing a paged
    /// sequence, for distributed transfer (#125).
    ///
    /// Returns one [`PagedBlockContents`] per distinct physical block in the
    /// sequence's block table, carrying the ORIGIN node's block id + layer and
    /// the block's full `[block_size, n_kv_heads, head_dim]` K/V slabs. The
    /// decode node remaps these to fresh ids in
    /// [`Self::restore_paged_state_with_contents`].
    ///
    /// Returns an empty vector for dense sequences, for a model-owned paged
    /// sequence with dense placeholder caches, for a paged sequence with no
    /// block table, or when no paged pool exists. Returns a clean error for a
    /// model-owned paged sequence with a POPULATED shadow block table (empty
    /// pool-backed caches): its KV lives model-internal, so there is nothing
    /// pool-paged to extract and reading the shadow block ids would hit unwritten
    /// pool tensors (issue #708).
    pub fn extract_paged_blocks(&self, id: SequenceId) -> Result<Vec<PagedBlockContents>, String> {
        let sequence = self
            .active
            .get(&id)
            .ok_or_else(|| format!("CachePool: sequence {id} not found"))?;
        if sequence.backend != SequenceStateBackend::PagedKvCache || sequence.paged.is_none() {
            return Ok(Vec::new());
        }
        // Only POOL-BACKED (Fp16 paged) sequences keep their K/V in the shared
        // pool. Their per-layer caches are the `KVCache::new_paged` handles that
        // route `update_and_fetch` into the pool, so a pool-backed sequence has
        // one non-empty cache per layer and every one reports `is_paged_backed()`.
        //
        // A model-owned paged family (gemma3 / gemma4 / llama4 / qwen3_5 /
        // qwen3_next) keeps its KV model-internal and is routed through the paged
        // backend for SHADOW block-table accounting only: `make_caches()` returns
        // an EMPTY vec while `sync_paged_state_with_lengths` populates each layer's
        // `block_ids`. Empty `caches` therefore means no cache ever wrote to the
        // pool, so those shadow `block_ids` reference rows the pool never filled and
        // `read_block_contents` would fail with "layer N has no pool tensors to read
        // from". Detect this explicitly rather than letting the vacuous `.all()`
        // (true for an empty iterator) fall through into a doomed pool read that
        // used to crash the prefill serving loop (issue #708).
        if sequence.caches.is_empty() {
            // A populated shadow block table with no pool-backed caches is the
            // model-owned handoff case: return a clean error the prefill node can
            // surface as a per-request failure. An empty shadow table is a fresh
            // paged sequence with nothing to transfer, so take the empty fast path.
            // Either way, never issue a pool read for unwritten tensors.
            let has_shadow_blocks = sequence
                .paged_state()
                .is_some_and(|state| state.layers.iter().any(|layer| !layer.block_ids.is_empty()));
            if has_shadow_blocks {
                return Err(format!(
                    "CachePool::extract_paged_blocks: sequence {id} uses a model-owned paged \
                     backend (shadow block table, no pool-backed caches); its KV lives \
                     model-internal and cannot be extracted for a pool-block handoff"
                ));
            }
            return Ok(Vec::new());
        }
        if !sequence.caches.iter().all(|cache| cache.is_paged_backed()) {
            return Ok(Vec::new());
        }
        let pool = match self.paged_pool.as_ref() {
            Some(pool) => pool.borrow(),
            None => return Ok(Vec::new()),
        };
        let state = sequence
            .paged_state()
            .expect("paged state present (checked above)");

        let mut blocks = Vec::new();
        // Block ids are globally unique and each belongs to exactly one layer, so
        // a sequence-wide dedup never drops a needed block and prevents
        // transferring the same physical block twice.
        let mut seen: HashSet<u64> = HashSet::new();
        for (layer_idx, layer) in state.layers.iter().enumerate() {
            for &block_id in &layer.block_ids {
                if !seen.insert(block_id.as_u64()) {
                    continue;
                }
                let (keys, values) = pool.read_block_contents(block_id, layer_idx)?;
                blocks.push(PagedBlockContents {
                    block_id,
                    layer_idx,
                    keys,
                    values,
                });
            }
        }
        Ok(blocks)
    }

    /// Restore externally serialized paged state INTO an active pool-backed
    /// sequence, materializing transferred block CONTENTS on fresh physical
    /// rows (#125).
    ///
    /// Unlike [`Self::restore_paged_state`] (which only re-registers the origin
    /// node's block ids as metadata and assumes the contents already live in the
    /// pool), this path is for a true cross-node handoff: it acquires a FRESH
    /// block for every transferred [`PagedBlockContents`], writes the K/V slab,
    /// and rebuilds the sequence's block table over the fresh ids. Each fresh
    /// block starts at refcount 1, so block accounting matches the origin node.
    ///
    /// Requires the sequence to already be allocated with POOL-BACKED caches
    /// (Fp16 paged, the #121 `new_paged` path), because the contents are stored
    /// in the shared [`PagedBlockPool`]. The existing per-layer caches keep their
    /// shared block-table cell (its contents are replaced IN PLACE, never the
    /// `Rc` itself) so the restored state stays visible to them, and each cache's
    /// RoPE `offset` is advanced to the restored prefix length (mirrors
    /// `adopt_paged_preserving`; assumes the post-prefill `logical_start == 0`
    /// invariant so `len` is the prefix length).
    pub fn restore_paged_state_with_contents(
        &mut self,
        id: SequenceId,
        restored: PagedSequenceState,
        contents: Vec<PagedBlockContents>,
    ) -> Result<(), String> {
        let by_origin: HashMap<u64, &PagedBlockContents> = contents
            .iter()
            .map(|content| (content.block_id.as_u64(), content))
            .collect();
        let mut restore = self.begin_paged_restore(id, restored)?;
        let mut run = || {
            while let Some((layer, origin)) = restore.next_block() {
                let content = by_origin
                    .get(&origin.as_u64())
                    .filter(|content| content.layer_idx == layer)
                    .ok_or_else(|| {
                        format!("CachePool: missing transferred contents for block {origin}")
                    })?;
                self.restore_next_block(id, &mut restore, &content.keys, &content.values)?;
            }
            Ok(())
        };
        if let Err(error) = run() {
            self.with_pool_and_state(id, |pool, state| pool.release_sequence(state))?;
            return Err(error);
        }
        self.finish_paged_restore(id, restore)
    }

    /// Maximum number of concurrent sequences this pool allows.
    pub fn max_sequences(&self) -> usize {
        self.max_sequences
    }

    fn ensure_paged_pool(&mut self, layout: &PagedKvLayout) -> Result<(), String> {
        if let Some(pool) = self.paged_pool.as_ref() {
            if pool.borrow().layout() != layout {
                return Err("CachePool: paged layout mismatch for active paged backend".to_string());
            }
            return Ok(());
        }
        let mut pool = PagedBlockPool::new(layout.clone());
        // Apply the budget remembered before the pool existed (set via
        // `set_paged_block_budget` before the first paged allocation).
        pool.set_block_budget(self.paged_block_budget);
        // Same for the slab size (#899). It must be applied before the first
        // write, which is exactly here: the pool has no storage yet.
        if let Some(slab_blocks) = self.paged_slab_blocks {
            pool.set_slab_blocks(slab_blocks)?;
        }
        // Per-layer sizes from the startup memory plan (issue #3664) win over
        // the uniform value when their length matches this layout.
        if let Some(per_layer) = self.paged_layer_slab_blocks.as_deref()
            && per_layer.len() == layout.num_layers
        {
            pool.set_layer_slab_blocks(per_layer)?;
            pool.set_slab_budget(self.paged_slab_budget.clone())?;
        }
        pool.set_swa_full(self.swa_full);
        // FP8 storage (issue #3666) applies to a float layout only: a Turbo
        // layout keeps its own packed sidecars and float main storage.
        if self.paged_kv_dtype != PagedKvDtype::Native && !layout.is_turbo_mode() {
            let scales =
                paged_fp8_scales_for_layout(self.paged_kv_scales.as_deref(), layout.num_layers);
            pool.set_kv_dtype(self.paged_kv_dtype, scales)?;
        }
        self.paged_pool = Some(Rc::new(RefCell::new(pool)));
        Ok(())
    }
}

/// The checkpoint scales a freshly built FP8 pool of `num_layers` layers
/// takes. A set sized for another layer count (the model's layers against a
/// pool built from its layer-state kinds) cannot be mapped layer by layer, so
/// the pool falls back to 1.0 and says so once (issue #3666).
fn paged_fp8_scales_for_layout(
    scales: Option<&[PagedKvScale]>,
    num_layers: usize,
) -> Option<&[PagedKvScale]> {
    let scales = scales?;
    if scales.len() == num_layers {
        return Some(scales);
    }
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        tracing::warn!(
            scales = scales.len(),
            pool_layers = num_layers,
            "fp8_e4m3 checkpoint KV scales do not match the paged pool's layer count; \
             every layer falls back to scale 1.0"
        );
    });
    None
}

#[cfg(test)]
mod paged_fp8_scale_layout_tests {
    use super::*;

    #[test]
    fn scales_of_another_layer_count_fall_back_to_unit() {
        let scales = vec![PagedKvScale { k: 2.0, v: 0.5 }; 3];
        assert_eq!(
            paged_fp8_scales_for_layout(Some(&scales), 3).map(<[_]>::len),
            Some(3)
        );
        assert!(paged_fp8_scales_for_layout(Some(&scales), 4).is_none());
        assert!(paged_fp8_scales_for_layout(None, 4).is_none());
    }

    #[test]
    fn pool_built_with_mismatched_scales_is_fp8_at_unit_scale() {
        let mut pool = CachePool::new(1);
        pool.set_paged_kv_dtype(
            PagedKvDtype::Fp8E4m3,
            Some(vec![PagedKvScale { k: 2.0, v: 0.5 }; 3]),
        )
        .unwrap();
        let layout = PagedKvLayout::uniform(4, 32, 32).unwrap();
        pool.ensure_paged_pool(&layout).unwrap();
        let built = pool.paged_pool.as_ref().unwrap().borrow();
        assert!(built.is_fp8());
        assert_eq!(built.kv_scale(0), PagedKvScale::default());
        assert_eq!(built.kv_scale(3), PagedKvScale::default());
    }

    #[test]
    fn bad_scale_values_are_refused_before_any_pool_exists() {
        let mut pool = CachePool::new(1);
        let err = pool
            .set_paged_kv_dtype(
                PagedKvDtype::Fp8E4m3,
                Some(vec![PagedKvScale { k: 0.0, v: 1.0 }]),
            )
            .unwrap_err();
        assert!(err.contains("finite and positive"), "{err}");
    }
}

#[cfg(test)]
mod rotating_truncation_tests {
    //! Wrap-boundary rules for the partial snapshot restore (issue #1145).
    //!
    //! These operate on the scalar snapshot state alone, so they pin the
    //! decision rule itself without needing MLX arrays or a loaded model.
    use super::*;

    fn state(max_size: i32, offset: i32, idx: i32) -> RotatingKVCacheSnapshotState {
        RotatingKVCacheSnapshotState {
            max_size,
            buffer_size: 0,
            speculative_ring_origin: None,
            offset,
            start_position: 0,
            idx,
            step: 256,
            mode: KVCacheMode::Fp16,
            turbo_seed: 0,
        }
    }

    #[test]
    fn unwrapped_cache_truncates_to_any_earlier_boundary() {
        let s = state(1024, 400, 400);
        assert!(s.is_unwrapped());
        for target in [0, 1, 90, 399, 400] {
            assert!(s.can_truncate_to(target), "target {target} should be valid");
        }
    }

    #[test]
    fn truncation_target_past_the_stored_offset_is_refused() {
        let s = state(1024, 400, 400);
        assert!(!s.can_truncate_to(401));
        assert!(!s.can_truncate_to(-1));
    }

    #[test]
    fn the_wrap_boundary_is_inclusive_at_offset_equal_to_the_window() {
        // At offset == max_size the ring is exactly full but `update_in_place`
        // has not rolled `idx` over yet, so every token still sits at its own
        // slot and a trim is mechanically identical to the dense case. This is
        // the boundary the issue calls out: accepted here, refused one step
        // later.
        let full = state(1024, 1024, 1024);
        assert!(full.is_unwrapped());
        assert!(full.can_truncate_to(512));

        // One token further the ring has wrapped: `idx` restarted at 0 and the
        // token that used to be at slot 0 is gone.
        let wrapped = state(1024, 1025, 1);
        assert!(!wrapped.is_unwrapped());
        assert!(!wrapped.can_truncate_to(512));
    }

    #[test]
    fn a_wrapped_cache_is_refused_even_for_a_target_inside_the_live_window() {
        // The live window still covers [1500, 2500), but truncating to 2000
        // would need slots in temporal order from 0, which the ring no longer
        // provides.
        let s = state(1024, 2500, 452);
        assert!(!s.is_unwrapped());
        assert!(!s.can_truncate_to(2000));
        assert!(!s.can_truncate_to(2500));
    }

    #[test]
    fn an_over_window_prefill_buffer_is_refused_despite_idx_matching_offset() {
        // `update_concat` stores more than `max_size` entries for one step
        // after a long prefill, keeping idx == offset. The next single-token
        // update re-slices that buffer from the back, so trimming into this
        // state would desynchronize idx from the physical layout.
        let s = state(1024, 3000, 3000);
        assert!(!s.is_unwrapped());
        assert!(!s.can_truncate_to(900));
    }

    #[test]
    fn buffered_speculative_mode_is_excluded() {
        let mut s = state(1024, 400, 400);
        s.buffer_size = 128;
        assert!(!s.is_unwrapped());
        assert!(!s.can_truncate_to(200));
    }

    #[test]
    fn the_label_does_not_decide_truncation_the_ring_does() {
        // The ring stores plain rows under every label but an aligned
        // `Turbo4Asym`, whose packed V is carried too (issue #3250), so the
        // wrap rule is the whole rule whatever the label says.
        for mode in [
            KVCacheMode::Int8,
            KVCacheMode::Turbo4,
            KVCacheMode::Turbo4Delegated,
            KVCacheMode::Turbo3Asym,
            KVCacheMode::Turbo4Asym,
        ] {
            let mut unwrapped = state(1024, 400, 400);
            unwrapped.mode = mode;
            assert!(unwrapped.stores_snapshotable_rows(), "{mode:?}");
            assert!(unwrapped.can_truncate_to(200), "{mode:?} unwrapped");
            assert!(unwrapped.can_truncate_to(0), "{mode:?} to zero");
            assert!(unwrapped.can_truncate_to(400), "{mode:?} to its own length");
            assert!(!unwrapped.can_truncate_to(401), "{mode:?} past its length");
            assert!(!unwrapped.can_truncate_to(-1), "{mode:?} negative");

            let mut full = state(1024, 1024, 1024);
            full.mode = mode;
            assert!(full.can_truncate_to(1000), "{mode:?} full, not yet wrapped");

            let mut wrapped = state(1024, 1500, 476);
            wrapped.mode = mode;
            assert!(!wrapped.can_truncate_to(1200), "{mode:?} wrapped");
        }
    }

    #[test]
    fn an_empty_cache_truncates_only_to_zero() {
        let s = state(1024, 0, 0);
        assert!(s.can_truncate_to(0));
        assert!(!s.can_truncate_to(1));
    }

    #[test]
    fn is_trimmable_tracks_the_live_cache_through_its_wrap() {
        let mut cache = RotatingKVCache::new(4);
        assert!(cache.is_trimmable(), "a fresh cache is trivially trimmable");
        for i in 0..4 {
            let k = ffi::from_slice_f32(&[i as f32], &[1, 1, 1, 1]);
            let v = ffi::from_slice_f32(&[(i * 10) as f32], &[1, 1, 1, 1]);
            cache.update_and_fetch(k, v);
        }
        assert_eq!(cache.offset, 4);
        assert!(
            cache.is_trimmable(),
            "a full but unwrapped ring is still trimmable"
        );

        let k = ffi::from_slice_f32(&[4.0], &[1, 1, 1, 1]);
        let v = ffi::from_slice_f32(&[40.0], &[1, 1, 1, 1]);
        cache.update_and_fetch(k, v);
        assert_eq!(cache.offset, 5);
        assert!(
            !cache.is_trimmable(),
            "past the window the ring has wrapped"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Issue #2790, moved here with the helper in #2798: the window a
    /// rotating cache may take is exactly `1..=i32::MAX`.
    #[test]
    fn validate_sliding_window_accepts_exactly_the_i32_range_above_zero() {
        let max = i32::MAX as usize;
        assert_eq!(validate_sliding_window("Fam", 1), Ok(1));
        assert_eq!(validate_sliding_window("Fam", max), Ok(i32::MAX));
        for window in [0, max + 1] {
            let err = validate_sliding_window("Fam", window).expect_err("out of range");
            assert_eq!(
                err,
                format!("Fam: sliding_window must be between 1 and {max}, got {window}")
            );
        }
    }

    /// A config whose layers are all global keeps any window unused, per
    /// [`cache_window`], rather than failing the load.
    #[test]
    fn cache_window_keeps_an_unused_window_when_no_layer_slides() {
        assert_eq!(cache_window("Fam", 0, false), Ok(0));
        assert_eq!(
            cache_window("Fam", i32::MAX as usize + 1, false),
            Ok(i32::MAX)
        );
        assert!(cache_window("Fam", 0, true).is_err());
        assert!(cache_window("Fam", i32::MAX as usize + 1, true).is_err());
    }

    fn f32_rows(arr: &MlxArray) -> Vec<f32> {
        let a = ffi::astype(arr, dtype::FLOAT32);
        ffi::eval(&a);
        ffi::array_to_raw_bytes(&a)
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn row(v: f32) -> UniquePtr<MlxArray> {
        ffi::from_slice_f32(&[v], &[1, 1, 1, 1])
    }

    /// The in-place proof holds after the cache's own writes and fails once
    /// anything else replaces the buffer or rolls the cache back (#1959).
    #[test]
    fn inplace_write_marker_tracks_own_writes_replacement_and_rollback() {
        let mut cache = KVCache::new();
        cache.update_and_fetch(
            ffi::from_slice_f32(&[1.0, 2.0], &[1, 1, 2, 1]),
            ffi::from_slice_f32(&[1.0, 2.0], &[1, 1, 2, 1]),
        );
        assert!(cache.inplace_write_is_private(2), "own prefill write");
        cache.update_and_fetch(row(3.0), row(3.0));
        assert!(cache.inplace_write_is_private(3), "own decode write");
        assert!(
            !cache.inplace_write_is_private(2),
            "not at the recorded length"
        );

        // A buffer installed from outside (a restore) is not provably private.
        let k = ffi::copy(cache.keys.as_ref().unwrap());
        cache.keys = Some(k);
        assert!(!cache.inplace_write_is_private(3), "replaced keys");
        cache.update_and_fetch(row(4.0), row(4.0));
        assert!(
            cache.inplace_write_is_private(4),
            "the copying write re-owns"
        );

        cache.trim(2);
        assert!(
            !cache.inplace_write_is_private(cache.buffer_idx()),
            "after trim"
        );
    }

    /// A snapshot sharing the cache buffer keeps its valid rows while the
    /// cache keeps decoding in place, and a cache restored from that snapshot
    /// writes into its own copy, leaving both the snapshot and the original
    /// untouched (#1959, cache poisoning).
    #[test]
    fn inplace_writes_never_change_rows_a_shared_snapshot_holds() {
        if !ffi::default_device_is_gpu() {
            return;
        }
        let mut a = KVCache::new();
        a.update_and_fetch(
            ffi::from_slice_f32(&[1.0, 2.0], &[1, 1, 2, 1]),
            ffi::from_slice_f32(&[10.0, 20.0], &[1, 1, 2, 1]),
        );
        a.update_and_fetch(row(3.0), row(30.0));
        // Snapshot: second handles to A's current buffers, valid length 3.
        let snap_k = ffi::array_handle_clone(a.keys.as_ref().unwrap());
        let snap_v = ffi::array_handle_clone(a.values.as_ref().unwrap());
        ffi::eval(&snap_k);
        ffi::eval(&snap_v);
        let snap_prefix = |arr: &MlxArray| f32_rows(arr)[..3].to_vec();
        let before_k = snap_prefix(&snap_k);
        let before_v = snap_prefix(&snap_v);
        assert_eq!(before_k, vec![1.0, 2.0, 3.0]);

        // A keeps decoding in place.
        for t in 4..8 {
            let (k, _) = a.update_and_fetch(row(t as f32), row(10.0 * t as f32));
            ffi::eval(&k);
        }
        assert_eq!(snap_prefix(&snap_k), before_k, "snapshot keys unchanged");
        assert_eq!(snap_prefix(&snap_v), before_v, "snapshot values unchanged");

        // B restores the snapshot and decodes its own continuation.
        let mut b = KVCache::new();
        b.keys = Some(ffi::array_handle_clone(&snap_k));
        b.values = Some(ffi::array_handle_clone(&snap_v));
        b.offset = 3;
        let (bk, _) = b.update_and_fetch(row(-1.0), row(-10.0));
        assert_eq!(f32_rows(&bk), vec![1.0, 2.0, 3.0, -1.0]);
        assert_eq!(
            snap_prefix(&snap_k),
            before_k,
            "restore did not write the snapshot"
        );
        let (ak, _) = a.update_and_fetch(row(8.0), row(80.0));
        assert_eq!(
            f32_rows(&ak),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "the original never sees the restored cache's rows"
        );
    }

    /// A rotating cache writes warmup rows in place without touching the
    /// rows a shared snapshot holds, and once the ring wraps it copies instead
    /// of overwriting a slot the snapshot still considers valid (#1959
    /// follow-up).
    #[test]
    fn rotating_inplace_warmup_and_wrap_keep_shared_snapshots_intact() {
        if !ffi::default_device_is_gpu() {
            return;
        }
        let mut c = RotatingKVCache::new(4);
        for t in 1..=2 {
            let (k, _) = c.update_and_fetch(row(t as f32), row(10.0 * t as f32));
            ffi::eval(&k);
        }
        let warm_k = ffi::array_handle_clone(c.keys.as_ref().unwrap());
        ffi::eval(&warm_k);
        let warm_before = f32_rows(&warm_k)[..2].to_vec();
        // Warmup continues (slots 2 and 3 were never valid), then the ring wraps.
        for t in 3..=4 {
            let (k, _) = c.update_and_fetch(row(t as f32), row(10.0 * t as f32));
            ffi::eval(&k);
        }
        assert_eq!(
            f32_rows(&warm_k)[..2].to_vec(),
            warm_before,
            "warmup rows kept"
        );

        let full_k = ffi::array_handle_clone(c.keys.as_ref().unwrap());
        ffi::eval(&full_k);
        let full_before = f32_rows(&full_k);
        assert_eq!(full_before, vec![1.0, 2.0, 3.0, 4.0]);
        // Steady state overwrites slot 0 (token 1): must not reach the snapshot.
        let (k, _) = c.update_and_fetch(row(5.0), row(50.0));
        assert_eq!(f32_rows(&k), vec![5.0, 2.0, 3.0, 4.0]);
        assert_eq!(f32_rows(&full_k), full_before, "wrapped overwrite copied");
    }

    /// A prompt-cache snapshot taken in steady state keeps its rows when the
    /// next token overwrites a ring slot (#2052). The snapshot is what
    /// `ModelStateSnapshot::push_tensor` captures: a lazy copy of the live
    /// keys array, not yet evaluated when the next write runs. A backend
    /// that donates the keys buffer to that write while the copy still
    /// references the array (ROCm before #2052) writes the new token into
    /// the snapshot.
    #[test]
    fn rotating_steady_state_snapshot_survives_the_next_wrap_write() {
        if !ffi::default_device_is_gpu() {
            return;
        }
        let mut c = RotatingKVCache::new(4);
        // Token 5 is the first steady-state write; it leaves the keys in a
        // buffer nothing else shares.
        for t in 1..=5 {
            let (k, _) = c.update_and_fetch(row(t as f32), row(10.0 * t as f32));
            ffi::eval(&k);
        }
        let mut snap = crate::generate::ModelStateSnapshot::new("test", 5);
        snap.push_tensor("k", c.keys.as_ref().unwrap());
        snap.push_tensor("v", c.values.as_ref().unwrap());
        // Token 6 overwrites slot 1 (token 2), which the snapshot still holds.
        let (k, v) = c.update_and_fetch(row(6.0), row(60.0));
        assert_eq!(f32_rows(&k), vec![5.0, 6.0, 3.0, 4.0]);
        assert_eq!(f32_rows(&v), vec![50.0, 60.0, 30.0, 40.0]);
        assert_eq!(
            f32_rows(snap.tensor("k").unwrap()),
            vec![5.0, 2.0, 3.0, 4.0],
            "snapshot keys kept token 2"
        );
        assert_eq!(
            f32_rows(snap.tensor("v").unwrap()),
            vec![50.0, 20.0, 30.0, 40.0],
            "snapshot values kept token 2"
        );
    }

    /// The `MLXCEL_DIAG_SKIP_DECODE_KV_WRITE` path returns exactly the live
    /// window a normal fetch of the same cache would, and writes nothing.
    #[test]
    fn live_window_without_write_matches_the_cache_and_leaves_it_unchanged() {
        let to_f32 = |arr: &MlxArray| {
            ffi::eval(arr);
            ffi::array_to_raw_bytes(arr)
                .chunks_exact(4)
                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<f32>>()
        };
        let mut cache = KVCache::new();
        let (k, v) = cache.update_and_fetch(
            ffi::from_slice_f32(&[1.0, 2.0, 3.0], &[1, 1, 3, 1]),
            ffi::from_slice_f32(&[10.0, 20.0, 30.0], &[1, 1, 3, 1]),
        );
        let (wk, wv) = cache.live_window_without_write();
        assert_eq!(cache.offset, 3, "nothing is written or advanced");
        assert_eq!(ffi::array_shape(&wk), vec![1, 1, 3, 1]);
        assert_eq!(to_f32(&wk), to_f32(&k));
        assert_eq!(to_f32(&wv), to_f32(&v));
    }

    #[test]
    fn kv_cache_trim_clears_storage_when_fully_rewound() {
        let mut cache = KVCache::new();
        let keys = ffi::from_slice_f32(&[1.0, 2.0], &[1, 1, 2, 1]);
        let values = ffi::from_slice_f32(&[3.0, 4.0], &[1, 1, 2, 1]);
        cache.update(keys, values);

        assert_eq!(cache.seq_len(), 2);
        assert!(!cache.is_empty());
        assert_eq!(cache.trim(5), 2);
        assert_eq!(cache.seq_len(), 0);
        assert!(cache.is_empty());
    }

    /// #678 repro at the cache layer: every suspect prefill shape (single-pass
    /// over-window, chunked at the window size, chunked with an oversized
    /// first chunk) followed by a stretch of decode steps must always expose
    /// exactly the last `min(offset, max_size)` positions, with K/V pairs
    /// aligned. Keys carry their logical position and values carry 10x that
    /// position, so any stale slot, wrong window, or K/V misalignment is
    /// directly visible.
    #[test]
    #[allow(clippy::single_range_in_vec_init)]
    fn rotating_cache_prefill_shapes_expose_exact_window_through_decode() {
        let to_f32 = |arr: &MlxArray| {
            ffi::eval(arr);
            ffi::array_to_raw_bytes(arr)
                .chunks_exact(4)
                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>()
        };
        let tokens = |range: std::ops::Range<i32>| {
            let k: Vec<f32> = range.clone().map(|p| p as f32).collect();
            let v: Vec<f32> = range.clone().map(|p| (p * 10) as f32).collect();
            let n = k.len() as i32;
            (
                ffi::from_slice_f32(&k, &[1, 1, n, 1]),
                ffi::from_slice_f32(&v, &[1, 1, n, 1]),
            )
        };

        let max = 8;
        for (name, chunks) in [
            ("single-pass-12", vec![0..12]),
            ("chunked-8+5", vec![0..8, 8..13]),
            ("chunked-12+5", vec![0..12, 12..17]),
            ("chunked-8+8+3", vec![0..8, 8..16, 16..19]),
            ("chunked-3+3+3", vec![0..3, 3..6, 6..9]),
        ] {
            let mut cache = RotatingKVCache::new(max);
            // Reference model of the upstream contract: `physical` tracks the
            // visible temporal length after each operation.
            let mut physical = 0i32;
            let mut next_pos = 0;
            let check = |name: &str,
                         range: &std::ops::Range<i32>,
                         offset: i32,
                         expect_len: i32,
                         fetched_k: &MlxArray,
                         fetched_v: &MlxArray| {
                let k = to_f32(fetched_k);
                let v = to_f32(fetched_v);
                // K/V pair alignment: same permutation on both sides.
                for (kk, vv) in k.iter().zip(&v) {
                    assert_eq!(
                        *vv,
                        kk * 10.0,
                        "{name}: K/V misaligned after feeding {range:?}: k={k:?} v={v:?}"
                    );
                }
                let mut got: Vec<i32> = k.iter().map(|x| *x as i32).collect();
                got.sort_unstable();
                let expect: Vec<i32> = (offset - expect_len..offset).collect();
                assert_eq!(
                    got, expect,
                    "{name}: wrong exposed window after feeding {range:?} (offset {offset})"
                );
            };

            for range in chunks {
                let s = range.len() as i32;
                // Upstream `_update_concat`: keep at most `max - 1` prior
                // tokens, append all `s` new ones, return the concatenation.
                physical = if physical == 0 {
                    s
                } else {
                    let trim = (physical - max + 1).max(0);
                    (physical - trim) + s
                };
                let (k, v) = tokens(range.clone());
                let (fk, fv) = cache.update_and_fetch(k, v);
                next_pos = range.end;
                check(name, &range, cache.offset, physical, &fk, &fv);
            }
            for _ in 0..2 * max {
                // Upstream `_update_in_place`: an oversized buffer is trimmed
                // back to `max` before the ring write.
                physical = physical.min(max);
                let range = next_pos..next_pos + 1;
                let (k, v) = tokens(range.clone());
                let (fk, fv) = cache.update_and_fetch(k, v);
                next_pos = range.end;
                let expect_len = cache.offset.min(physical);
                check(name, &range, cache.offset, expect_len, &fk, &fv);
            }
        }
    }

    #[test]
    fn rotating_cache_multi_token_append_after_trim_uses_visible_prefix() {
        let mut cache = RotatingKVCache::new(16);
        let keys = ffi::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4, 1]);
        let values = ffi::from_slice_f32(&[10.0, 20.0, 30.0, 40.0], &[1, 1, 4, 1]);
        let _ = cache.update_and_fetch(keys, values);

        assert_eq!(cache.offset, 4);
        assert_eq!(cache.idx, 4);
        assert_eq!(cache.seq_len(), 4);

        // Speculative rollback rewinds the logical write point but leaves
        // the backing allocation intact, matching upstream rotating-cache
        // semantics.
        assert_eq!(cache.trim(3), 3);
        assert_eq!(cache.offset, 1);
        assert_eq!(cache.idx, 1);
        assert_eq!(cache.seq_len(), 4);

        let new_keys = ffi::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], &[1, 1, 4, 1]);
        let new_values = ffi::from_slice_f32(&[50.0, 60.0, 70.0, 80.0], &[1, 1, 4, 1]);
        let (visible_keys, visible_values) = cache.update_and_fetch(new_keys, new_values);

        assert_eq!(cache.offset, 5);
        assert_eq!(cache.idx, 5);
        assert_eq!(ffi::array_shape(&visible_keys), vec![1, 1, 5, 1]);
        assert_eq!(ffi::array_shape(&visible_values), vec![1, 1, 5, 1]);

        let to_f32 = |arr: &MlxArray| {
            ffi::eval(arr);
            ffi::array_to_raw_bytes(arr)
                .chunks_exact(4)
                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>()
        };
        assert_eq!(to_f32(&visible_keys), vec![1.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(to_f32(&visible_values), vec![10.0, 50.0, 60.0, 70.0, 80.0]);
    }

    #[test]
    fn rotating_cache_speculative_buffer_preserves_temporal_prefix() {
        let mut cache = RotatingKVCache::new(4);
        cache
            .enable_speculative_buffer(2)
            .expect("fp16 rotating cache supports speculative buffering");

        let token = |x: f32| ffi::from_slice_f32(&[x], &[1, 1, 1, 1]);
        let mut visible = None;
        for i in 1..=6 {
            let (keys, _) = cache.update_and_fetch(token(i as f32), token((i * 10) as f32));
            visible = Some(keys);
        }

        let to_f32 = |arr: &MlxArray| {
            ffi::eval(arr);
            ffi::array_to_raw_bytes(arr)
                .chunks_exact(4)
                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>()
        };

        let visible = visible.expect("updates produced a visible prefix");
        assert_eq!(cache.get_offset(), 6);
        assert_eq!(cache.buffer_write_idx(), 6);
        assert_eq!(ffi::array_shape(&visible), vec![1, 1, 6, 1]);
        assert_eq!(to_f32(&visible), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        // The first overflow past `max_size + buffer_size` compacts the
        // prefix instead of ring-wrapping, so the returned state stays in
        // chronological order and rollback can safely rewind from the tail.
        let (visible, _) = cache.update_and_fetch(token(7.0), token(70.0));
        assert_eq!(cache.get_offset(), 7);
        assert_eq!(cache.buffer_write_idx(), 4);
        assert_eq!(ffi::array_shape(&visible), vec![1, 1, 4, 1]);
        assert_eq!(to_f32(&visible), vec![4.0, 5.0, 6.0, 7.0]);

        assert_eq!(cache.trim(2), 2);
        let new_keys = ffi::from_slice_f32(&[8.0, 9.0], &[1, 1, 2, 1]);
        let new_values = ffi::from_slice_f32(&[80.0, 90.0], &[1, 1, 2, 1]);
        let (visible, _) = cache.update_and_fetch(new_keys, new_values);
        assert_eq!(cache.get_offset(), 7);
        assert_eq!(cache.buffer_write_idx(), 4);
        assert_eq!(to_f32(&visible), vec![4.0, 5.0, 8.0, 9.0]);
    }

    #[test]
    fn rotating_cache_speculative_buffer_conversion_keeps_last_window() {
        let mut cache = RotatingKVCache::new(4);
        let keys = ffi::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 1, 6, 1]);
        let values = ffi::from_slice_f32(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], &[1, 1, 6, 1]);
        let _ = cache.update_and_fetch(keys, values);

        cache
            .enable_speculative_buffer(2)
            .expect("fp16 rotating cache supports speculative buffering");

        let token = |x: f32| ffi::from_slice_f32(&[x], &[1, 1, 1, 1]);
        let (visible, _) = cache.update_and_fetch(token(7.0), token(70.0));
        let to_f32 = |arr: &MlxArray| {
            ffi::eval(arr);
            ffi::array_to_raw_bytes(arr)
                .chunks_exact(4)
                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>()
        };

        assert_eq!(cache.get_offset(), 7);
        assert_eq!(cache.buffer_write_idx(), 5);
        assert_eq!(ffi::array_shape(&visible), vec![1, 1, 5, 1]);
        assert_eq!(to_f32(&visible), vec![3.0, 4.0, 5.0, 6.0, 7.0]);
    }

    #[test]
    fn rotating_cache_speculative_buffer_conversion_reorders_wrapped_ring() {
        let mut cache = RotatingKVCache::new(4);
        let token = |x: f32| ffi::from_slice_f32(&[x], &[1, 1, 1, 1]);
        for i in 1..=6 {
            cache.update_and_fetch(token(i as f32), token((i * 10) as f32));
        }
        assert_eq!(cache.get_offset(), 6);
        assert_eq!(cache.buffer_write_idx(), 2);

        cache
            .enable_speculative_buffer(2)
            .expect("fp16 rotating cache supports speculative buffering");
        let (visible, _) = cache.update_and_fetch(token(7.0), token(70.0));
        let to_f32 = |arr: &MlxArray| {
            ffi::eval(arr);
            ffi::array_to_raw_bytes(arr)
                .chunks_exact(4)
                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>()
        };

        assert_eq!(cache.get_offset(), 7);
        assert_eq!(cache.buffer_write_idx(), 5);
        assert_eq!(to_f32(&visible), vec![3.0, 4.0, 5.0, 6.0, 7.0]);
    }

    // `trim_front` drops the oldest `n` tokens from a KVCache's
    // live window so the server scheduler can enforce a `--max-kv-size`
    // bound on otherwise unbounded plain `KVCache` instances.
    //
    // CRITICAL: `self.offset` is the monotonic RoPE position and **never**
    // decreases. `trim_front` advances `self.live_start` instead. The tests
    // below assert the post-trim invariant pair `(offset, live_start)` so a
    // future regression to "decrement offset on trim" (which silently breaks
    // RoPE relative positions) is caught immediately. See
    // [`KVCache::trim_front`] doc-comment for the full position invariant.
    #[test]
    fn kv_cache_trim_front_drops_oldest_entries_fp16() {
        // Helper: read an MlxArray as Vec<f32>. Uses the same astype +
        // raw-bytes pattern as `flatten_fp32` in `turbo_tests.rs` so cache
        // tests stay independent of the FFI surface beyond the slice helpers
        // already exercised here.
        fn read_f32(arr: &ffi::MlxArray) -> Vec<f32> {
            let a = ffi::astype(arr, dtype::FLOAT32);
            ffi::eval(&a);
            ffi::array_to_raw_bytes(&a)
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        let mut cache = KVCache::new();
        let keys = ffi::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4, 1]);
        let values = ffi::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], &[1, 1, 4, 1]);
        cache.update(keys, values);
        assert_eq!(cache.seq_len(), 4);
        assert_eq!(cache.offset, 4);
        assert_eq!(cache.live_start, 0);

        // Drop the two oldest tokens; the visible window must keep the
        // tail (tokens 3, 4 for keys / 7, 8 for values).
        assert_eq!(cache.trim_front(2), 2);
        assert_eq!(cache.seq_len(), 2);
        // RoPE invariant: monotonic offset is unchanged after trim.
        assert_eq!(cache.offset, 4);
        // The dropped tokens are accounted for by advancing the live
        // window start, not by rolling back the monotonic offset.
        assert_eq!(cache.live_start, 2);
        assert_eq!(cache.live_len(), 2);

        let k_data = read_f32(cache.keys.as_ref().unwrap());
        let v_data = read_f32(cache.values.as_ref().unwrap());
        assert_eq!(k_data, vec![3.0, 4.0]);
        assert_eq!(v_data, vec![7.0, 8.0]);
    }

    /// Regression lock for the INT8 per-token scale fix (issue #635).
    ///
    /// `update_and_fetch` in `KVCacheMode::Int8` must dequantize each token
    /// back to within one quantization step (`absmax / 127`) of the original
    /// FP16 value. The earlier `maximum(scale, 1.0)` guard clamped every
    /// per-token scale up to a floor of 1.0, which for the usual KV magnitude
    /// range (per-token absmax well below 127) collapsed quantization into
    /// round-to-nearest-integer and produced errors on the order of the values
    /// themselves. This test fails hard under that old behaviour and passes
    /// with the corrected zero-only guard.
    #[test]
    fn int8_kv_fetch_recovers_values_within_one_quant_step() {
        fn read_f32(arr: &ffi::MlxArray) -> Vec<f32> {
            let a = ffi::astype(arr, dtype::FLOAT32);
            ffi::eval(&a);
            ffi::array_to_raw_bytes(&a)
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        // Two real-magnitude tokens plus one all-zero token (exercises the
        // divide-by-zero guard). Shape [B=1, H=1, T=3, D=4].
        let k_vals = [
            0.30_f32, -1.20, 2.50, -0.80, // absmax 2.50
            4.10, -3.30, 0.05, 1.90, // absmax 4.10
            0.00, 0.00, 0.00, 0.00, // all-zero token
        ];
        let v_vals = [
            -5.60_f32, 0.90, 3.10, -2.20, // absmax 5.60
            0.15, -0.45, 0.60, -0.30, // absmax 0.60 (sub-unit: old bug hits hardest)
            0.00, 0.00, 0.00, 0.00,
        ];
        let mut cache = KVCache::new_with_mode(KVCacheMode::Int8);
        let keys = ffi::from_slice_f32(&k_vals, &[1, 1, 3, 4]);
        let values = ffi::from_slice_f32(&v_vals, &[1, 1, 3, 4]);
        let (k_out, v_out) = cache.update_and_fetch(keys, values);
        let k_deq = read_f32(&k_out);
        let v_deq = read_f32(&v_out);
        assert_eq!(k_deq.len(), 12);
        assert_eq!(v_deq.len(), 12);

        // Per-token absmax -> quantization step; every coordinate must land
        // within one step (rounding error is at most half a step, FP16
        // storage of the scale adds a little slack).
        let check = |orig: &[f32], deq: &[f32], side: &str| {
            for (t, (o_chunk, d_chunk)) in orig.chunks_exact(4).zip(deq.chunks_exact(4)).enumerate()
            {
                let absmax = o_chunk.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
                // Tolerance: one quantization step, with a small FP16 slack
                // floor for the all-zero token where the step is 0.
                let tol = (absmax / 127.0) * 1.05 + 1e-3;
                for (i, (&o, &d)) in o_chunk.iter().zip(d_chunk).enumerate() {
                    assert!(
                        (o - d).abs() <= tol,
                        "{side} token {t} coord {i}: |{o} - {d}| = {} exceeds one \
                         quant step {tol} (absmax {absmax})",
                        (o - d).abs()
                    );
                }
            }
        };
        check(&k_vals, &k_deq, "key");
        check(&v_vals, &v_deq, "value");
    }

    /// INT8 + `--max-kv-size` front-trim interaction on the single-stream
    /// path (issue #635 server-integration concern). Trimming must slice the
    /// INT8 buffers *and* their scale sidecars in lockstep, so the
    /// dequantized visible window after a trim is bit-identical to the
    /// dequantized tail before the trim.
    #[test]
    fn int8_kv_trim_front_then_fetch_matches_untrimmed_tail() {
        fn read_f32(arr: &ffi::MlxArray) -> Vec<f32> {
            let a = ffi::astype(arr, dtype::FLOAT32);
            ffi::eval(&a);
            ffi::array_to_raw_bytes(&a)
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        // Four tokens, D=2. Distinct per-token magnitudes so a scale mix-up
        // during the trim would corrupt the recovered values.
        let k_vals = [0.5_f32, -1.5, 2.0, -0.5, -3.0, 1.0, 0.25, -0.75];
        let v_vals = [1.0_f32, -2.0, 0.5, -1.0, 4.0, -0.5, -0.125, 0.375];

        // Reference: quantize all four, fetch, keep the dequantized tail
        // (tokens 2 and 3) for later comparison.
        let mut reference = KVCache::new_with_mode(KVCacheMode::Int8);
        let (rk, rv) = reference.update_and_fetch(
            ffi::from_slice_f32(&k_vals, &[1, 1, 4, 2]),
            ffi::from_slice_f32(&v_vals, &[1, 1, 4, 2]),
        );
        let rk_full = read_f32(&rk);
        let rv_full = read_f32(&rv);
        let rk_tail = rk_full[4..].to_vec(); // tokens 2,3 -> 4 floats
        let rv_tail = rv_full[4..].to_vec();

        // Trimmed cache: same prefill, then drop the two oldest tokens.
        let mut cache = KVCache::new_with_mode(KVCacheMode::Int8);
        cache.update(
            ffi::from_slice_f32(&k_vals, &[1, 1, 4, 2]),
            ffi::from_slice_f32(&v_vals, &[1, 1, 4, 2]),
        );
        assert_eq!(cache.trim_front(2), 2, "INT8 front-trim must drop 2 tokens");
        assert_eq!(cache.live_len(), 2);
        // Monotonic offset stays put (RoPE invariant); only live_start moved.
        assert_eq!(cache.offset, 4);
        assert_eq!(cache.live_start, 2);

        // A zero-length new write just re-fetches the visible window.
        let ks = cache.key_scales.as_ref().expect("int8 key scales present");
        let vs = cache.val_scales.as_ref().expect("int8 val scales present");
        // Scale sidecars were sliced to the live window too.
        assert_eq!(ffi::array_shape(ks)[2], 2, "key scales trimmed to live len");
        assert_eq!(ffi::array_shape(vs)[2], 2, "val scales trimmed to live len");

        let k_int8 = cache.keys.as_ref().unwrap();
        let v_int8 = cache.values.as_ref().unwrap();
        let deq_k = read_f32(&dequantize(
            &ffi::slice(k_int8, &[0, 0, 0, 0], &[1, 1, 2, 2]),
            ks,
        ));
        let deq_v = read_f32(&dequantize(
            &ffi::slice(v_int8, &[0, 0, 0, 0], &[1, 1, 2, 2]),
            vs,
        ));
        assert_eq!(
            deq_k, rk_tail,
            "trimmed INT8 keys must match the untrimmed dequantized tail"
        );
        assert_eq!(
            deq_v, rv_tail,
            "trimmed INT8 values must match the untrimmed dequantized tail"
        );
    }

    /// Reproduction + regression for the INT8 `--max-kv-size` trim path
    /// (issue #635). Mirrors the server scenario: a prefill that grows the
    /// buffer past the `step` boundary, a front-trim to the cap, then several
    /// decode-step appends, then a fetch. The dequantized INT8 visible window
    /// must track the known-correct FP16 window (within one quant step per
    /// token). A divergence here is what produced degenerate server output
    /// under `--kv-cache-mode int8 --max-kv-size N` on prompts exceeding N.
    #[test]
    fn int8_kv_prefill_grow_trim_then_decode_tracks_fp16() {
        fn read_f32(arr: &ffi::MlxArray) -> Vec<f32> {
            let a = ffi::astype(arr, dtype::FLOAT32);
            ffi::eval(&a);
            ffi::array_to_raw_bytes(&a)
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        // Deterministic per-token K/V with distinct magnitudes. head_dim = 2.
        let tok = |i: i32| -> (Vec<f32>, Vec<f32>) {
            let f = i as f32;
            (
                vec![0.5 + 0.3 * f, -1.0 - 0.2 * f],
                vec![-0.75 - 0.1 * f, 1.25 + 0.15 * f],
            )
        };
        let build = |ids: &[i32]| -> (UniquePtr<ffi::MlxArray>, UniquePtr<ffi::MlxArray>) {
            let mut k = Vec::new();
            let mut v = Vec::new();
            for &i in ids {
                let (kt, vt) = tok(i);
                k.extend_from_slice(&kt);
                v.extend_from_slice(&vt);
            }
            let t = ids.len() as i32;
            (
                ffi::from_slice_f32(&k, &[1, 1, t, 2]),
                ffi::from_slice_f32(&v, &[1, 1, t, 2]),
            )
        };

        // Drive both an FP16 (reference) and INT8 cache through the identical
        // prefill -> trim -> decode sequence with a small step so the buffer
        // regrows, exactly as the server chunked prefill does at scale.
        let run = |mode: KVCacheMode| -> (Vec<f32>, Vec<f32>) {
            let mut cache = KVCache::new_with_mode(mode);
            cache.step = 4; // force regrow across the 6-token prefill
            let (pk, pv) = build(&[0, 1, 2, 3, 4, 5]);
            cache.update(pk, pv);
            assert_eq!(cache.live_len(), 6);
            // Cap the live window at 4 (drop the 2 oldest): keep tokens 2..=5.
            assert_eq!(cache.trim_front(2), 2);
            assert_eq!(cache.live_len(), 4);
            // Two decode appends (tokens 6, 7); each is a single-token update.
            for id in [6, 7] {
                let (dk, dv) = build(&[id]);
                cache.update(dk, dv);
            }
            // Visible window is now tokens 2..=7.
            let (k, v) = cache.update_and_fetch(build(&[8]).0, build(&[8]).1);
            (read_f32(&k), read_f32(&v))
        };

        let (fp_k, fp_v) = run(KVCacheMode::Fp16);
        let (i8_k, i8_v) = run(KVCacheMode::Int8);
        // After the final fetch (which also appended token 8) the visible
        // window is tokens 2..=8 -> 7 tokens x 2 coords = 14 values.
        assert_eq!(fp_k.len(), 14, "fp16 visible window size");
        assert_eq!(i8_k.len(), fp_k.len(), "int8 window size matches fp16");
        assert_eq!(i8_v.len(), fp_v.len());

        let check = |reference: &[f32], quant: &[f32], side: &str| {
            for (t, (r_chunk, q_chunk)) in reference
                .chunks_exact(2)
                .zip(quant.chunks_exact(2))
                .enumerate()
            {
                let absmax = r_chunk.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
                let tol = (absmax / 127.0) * 1.1 + 2e-3;
                for (i, (&r, &q)) in r_chunk.iter().zip(q_chunk).enumerate() {
                    assert!(
                        (r - q).abs() <= tol,
                        "{side} visible token {t} coord {i}: int8 {q} vs fp16 {r} \
                         differ by {} > one quant step {tol}",
                        (r - q).abs()
                    );
                }
            }
        };
        check(&fp_k, &i8_k, "key");
        check(&fp_v, &i8_v, "value");
    }

    #[test]
    fn kv_cache_trim_front_clears_buffers_when_dropping_all_entries() {
        let mut cache = KVCache::new();
        let keys = ffi::from_slice_f32(&[1.0, 2.0], &[1, 1, 2, 1]);
        let values = ffi::from_slice_f32(&[3.0, 4.0], &[1, 1, 2, 1]);
        cache.update(keys, values);

        assert_eq!(cache.trim_front(2), 2);
        // Live window is empty but the monotonic position is preserved.
        assert_eq!(cache.live_len(), 0);
        assert_eq!(cache.offset, 2);
        assert_eq!(cache.live_start, 2);
        // On-device buffers are reset to free memory.
        assert!(cache.keys.is_none());
        assert!(cache.values.is_none());
        // `is_empty` reports `false` because the monotonic offset is non-zero
        // — this is load-bearing for the dense fused-causal-prefill fast
        // path in `Llama3Attention` which hard-codes RoPE to `[0, l)` and
        // therefore must not re-engage on a post-trim cache where the next
        // Q is rotated at a non-zero position.
        assert!(!cache.is_empty());
    }

    #[test]
    fn kv_cache_trim_front_clamps_negative_and_zero() {
        let mut cache = KVCache::new();
        let keys = ffi::from_slice_f32(&[1.0, 2.0], &[1, 1, 2, 1]);
        let values = ffi::from_slice_f32(&[3.0, 4.0], &[1, 1, 2, 1]);
        cache.update(keys, values);

        assert_eq!(cache.trim_front(0), 0);
        assert_eq!(cache.trim_front(-5), 0);
        // Original window is preserved; live_start is still 0.
        assert_eq!(cache.offset, 2);
        assert_eq!(cache.live_start, 0);
        assert_eq!(cache.live_len(), 2);
    }

    #[test]
    fn kv_cache_trim_front_clamps_to_live_len_when_n_exceeds_size() {
        let mut cache = KVCache::new();
        let keys = ffi::from_slice_f32(&[1.0, 2.0, 3.0], &[1, 1, 3, 1]);
        let values = ffi::from_slice_f32(&[4.0, 5.0, 6.0], &[1, 1, 3, 1]);
        cache.update(keys, values);

        // Requesting more than the live size clamps and clears the live
        // window. Monotonic `offset` stays at 3; `live_start` jumps to 3.
        assert_eq!(cache.trim_front(10), 3);
        assert_eq!(cache.offset, 3);
        assert_eq!(cache.live_start, 3);
        assert_eq!(cache.live_len(), 0);
        // Buffers freed (live window empty); `is_empty()` is still false
        // because the monotonic offset is non-zero.
        assert!(cache.keys.is_none());
        assert!(!cache.is_empty());
    }

    #[test]
    fn kv_cache_trim_front_is_noop_for_turbo_modes() {
        // Turbo modes maintain per-token rotation state in sidecars
        // (`turbo_params`, `v_packed`, `v_norms`, …); head-trim is
        // unsupported and must be a safe no-op. `--max-kv-size` is
        // documented as incompatible with Turbo KV quantization in v1.
        // `live_start` must stay at `0` for these modes so the Turbo fetch
        // paths that still slice `[0..self.offset]` continue to be correct.
        let mut cache = KVCache::new();
        cache.mode = KVCacheMode::Turbo4Asym;
        cache.offset = 5;
        // Fabricate visible offset; no buffers attached because we never
        // call update(). trim_front should refuse and return 0.
        assert_eq!(cache.trim_front(2), 0);
        assert_eq!(cache.offset, 5);
        assert_eq!(cache.live_start, 0);
    }

    // `trim_front` must preserve the RoPE relative-position
    // invariant after the live window is bounded — K at buffer slot `i`
    // was rotated at monotonic position `live_start + i` at write time,
    // and Q for the next decode step is rotated at the *current*
    // monotonic `offset`. A naive `trim_front` that decrements `offset`
    // would shift relative positions by `-n` and silently collapse the
    // model output the moment the cap kicks in.
    //
    // This test exercises the invariant by writing N tokens, trimming `n`,
    // writing one more token, and verifying:
    //  - `cache.offset` is `N + 1` (monotonic, never rolled back).
    //  - `cache.live_start` is `n` (advanced by trim_front).
    //  - `cache.live_len()` is `(N + 1) - n` — the live window is
    //    [trim..N+1] in monotonic-position space.
    //  - The buffer holds the surviving live tokens plus the newest write,
    //    written at slot `(live_len - 1)` (not at slot `offset`).
    #[test]
    fn kv_cache_trim_front_preserves_monotonic_offset_under_subsequent_writes() {
        fn read_f32(arr: &ffi::MlxArray) -> Vec<f32> {
            let a = ffi::astype(arr, dtype::FLOAT32);
            ffi::eval(&a);
            ffi::array_to_raw_bytes(&a)
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        let mut cache = KVCache::new();
        let keys = ffi::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4, 1]);
        let values = ffi::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], &[1, 1, 4, 1]);
        cache.update(keys, values);
        // Drop the two oldest tokens — live window is now [3, 4] / [7, 8].
        assert_eq!(cache.trim_front(2), 2);
        assert_eq!(cache.offset, 4);
        assert_eq!(cache.live_start, 2);
        assert_eq!(cache.live_len(), 2);

        // Write one more token — must land at buffer slot 2 (live_len), not
        // at slot 4 (monotonic offset). After the write `offset` becomes 5
        // and `live_len` becomes 3.
        let new_k = ffi::from_slice_f32(&[9.0], &[1, 1, 1, 1]);
        let new_v = ffi::from_slice_f32(&[10.0], &[1, 1, 1, 1]);
        cache.update(new_k, new_v);
        assert_eq!(cache.offset, 5);
        assert_eq!(cache.live_start, 2);
        assert_eq!(cache.live_len(), 3);

        let k_data = read_f32(cache.keys.as_ref().unwrap());
        let v_data = read_f32(cache.values.as_ref().unwrap());
        // Buffer slots [0, 1, 2] hold the live tokens at monotonic
        // positions [2, 3, 4] respectively.
        assert_eq!(&k_data[..3], &[3.0, 4.0, 9.0]);
        assert_eq!(&v_data[..3], &[7.0, 8.0, 10.0]);
    }

    fn read_seq_f32(arr: &ffi::MlxArray) -> Vec<f32> {
        let a = ffi::astype(arr, dtype::FLOAT32);
        ffi::eval(&a);
        ffi::array_to_raw_bytes(&a)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    // issue #718: the sink-preserving front trim keeps the first `keep`
    // tokens as an attention sink and drops the `n` tokens *after* them,
    // rather than dropping the `n` oldest tokens overall. This mirrors
    // mlx-lm `RotatingKVCache._trim`. Bookkeeping (`offset`, `live_start`,
    // `live_len`) is identical to a plain front trim because exactly `n`
    // tokens are removed either way.
    #[test]
    fn kv_cache_trim_front_keep_sink_retains_prefix_and_tail() {
        let mut cache = KVCache::new();
        // 6 distinct tokens at monotonic positions [0, 6).
        let keys = ffi::from_slice_f32(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], &[1, 1, 6, 1]);
        let values = ffi::from_slice_f32(&[11.0, 21.0, 31.0, 41.0, 51.0, 61.0], &[1, 1, 6, 1]);
        cache.update(keys, values);

        // Keep the first 2 sink tokens, drop the next 2 (positions 2..4),
        // leaving sink [0, 2) ++ tail [4, 6).
        assert_eq!(cache.trim_front_keep_sink(2, 2), 2);
        // Bookkeeping is the plain-front-trim bookkeeping: n tokens removed.
        assert_eq!(cache.offset, 6);
        assert_eq!(cache.live_start, 2);
        assert_eq!(cache.live_len(), 4);

        let k_data = read_seq_f32(cache.keys.as_ref().unwrap());
        let v_data = read_seq_f32(cache.values.as_ref().unwrap());
        // Physical buffer holds the sink prefix then the recent tail: the
        // middle two tokens (30/40, 31/41) are gone, 10/20 and 50/60 remain.
        assert_eq!(&k_data[..4], &[10.0, 20.0, 50.0, 60.0]);
        assert_eq!(&v_data[..4], &[11.0, 21.0, 51.0, 61.0]);

        // A subsequent decode write lands right after the retained window and
        // the fetched attention window is sink ++ recent ++ new token.
        let new_k = ffi::from_slice_f32(&[70.0], &[1, 1, 1, 1]);
        let new_v = ffi::from_slice_f32(&[71.0], &[1, 1, 1, 1]);
        let (fk, fv) = cache.update_and_fetch(new_k, new_v);
        assert_eq!(cache.offset, 7);
        assert_eq!(cache.live_start, 2);
        assert_eq!(cache.live_len(), 5);
        assert_eq!(read_seq_f32(&fk), &[10.0, 20.0, 50.0, 60.0, 70.0]);
        assert_eq!(read_seq_f32(&fv), &[11.0, 21.0, 51.0, 61.0, 71.0]);
    }

    // `keep == 0` (what `trim_front` forwards) must stay byte-identical to
    // the historical plain front trim: drop the `n` oldest tokens outright.
    #[test]
    fn kv_cache_trim_front_keep_sink_zero_matches_plain_front_trim() {
        let build = || {
            let mut c = KVCache::new();
            let k = ffi::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1, 1, 5, 1]);
            let v = ffi::from_slice_f32(&[6.0, 7.0, 8.0, 9.0, 10.0], &[1, 1, 5, 1]);
            c.update(k, v);
            c
        };
        let mut plain = build();
        let mut via_keep = build();
        assert_eq!(plain.trim_front(2), 2);
        assert_eq!(via_keep.trim_front_keep_sink(2, 0), 2);

        assert_eq!(plain.offset, via_keep.offset);
        assert_eq!(plain.live_start, via_keep.live_start);
        assert_eq!(plain.live_len(), via_keep.live_len());
        assert_eq!(
            read_seq_f32(plain.keys.as_ref().unwrap())[..3].to_vec(),
            read_seq_f32(via_keep.keys.as_ref().unwrap())[..3].to_vec(),
        );
        // Plain front trim drops the two oldest tokens, keeping [3, 4, 5].
        assert_eq!(
            read_seq_f32(via_keep.keys.as_ref().unwrap())[..3],
            [3.0, 4.0, 5.0]
        );
    }

    // The sink prefix is stable across repeated trims (the decode steady
    // state under `--max-kv-size`): the first `keep` slots never move while
    // the recent window slides forward one token at a time.
    #[test]
    fn kv_cache_trim_front_keep_sink_prefix_stable_across_repeated_trims() {
        let mut cache = KVCache::new();
        let keys = ffi::from_slice_f32(&[10.0, 20.0, 30.0, 40.0, 50.0], &[1, 1, 5, 1]);
        let values = ffi::from_slice_f32(&[10.0, 20.0, 30.0, 40.0, 50.0], &[1, 1, 5, 1]);
        cache.update(keys, values);

        // Cap the live window at 4 with a 2-token sink: drop 1 -> [10,20,40,50].
        assert_eq!(cache.trim_front_keep_sink(1, 2), 1);
        assert_eq!(
            read_seq_f32(cache.keys.as_ref().unwrap())[..4],
            [10.0, 20.0, 40.0, 50.0]
        );

        // Append a token, then re-cap: sink [10,20] must survive again.
        let nk = ffi::from_slice_f32(&[60.0], &[1, 1, 1, 1]);
        let nv = ffi::from_slice_f32(&[60.0], &[1, 1, 1, 1]);
        cache.update(nk, nv);
        assert_eq!(cache.trim_front_keep_sink(1, 2), 1);
        let (fk, _) = cache.update_and_fetch(
            ffi::from_slice_f32(&[70.0], &[1, 1, 1, 1]),
            ffi::from_slice_f32(&[70.0], &[1, 1, 1, 1]),
        );
        // Window = sink [10,20] ++ recent tail; the sink prefix is unchanged.
        let win = read_seq_f32(&fk);
        assert_eq!(win[..2], [10.0, 20.0]);
    }

    // INT8: the scale sidecars must be sliced in lockstep with the quantized
    // K/V buffers under a sink-preserving trim, so the dequantized visible
    // window keeps tracking the reference tokens.
    #[test]
    fn kv_cache_trim_front_keep_sink_int8_slices_scales_in_lockstep() {
        let mut cache = KVCache::new();
        cache.mode = KVCacheMode::Int8;
        // 6 tokens, 2-dim so per-token absmax scales differ per token.
        let k = ffi::from_slice_f32(
            &[1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0, 0.0, 6.0, 0.0],
            &[1, 1, 6, 2],
        );
        let v = ffi::from_slice_f32(
            &[1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0, 0.0, 6.0, 0.0],
            &[1, 1, 6, 2],
        );
        cache.update(k, v);

        // Sink [0,2) ++ tail [4,6): keep tokens {1,2,5,6}.
        assert_eq!(cache.trim_front_keep_sink(2, 2), 2);
        assert_eq!(cache.live_len(), 4);

        let (fk, _fv) = cache.update_and_fetch(
            ffi::from_slice_f32(&[7.0, 0.0], &[1, 1, 1, 2]),
            ffi::from_slice_f32(&[7.0, 0.0], &[1, 1, 1, 2]),
        );
        // Dequantized first coord of each visible token should track
        // {1, 2, 5, 6, 7} within one INT8 quant step (scales sliced with the
        // data, not left stale).
        let deq = read_seq_f32(&fk);
        let first_coords: Vec<f32> = deq.chunks_exact(2).map(|c| c[0]).collect();
        let expected = [1.0_f32, 2.0, 5.0, 6.0, 7.0];
        assert_eq!(first_coords.len(), expected.len());
        for (got, want) in first_coords.iter().zip(expected.iter()) {
            let tol = (want.abs() / 127.0) * 1.1 + 2e-3;
            assert!(
                (got - want).abs() <= tol,
                "int8 sink-trim visible token {want} recovered as {got} (tol {tol})"
            );
        }
    }

    // correctness regression test — RoPE relative-position
    // invariant under `--max-kv-size`.
    //
    // Builds two caches that should produce identical attention outputs:
    //
    //   - **Reference**: a fresh cache holding M tokens, with Q at
    //     monotonic position `M` attending over K rotated at positions
    //     `[0, M)`.
    //   - **Capped**:  a cache that wrote N + M tokens and then trimmed
    //     the oldest N. The surviving live window holds the same `M`
    //     pre-rotation inputs but rotated at monotonic positions
    //     `[N, N + M)`. Q is rotated at monotonic position `N + M`.
    //
    // Both setups see the **same relative positions** between Q and each K
    // (`[M, M-1, ..., 1]`) because RoPE is a function of `q_pos - k_pos`
    // and the absolute base `N` cancels. The attention outputs must
    // therefore match within FP16 round-off.
    //
    // The pre-fix `trim_front` decremented `cache.offset` by N, which
    // shifted Q's rotation position from `N + M` down to `M`. K vectors
    // in the buffer were still rotated at their *original* monotonic
    // positions `[N, N + M)`, so attention saw relative positions
    // `[M - N, M - N - 1, ..., 1 - N]` — wrong sign at the head of the
    // window, wrong magnitude everywhere. This test fails noisily on that
    // regression (the RMS would be well above 0.1).
    #[test]
    fn kv_cache_trim_front_preserves_rope_relative_positions_under_attention() {
        use crate as mlxcel_core;
        // Tiny shapes — keep this test cheap so it can run on CI.
        // [B, H, T, D] = [1, 1, M, head_dim]. head_dim must be even for RoPE.
        const N: i32 = 3;
        const M: i32 = 4;
        const HEAD_DIM: i32 = 8;
        let scale = 1.0_f32 / (HEAD_DIM as f32).sqrt();

        // Helper: fixed pseudo-random K/V/Q vectors for a single token at
        // the given seed. Deterministic so two callers produce identical
        // pre-rotation inputs (the load-bearing property of this test).
        fn unit_token(seed: u32) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
            // [1, 1, 1, HEAD_DIM] -- one token, one batch, one KV head.
            let k_data: Vec<f32> = (0..HEAD_DIM as u32)
                .map(|i| ((seed.wrapping_mul(7919).wrapping_add(i)) as f32 * 1.0e-3).sin())
                .collect();
            let v_data: Vec<f32> = (0..HEAD_DIM as u32)
                .map(|i| ((seed.wrapping_mul(7901).wrapping_add(i)) as f32 * 1.0e-3).cos())
                .collect();
            (
                ffi::from_slice_f32(&k_data, &[1, 1, 1, HEAD_DIM]),
                ffi::from_slice_f32(&v_data, &[1, 1, 1, HEAD_DIM]),
            )
        }

        // Apply rotation to a single-token K at `rope_pos`. Uses the same
        // `fast_rope` primitive every dense model goes through, so this
        // exercises the production path end-to-end.
        fn rotate_at(arr: &MlxArray, rope_pos: i32) -> UniquePtr<MlxArray> {
            mlxcel_core::fast_rope(arr, HEAD_DIM, false, 10_000.0, 1.0, rope_pos)
        }

        // Read an MlxArray (post-eval) to FP32 for RMS comparison.
        fn to_f32(arr: &MlxArray) -> Vec<f32> {
            let a = ffi::astype(arr, dtype::FLOAT32);
            ffi::eval(&a);
            ffi::array_to_raw_bytes(&a)
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        // The same `M` pre-rotation K/V inputs feed both caches. Seeds are
        // chosen so the rotated K/V is non-trivial (avoids degenerate
        // all-zero attention outputs that would mask a regression).
        let live_seeds: Vec<u32> = (0..M as u32).map(|i| 1_000 + i).collect();

        // ──────────────────────────────────────────────────────────────
        // Reference: a fresh cache holding M tokens at positions [0, M).
        let mut cache_ref = KVCache::new();
        for (i, &seed) in live_seeds.iter().enumerate() {
            let (k, v) = unit_token(seed);
            // Write at monotonic position `i`.
            let k_rot = rotate_at(&k, i as i32);
            cache_ref.update(k_rot, v);
        }
        assert_eq!(cache_ref.offset, M);
        assert_eq!(cache_ref.live_start, 0);

        // Q for the next decode step (a single fixed Q vector rotated at
        // monotonic position `M`).
        let (q_unrot, _) = unit_token(42);
        let q_ref = rotate_at(&q_unrot, M);
        let (k_ref, v_ref) = cache_ref.update_and_fetch(
            rotate_at(&unit_token(99).0, M),
            unit_token(99).1, // V is not rotated
        );
        // Recover the M live K/V (we wrote M+1 tokens; for attention parity
        // we only care that the slice consumed by attention is consistent
        // between ref and capped).
        let out_ref = mlxcel_core::causal_attention(&q_ref, &k_ref, &v_ref, scale, 0.0, 0);
        let out_ref_f32 = to_f32(&out_ref);

        // ──────────────────────────────────────────────────────────────
        // Capped: write N filler tokens at positions [0, N), then the same
        // M live tokens at positions [N, N + M), then trim the oldest N.
        let mut cache_cap = KVCache::new();
        for i in 0..N as u32 {
            // Filler seeds disjoint from `live_seeds` so the filler K/V
            // cannot accidentally line up with the trimmed window.
            let (k, v) = unit_token(50_000 + i);
            let k_rot = rotate_at(&k, i as i32);
            cache_cap.update(k_rot, v);
        }
        for (i, &seed) in live_seeds.iter().enumerate() {
            let (k, v) = unit_token(seed);
            let rope_pos = N + i as i32;
            let k_rot = rotate_at(&k, rope_pos);
            cache_cap.update(k_rot, v);
        }
        assert_eq!(cache_cap.offset, N + M);
        assert_eq!(cache_cap.live_start, 0);

        // Trim the oldest N tokens. Post-trim:
        //   offset = N + M (monotonic, unchanged — load-bearing for RoPE)
        //   live_start = N
        //   live_len = M
        // K @ buffer slot i was rotated at monotonic position `N + i`.
        assert_eq!(cache_cap.trim_front(N), N);
        assert_eq!(cache_cap.offset, N + M);
        assert_eq!(cache_cap.live_start, N);
        assert_eq!(cache_cap.live_len(), M);

        // Q for the next decode step is rotated at monotonic position
        // `N + M` (the current `cache_cap.offset`). The same Q-input as the
        // reference, but rotated at a different absolute position.
        let q_cap = rotate_at(&q_unrot, cache_cap.offset);
        // Equivalent decode-step write to keep the symmetry with the
        // reference (same M+1 tokens flow through update_and_fetch).
        let (k_cap, v_cap) = cache_cap.update_and_fetch(
            rotate_at(&unit_token(99).0, cache_cap.offset),
            unit_token(99).1,
        );
        let out_cap = mlxcel_core::causal_attention(&q_cap, &k_cap, &v_cap, scale, 0.0, 0);
        let out_cap_f32 = to_f32(&out_cap);

        // ──────────────────────────────────────────────────────────────
        // Compare attention outputs. RoPE is purely a function of
        // `q_pos - k_pos`, so the two outputs should match within FP16
        // round-off if and only if `trim_front` preserved the position
        // invariant.
        assert_eq!(
            out_ref_f32.len(),
            out_cap_f32.len(),
            "attention output shape mismatch — different live window sizes?"
        );
        let mut sq_err = 0.0_f64;
        for (a, b) in out_ref_f32.iter().zip(out_cap_f32.iter()) {
            let d = (*a as f64) - (*b as f64);
            sq_err += d * d;
        }
        let rms = (sq_err / out_ref_f32.len() as f64).sqrt();
        // `1e-3` is the tolerance the project uses for fused-kernel parity
        // tests on Apple Silicon FP16 (see e.g.
        // `delegated_fused_kernel_matches_reference_over_200_steps`).
        assert!(
            rms < 1e-3,
            "RoPE relative-position regression: trim_front shifted Q's rotation \
             position away from K's write-time position. attention RMS = {rms}; \
             expected < 1e-3. This usually means `trim_front` decremented \
             `self.offset` instead of advancing `self.live_start`."
        );
    }

    // Negative control for the regression test above: confirm that the
    // RMS check actually fires when the position invariant is broken.
    //
    // We simulate the pre-fix `trim_front` by hand: write the trimmed
    // cache exactly as before, but rotate Q at the (wrong) monotonic
    // position `M` instead of `N + M`. Stored K's are still rotated at
    // positions `[N, N + M)`. Q at `M` and K at `N + i` produce relative
    // position `M - N - i` — wrong sign at the head of the window. If
    // the RMS check ever stops catching this (e.g. tolerance loosened
    // beyond the defect signal), this test fails.
    #[test]
    fn kv_cache_trim_front_simulated_offset_decrement_breaks_rope_attention() {
        use crate as mlxcel_core;
        const N: i32 = 3;
        const M: i32 = 4;
        const HEAD_DIM: i32 = 8;
        let scale = 1.0_f32 / (HEAD_DIM as f32).sqrt();

        fn unit_token(seed: u32) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
            let k_data: Vec<f32> = (0..HEAD_DIM as u32)
                .map(|i| ((seed.wrapping_mul(7919).wrapping_add(i)) as f32 * 1.0e-3).sin())
                .collect();
            let v_data: Vec<f32> = (0..HEAD_DIM as u32)
                .map(|i| ((seed.wrapping_mul(7901).wrapping_add(i)) as f32 * 1.0e-3).cos())
                .collect();
            (
                ffi::from_slice_f32(&k_data, &[1, 1, 1, HEAD_DIM]),
                ffi::from_slice_f32(&v_data, &[1, 1, 1, HEAD_DIM]),
            )
        }
        fn rotate_at(arr: &MlxArray, rope_pos: i32) -> UniquePtr<MlxArray> {
            mlxcel_core::fast_rope(arr, HEAD_DIM, false, 10_000.0, 1.0, rope_pos)
        }
        fn to_f32(arr: &MlxArray) -> Vec<f32> {
            let a = ffi::astype(arr, dtype::FLOAT32);
            ffi::eval(&a);
            ffi::array_to_raw_bytes(&a)
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        let live_seeds: Vec<u32> = (0..M as u32).map(|i| 1_000 + i).collect();

        // Reference: K's rotated at positions `[0, M)`, Q rotated at `M`.
        let mut cache_ref = KVCache::new();
        for (i, &seed) in live_seeds.iter().enumerate() {
            let (k, v) = unit_token(seed);
            cache_ref.update(rotate_at(&k, i as i32), v);
        }
        let (q_unrot, _) = unit_token(42);
        let q_ref = rotate_at(&q_unrot, M);
        let (k_ref, v_ref) =
            cache_ref.update_and_fetch(rotate_at(&unit_token(99).0, M), unit_token(99).1);
        let out_ref = mlxcel_core::causal_attention(&q_ref, &k_ref, &v_ref, scale, 0.0, 0);
        let out_ref_f32 = to_f32(&out_ref);

        // Simulated broken cache: K's rotated at `[N, N + M)` (correct
        // write-time positions), but Q rotated at the **wrong** position
        // `M` — this is what `cache.offset` would be after the pre-fix
        // `trim_front` decremented it from `N + M` to `M`.
        let mut cache_broken = KVCache::new();
        for i in 0..N as u32 {
            let (k, v) = unit_token(50_000 + i);
            cache_broken.update(rotate_at(&k, i as i32), v);
        }
        for (i, &seed) in live_seeds.iter().enumerate() {
            let (k, v) = unit_token(seed);
            let rope_pos = N + i as i32;
            cache_broken.update(rotate_at(&k, rope_pos), v);
        }
        // Real trim_front to get the right buffer contents (the post-fix
        // behaviour). Then deliberately rotate Q at the (wrong) monotonic
        // position `M` to simulate the pre-fix offset decrement.
        assert_eq!(cache_broken.trim_front(N), N);
        let q_broken = rotate_at(&q_unrot, M);
        let (k_broken, v_broken) =
            cache_broken.update_and_fetch(rotate_at(&unit_token(99).0, M), unit_token(99).1);
        let out_broken =
            mlxcel_core::causal_attention(&q_broken, &k_broken, &v_broken, scale, 0.0, 0);
        let out_broken_f32 = to_f32(&out_broken);

        let mut sq_err = 0.0_f64;
        for (a, b) in out_ref_f32.iter().zip(out_broken_f32.iter()) {
            let d = (*a as f64) - (*b as f64);
            sq_err += d * d;
        }
        let rms = (sq_err / out_ref_f32.len() as f64).sqrt();
        assert!(
            rms > 1e-3,
            "RoPE-defect simulator produced RMS = {rms}, which means the regression \
             test's tolerance (< 1e-3) cannot distinguish the defect signal from \
             FP16 round-off. Tighten the tolerance in \
             `kv_cache_trim_front_preserves_rope_relative_positions_under_attention` \
             or pick a more aggressive RoPE base to widen the position-vs-position \
             differential."
        );
    }

    #[test]
    fn rotating_cache_wraps_single_token_updates_to_window_size() {
        let mut cache = RotatingKVCache::new(2);
        let first = ffi::from_slice_f32(&[1.0], &[1, 1, 1, 1]);
        let second = ffi::from_slice_f32(&[2.0], &[1, 1, 1, 1]);
        let third = ffi::from_slice_f32(&[3.0], &[1, 1, 1, 1]);
        let values = |x| ffi::from_slice_f32(&[x], &[1, 1, 1, 1]);

        cache.update_and_fetch(first, values(1.0));
        cache.update_and_fetch(second, values(2.0));
        let (keys, _values) = cache.update_and_fetch(third, values(3.0));

        assert_eq!(cache.get_offset(), 3);
        assert_eq!(cache.seq_len(), 2);
        assert_eq!(ffi::array_shape(&keys), vec![1, 1, 2, 1]);
    }

    #[test]
    fn chunked_cache_trim_front_advances_visible_window() {
        let mut cache = ChunkedKVCache::new(2);
        let keys = ffi::from_slice_f32(&[1.0, 2.0, 3.0], &[1, 1, 3, 1]);
        let values = ffi::from_slice_f32(&[4.0, 5.0, 6.0], &[1, 1, 3, 1]);
        cache.update_and_fetch(keys, values);
        cache.maybe_trim_front();

        assert_eq!(cache.get_offset(), 3);
        assert_eq!(cache.get_start_position(), 1);
        assert_eq!(
            ffi::array_shape(cache.keys.as_ref().unwrap()),
            vec![1, 1, 2, 1]
        );
    }

    // --- CachePool tests ---

    /// Minimal model stub for CachePool tests. Produces N empty KVCaches.
    struct StubModel {
        num_layers: usize,
    }

    impl crate::generate::LanguageModel for StubModel {
        fn forward(
            &self,
            _input_ids: &MlxArray,
            _caches: &mut [KVCache],
            _mask: Option<&MlxArray>,
        ) -> UniquePtr<MlxArray> {
            ffi::zeros(&[1], 0)
        }

        fn make_caches(&self) -> Vec<KVCache> {
            (0..self.num_layers).map(|_| KVCache::new()).collect()
        }

        fn num_layers(&self) -> usize {
            self.num_layers
        }

        fn eos_token_ids(&self) -> Vec<i32> {
            vec![0]
        }
    }

    /// Paged sequence whose per-layer caches are dense placeholders driven by
    /// the model (mirrors the gemma3 / llama4 model-owned + paged shape). Its
    /// natural backend is `ModelOwned`, so the `allocate` pool-backed gate keeps
    /// `make_caches()` dense — exercising the dense-length mirror path of
    /// `sync_paged_state_with_dense` that #121 left in place for non-pool-backed
    /// paged sequences.
    struct ShadowDenseModel {
        num_layers: usize,
    }

    impl crate::generate::LanguageModel for ShadowDenseModel {
        fn forward(
            &self,
            _input_ids: &MlxArray,
            _caches: &mut [KVCache],
            _mask: Option<&MlxArray>,
        ) -> UniquePtr<MlxArray> {
            ffi::zeros(&[1], 0)
        }

        fn make_caches(&self) -> Vec<KVCache> {
            (0..self.num_layers).map(|_| KVCache::new()).collect()
        }

        fn num_layers(&self) -> usize {
            self.num_layers
        }

        fn eos_token_ids(&self) -> Vec<i32> {
            vec![0]
        }

        fn sequence_state_layout(&self) -> SequenceStateLayout {
            SequenceStateLayout::model_owned(self.num_layers)
        }
    }

    struct PagedModel {
        layout: PagedKvLayout,
    }

    impl crate::generate::LanguageModel for PagedModel {
        fn forward(
            &self,
            _input_ids: &MlxArray,
            _caches: &mut [KVCache],
            _mask: Option<&MlxArray>,
        ) -> UniquePtr<MlxArray> {
            ffi::zeros(&[1], 0)
        }

        fn make_caches(&self) -> Vec<KVCache> {
            Vec::new()
        }

        fn num_layers(&self) -> usize {
            self.layout.num_layers
        }

        fn eos_token_ids(&self) -> Vec<i32> {
            vec![0]
        }

        fn sequence_state_layout(&self) -> SequenceStateLayout {
            SequenceStateLayout::paged_kv_cache(self.layout.clone())
        }
    }

    /// Model-owned family whose `make_caches()` returns an EMPTY vec, mirroring
    /// the REAL gemma3 / gemma4 / llama4 / qwen3_5 / qwen3_next shape (unlike
    /// [`ShadowDenseModel`], which keeps NON-empty dense placeholder caches).
    /// Allocated with a paged layout override and synced via
    /// `sync_paged_state_with_lengths`, it reproduces the #708 shape:
    /// `backend == PagedKvCache`, empty pool-backed caches, and a populated
    /// SHADOW block table whose pool tensors were never written.
    struct ModelOwnedEmptyModel {
        num_layers: usize,
    }

    impl crate::generate::LanguageModel for ModelOwnedEmptyModel {
        fn forward(
            &self,
            _input_ids: &MlxArray,
            _caches: &mut [KVCache],
            _mask: Option<&MlxArray>,
        ) -> UniquePtr<MlxArray> {
            ffi::zeros(&[1], 0)
        }

        fn make_caches(&self) -> Vec<KVCache> {
            Vec::new()
        }

        fn num_layers(&self) -> usize {
            self.num_layers
        }

        fn eos_token_ids(&self) -> Vec<i32> {
            vec![0]
        }

        fn sequence_state_layout(&self) -> SequenceStateLayout {
            SequenceStateLayout::model_owned(self.num_layers)
        }
    }

    #[test]
    fn cache_pool_allocate_and_release() {
        let model = StubModel { num_layers: 4 };
        let mut pool = CachePool::new(8);

        let id1 = pool.allocate(&model).expect("should allocate");
        let id2 = pool.allocate(&model).expect("should allocate");

        assert_ne!(id1, id2);
        assert_eq!(pool.active_count(), 2);
        assert_eq!(
            pool.get_mut(id1).unwrap().backend,
            SequenceStateBackend::DenseKvCache
        );
        assert_eq!(
            pool.get_mut(id2).unwrap().backend,
            SequenceStateBackend::DenseKvCache
        );

        // Each sequence should have 4 layer caches
        assert_eq!(pool.get_caches_mut(id1).unwrap().len(), 4);
        assert_eq!(pool.get_caches_mut(id2).unwrap().len(), 4);

        pool.release(id1);
        assert_eq!(pool.active_count(), 1);
        assert!(pool.get_mut(id1).is_none());
        assert!(pool.get_mut(id2).is_some());

        pool.release(id2);
        assert_eq!(pool.active_count(), 0);
    }

    #[test]
    fn cache_pool_refuses_allocation_when_full() {
        let model = StubModel { num_layers: 2 };
        let mut pool = CachePool::new(2);

        pool.allocate(&model).expect("first");
        pool.allocate(&model).expect("second");

        let result = pool.allocate(&model);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("max capacity"));
    }

    #[test]
    fn cache_pool_release_reopens_slot() {
        let model = StubModel { num_layers: 1 };
        let mut pool = CachePool::new(1);

        let id = pool.allocate(&model).expect("first");
        assert!(pool.allocate(&model).is_err());

        pool.release(id);
        assert_eq!(pool.active_count(), 0);

        // Slot should be available again
        let id2 = pool.allocate(&model).expect("after release");
        assert_ne!(id, id2); // IDs are monotonic, never reused
        assert_eq!(pool.active_count(), 1);
    }

    #[test]
    fn cache_pool_independent_state() {
        let model = StubModel { num_layers: 2 };
        let mut pool = CachePool::new(4);

        let id1 = pool.allocate(&model).unwrap();
        let id2 = pool.allocate(&model).unwrap();

        // Mutate caches for sequence 1 only
        {
            let caches = pool.get_caches_mut(id1).unwrap();
            let keys = ffi::from_slice_f32(&[1.0, 2.0], &[1, 1, 2, 1]);
            let values = ffi::from_slice_f32(&[3.0, 4.0], &[1, 1, 2, 1]);
            caches[0].update(keys, values);
        }

        // Sequence 2 caches should still be empty
        {
            let caches = pool.get_caches_mut(id2).unwrap();
            assert!(caches[0].is_empty());
            assert!(caches[1].is_empty());
        }

        // Sequence 1 cache should have data
        {
            let caches = pool.get_caches_mut(id1).unwrap();
            assert!(!caches[0].is_empty());
            assert_eq!(caches[0].seq_len(), 2);
            // Second layer still empty
            assert!(caches[1].is_empty());
        }
    }

    #[test]
    fn cache_pool_collects_batch_cache_slices() {
        let model = StubModel { num_layers: 2 };
        let mut pool = CachePool::new(4);

        let id1 = pool.allocate(&model).unwrap();
        let id2 = pool.allocate(&model).unwrap();

        let mut batch = pool.get_batch_caches_mut(&[id1, id2]).unwrap();
        assert_eq!(batch.len(), 2);
        batch[0][0].offset = 3;
        batch[1][1].offset = 5;
        drop(batch);

        assert_eq!(pool.get_caches_mut(id1).unwrap()[0].offset, 3);
        assert_eq!(pool.get_caches_mut(id2).unwrap()[1].offset, 5);
    }

    #[test]
    fn cache_pool_rejects_duplicate_batch_ids_before_borrowing() {
        let model = StubModel { num_layers: 2 };
        let mut pool = CachePool::new(4);
        let id = pool.allocate(&model).unwrap();

        let err = match pool.get_batch_caches_mut(&[id, id]) {
            Ok(_) => panic!("duplicate ids must not produce aliased mutable slices"),
            Err(err) => err,
        };
        assert!(err.contains("duplicate sequence"));

        pool.get_caches_mut(id).unwrap()[0].offset = 7;
        assert_eq!(pool.get_caches_mut(id).unwrap()[0].offset, 7);
    }

    #[test]
    fn cache_pool_memory_usage() {
        let model = StubModel { num_layers: 2 };
        let mut pool = CachePool::new(4);

        // Empty pool
        assert_eq!(pool.memory_usage_bytes(), 0);

        let id1 = pool.allocate(&model).unwrap();

        // Freshly allocated caches have no data
        assert_eq!(pool.memory_usage_bytes(), 0);

        // Add some data to one cache
        {
            let caches = pool.get_caches_mut(id1).unwrap();
            let keys = ffi::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4, 1]);
            let values = ffi::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], &[1, 1, 4, 1]);
            caches[0].update(keys, values);
        }

        let mem_after = pool.memory_usage_bytes();
        assert!(mem_after > 0);

        // Release should bring memory tracking back to zero
        pool.release(id1);
        assert_eq!(pool.memory_usage_bytes(), 0);
    }

    #[test]
    fn cache_pool_sequence_metadata() {
        let model = StubModel { num_layers: 1 };
        let mut pool = CachePool::new(4);

        let id = pool.allocate(&model).unwrap();
        let entry = pool.get_mut(id).unwrap();

        assert_eq!(entry.seq_id, id);
        assert_eq!(entry.prompt_len, 0);
        assert_eq!(entry.current_offset, 0);

        // Simulate prefill state update
        entry.prompt_len = 42;
        entry.current_offset = 42;

        let entry = pool.get_mut(id).unwrap();
        assert_eq!(entry.prompt_len, 42);
        assert_eq!(entry.current_offset, 42);
    }

    #[test]
    fn cache_pool_release_nonexistent_is_noop() {
        let mut pool = CachePool::new(4);
        let fake_id = SequenceId(9999);
        pool.release(fake_id); // should not panic
        assert_eq!(pool.active_count(), 0);
    }

    #[test]
    fn sequence_id_display() {
        let id = SequenceId(42);
        assert_eq!(format!("{id}"), "seq-42");
        assert_eq!(id.as_u64(), 42);
    }

    #[test]
    fn cache_pool_rejects_non_batching_model() {
        struct NonBatchModel;

        impl crate::generate::LanguageModel for NonBatchModel {
            fn forward(
                &self,
                _input_ids: &MlxArray,
                _caches: &mut [KVCache],
                _mask: Option<&MlxArray>,
            ) -> UniquePtr<MlxArray> {
                ffi::zeros(&[1], 0)
            }

            fn make_caches(&self) -> Vec<KVCache> {
                vec![KVCache::new()]
            }

            fn num_layers(&self) -> usize {
                1
            }

            fn eos_token_ids(&self) -> Vec<i32> {
                vec![0]
            }

            fn supports_batching(&self) -> bool {
                false
            }
        }

        let model = NonBatchModel;
        let mut pool = CachePool::new(8);

        // Non-batching models use lightweight placeholders — multiple
        // allocations are allowed so requests can be queued while another
        // sequence is generating.
        let first = pool.allocate(&model);
        assert!(first.is_ok());
        let first = first.unwrap();
        assert_eq!(pool.active_count(), 1);
        assert_eq!(
            pool.get_mut(first).unwrap().backend,
            SequenceStateBackend::ModelOwned
        );

        let second = pool.allocate(&model);
        assert!(second.is_ok());
        let second = second.unwrap();
        assert_eq!(pool.active_count(), 2);

        // Release both
        pool.release(first);
        pool.release(second);
        assert_eq!(pool.active_count(), 0);
    }

    #[test]
    fn paged_layout_validates_block_geometry() {
        assert!(PagedKvLayout::uniform(2, 0, 128).is_err());
        assert!(PagedKvLayout::uniform(2, 4, 130).is_err());
        assert!(PagedKvLayout::new(4, Vec::new()).is_err());
    }

    #[test]
    fn cache_pool_allocates_paged_sequence_state() {
        let layout = PagedKvLayout::uniform(2, 4, 128).unwrap();
        let model = PagedModel {
            layout: layout.clone(),
        };
        let mut pool = CachePool::new(4);

        let id = pool.allocate(&model).unwrap();
        let entry = pool.get_mut(id).unwrap();
        assert_eq!(entry.backend, SequenceStateBackend::PagedKvCache);
        assert!(entry.caches.is_empty());
        assert_eq!(entry.paged_state().unwrap().layers.len(), layout.num_layers);
        assert_eq!(
            pool.paged_stats().unwrap(),
            PagedCacheStats {
                allocated_blocks: 0,
                live_blocks: 0,
                free_blocks: 0,
                bytes_reserved: 0,
                bytes_in_use: 0,
                ..PagedCacheStats::default()
            }
        );
    }

    #[test]
    fn cache_pool_restores_paged_sequence_state_into_allocator() {
        let layout = PagedKvLayout::uniform(2, 4, 128).unwrap();
        let model = PagedModel {
            layout: layout.clone(),
        };
        let mut pool = CachePool::new(4);
        let id = pool.allocate(&model).unwrap();

        let restored = PagedSequenceState {
            block_size: layout.block_size,
            layers: vec![
                PagedLayerState {
                    block_ids: vec![PagedBlockId::from_raw(7), PagedBlockId::from_raw(8)],
                    len: 6,
                    logical_start: 0,
                    ..PagedLayerState::new()
                },
                PagedLayerState {
                    block_ids: vec![PagedBlockId::from_raw(42)],
                    len: 3,
                    logical_start: 0,
                    ..PagedLayerState::new()
                },
            ],
        };

        pool.restore_paged_state(id, restored).unwrap();

        assert_eq!(
            pool.paged_stats(),
            Some(PagedCacheStats {
                allocated_blocks: 3,
                live_blocks: 3,
                free_blocks: 0,
                bytes_reserved: 0,
                bytes_in_use: 0,
                ..PagedCacheStats::default()
            })
        );

        pool.append_paged_tokens(id, 1, 2).unwrap();
        assert_eq!(
            pool.paged_stats(),
            Some(PagedCacheStats {
                allocated_blocks: 4,
                live_blocks: 4,
                free_blocks: 0,
                bytes_reserved: 0,
                bytes_in_use: 0,
                ..PagedCacheStats::default()
            })
        );
    }

    #[test]
    fn cache_pool_extract_and_restore_with_contents_round_trips() {
        // Drive a pool-backed (dense-natural StubModel + Fp16 paged layout)
        // sequence on an origin CachePool, transfer its pool block CONTENTS to a
        // fresh decode CachePool via extract_paged_blocks +
        // restore_paged_state_with_contents, and assert content + block
        // accounting parity (#125).
        const H: i32 = 2;
        const D: i32 = 3;
        let block_size = 4usize;
        let num_layers = 2usize;
        let n_new = 6i32; // 2 blocks per layer (block 0 full, block 1 half-full).

        let layout =
            PagedKvLayout::uniform(num_layers, block_size, block_size * (H * D) as usize * 2)
                .unwrap();
        let model = StubModel { num_layers };

        // FP32 [1, H, n, D] K/V whose values encode (layer, head, slot, dim) so
        // every layer's blocks are distinct and any mis-slotting is caught. FP32
        // is preserved through the pool (no astype), so a raw byte compare is
        // meaningful.
        let make_kv = |layer: usize, salt: f32| -> UniquePtr<MlxArray> {
            let mut vals = Vec::with_capacity((H * n_new * D) as usize);
            for head in 0..H {
                for slot in 0..n_new {
                    for dim in 0..D {
                        vals.push(
                            salt + layer as f32 * 10_000.0
                                + head as f32 * 1000.0
                                + slot as f32 * 10.0
                                + dim as f32,
                        );
                    }
                }
            }
            ffi::from_slice_f32(&vals, &[1, H, n_new, D])
        };
        let raw = |arr: &MlxArray| -> Vec<u8> {
            ffi::eval(arr);
            ffi::array_to_raw_bytes(arr)
        };

        // --- Origin pool: allocate a pool-backed paged seq + write content. ---
        let mut origin = CachePool::new(4);
        let id_a = origin
            .allocate_with_layout(
                &model,
                Some(SequenceStateLayout::paged_kv_cache(layout.clone())),
            )
            .unwrap();
        {
            let caches = origin.get_caches_mut(id_a).unwrap();
            assert!(caches.iter().all(|c| c.is_paged_backed()));
            for (layer_idx, cache) in caches.iter_mut().enumerate() {
                let k = make_kv(layer_idx, 100.0);
                let v = make_kv(layer_idx, 500.0);
                let _ = cache.update_and_fetch(k, v);
            }
        }

        let contents_a = origin.extract_paged_blocks(id_a).unwrap();
        // 2 layers * 2 blocks each = 4 transferred blocks.
        assert_eq!(contents_a.len(), 4);
        let origin_stats = origin.paged_stats();
        let origin_live = origin.paged_pool_ref().unwrap().live_block_count();
        // Runtime block table to ferry alongside the contents.
        let runtime_a = (*origin.get_paged_state(id_a).unwrap()).clone();

        // --- Decode pool: allocate a matching pool-backed seq + restore. ---
        let mut decode = CachePool::new(4);
        let id_b = decode
            .allocate_with_layout(
                &model,
                Some(SequenceStateLayout::paged_kv_cache(layout.clone())),
            )
            .unwrap();
        decode
            .restore_paged_state_with_contents(id_b, runtime_a, contents_a)
            .unwrap();

        // Block accounting after restore matches the origin (no leak, no double).
        assert_eq!(decode.paged_stats(), origin_stats);
        assert_eq!(
            decode.paged_pool_ref().unwrap().live_block_count(),
            origin_live
        );

        // Restored caches are pool-backed and their RoPE offset is the prefix len.
        {
            let caches = decode.get_caches_mut(id_b).unwrap();
            assert!(caches.iter().all(|c| c.is_paged_backed()));
            for cache in caches.iter() {
                assert_eq!(cache.offset, n_new);
            }
        }

        // Content parity: extract iterates layers/blocks in the same order on
        // both pools and the decode block table is the origin's remapped 1:1, so
        // block i is the same logical (layer, position). The bytes are identical.
        let check_a = origin.extract_paged_blocks(id_a).unwrap();
        let check_b = decode.extract_paged_blocks(id_b).unwrap();
        assert_eq!(check_a.len(), check_b.len());
        for (a, b) in check_a.iter().zip(check_b.iter()) {
            assert_eq!(a.layer_idx, b.layer_idx);
            assert_eq!(
                raw(&a.keys),
                raw(&b.keys),
                "layer {} K mismatch",
                a.layer_idx
            );
            assert_eq!(
                raw(&a.values),
                raw(&b.values),
                "layer {} V mismatch",
                a.layer_idx
            );
        }
    }

    #[test]
    fn extract_paged_blocks_rejects_model_owned_shadow_sequence() {
        // #708 regression. A model-owned paged family (gemma3 and friends) is
        // routed through the paged backend for SHADOW block-table accounting, so
        // `extract_paged_blocks` sees a PagedKvCache sequence with a POPULATED
        // block table but EMPTY pool-backed caches (its `make_caches()` returns
        // `Vec::new()`). The pool tensors behind those shadow block ids were never
        // written, so a pool read fails with "layer 0 has no pool tensors to read
        // from" and used to propagate out of the prefill serving loop and kill the
        // node. The guard must reject cleanly, never issue that pool read.
        let num_layers = 2usize;
        let block_size = 4usize;
        let layout = PagedKvLayout::uniform(num_layers, block_size, block_size * 8).unwrap();
        let model = ModelOwnedEmptyModel { num_layers };

        let mut pool = CachePool::new(4);
        let id = pool
            .allocate_with_layout(&model, Some(SequenceStateLayout::paged_kv_cache(layout)))
            .unwrap();

        // The sequence is paged-backed for accounting, but its `make_caches()` is
        // empty (the model-owned shape), so no pool-backed cache exists.
        assert!(
            pool.get_caches_mut(id).unwrap().is_empty(),
            "model-owned family must allocate with empty pool-backed caches"
        );

        // Populate the shadow block table exactly as the scheduler does for a
        // model-owned family (`sync_paged_state_with_lengths`), leaving the pool
        // tensors unwritten.
        pool.sync_paged_state_with_lengths(id, &[6, 6]).unwrap();
        // Sanity-check the premise: the shadow block table is genuinely populated,
        // otherwise the test would pass vacuously on the buggy code too.
        let has_blocks = pool
            .get_paged_state(id)
            .unwrap()
            .layers
            .iter()
            .any(|layer| !layer.block_ids.is_empty());
        assert!(
            has_blocks,
            "shadow block table must be populated to reproduce #708"
        );

        // `PagedBlockContents` is not `Debug`, so match rather than `expect_err`.
        let err = match pool.extract_paged_blocks(id) {
            Ok(blocks) => panic!(
                "extract_paged_blocks must reject a model-owned shadow sequence, not read the \
                 pool (returned {} blocks)",
                blocks.len()
            ),
            Err(e) => e,
        };
        assert!(
            err.contains("model-owned paged backend"),
            "expected a clean model-owned rejection, got: {err}"
        );
        // The failure must be the clean model-owned rejection, NOT the raw
        // pool-read error that signalled the #708 crash.
        assert!(
            !err.contains("no pool tensors to read from"),
            "extract_paged_blocks fell through to the doomed pool read: {err}"
        );
    }

    #[test]
    fn sync_paged_state_with_lengths_empty_is_benign_noop() {
        // #823 regression. During batched speculative decode the model-owned
        // paged families build `target_lens` from their per-sequence caches; a
        // just-admitted or speculative/draft row has empty `sequence_caches`
        // before its first model-owned forward, so an EMPTY length list reaches
        // `sync_paged_state_with_lengths`. That is a genuine "nothing to mirror
        // yet" no-op and must return Ok, not the "expected N ... got 0" Err that
        // used to spam the log hundreds of times per burst. A NONZERO but wrong
        // count is still a real desync and must still error.
        let num_layers = 2usize;
        let block_size = 4usize;
        let layout = PagedKvLayout::uniform(num_layers, block_size, block_size * 8).unwrap();
        let model = ModelOwnedEmptyModel { num_layers };

        let mut pool = CachePool::new(4);
        let id = pool
            .allocate_with_layout(&model, Some(SequenceStateLayout::paged_kv_cache(layout)))
            .unwrap();

        // Populate the shadow block table with a full-count length list so the
        // per-layer lengths are known and non-zero.
        pool.sync_paged_state_with_lengths(id, &[6, 6]).unwrap();
        let lens_before: Vec<usize> = pool
            .get_paged_state(id)
            .unwrap()
            .layers
            .iter()
            .map(|layer| layer.len)
            .collect();
        assert_eq!(
            lens_before,
            vec![6, 6],
            "premise: shadow lengths must be populated before the empty sync"
        );

        // The empty length list is the benign no-op: Ok, and the layer lengths
        // are left exactly as they were.
        pool.sync_paged_state_with_lengths(id, &[]).unwrap();
        let lens_after: Vec<usize> = pool
            .get_paged_state(id)
            .unwrap()
            .layers
            .iter()
            .map(|layer| layer.len)
            .collect();
        assert_eq!(
            lens_after, lens_before,
            "an empty length list must leave the shadow layer lengths unchanged"
        );

        // A NONZERO count that differs from the layer count is a real desync and
        // must still error, exactly as before.
        let err = pool
            .sync_paged_state_with_lengths(id, &[6])
            .expect_err("a nonzero partial length list must still be rejected");
        assert!(
            err.contains(&format!("expected {num_layers} paged layer lengths")),
            "expected the nonzero-mismatch error, got: {err}"
        );
    }

    #[test]
    fn restore_paged_state_with_contents_releases_blocks_on_missing_remap() {
        // A handoff whose block table references a block with no matching
        // transferred contents must fail the restore AND release every block the
        // acquire loop already minted, never leaking pool blocks (#125 security
        // hardening). Drive a pool-backed origin, drop one transferred block, and
        // assert the decode pool's live block count is back to zero after the
        // failed restore.
        const H: i32 = 2;
        const D: i32 = 3;
        let block_size = 4usize;
        let num_layers = 2usize;
        let n_new = 6i32; // 2 blocks per layer.

        let layout =
            PagedKvLayout::uniform(num_layers, block_size, block_size * (H * D) as usize * 2)
                .unwrap();
        let model = StubModel { num_layers };

        let make_kv = |layer: usize, salt: f32| -> UniquePtr<MlxArray> {
            let mut vals = Vec::with_capacity((H * n_new * D) as usize);
            for head in 0..H {
                for slot in 0..n_new {
                    for dim in 0..D {
                        vals.push(
                            salt + layer as f32 * 10_000.0
                                + head as f32 * 1000.0
                                + slot as f32 * 10.0
                                + dim as f32,
                        );
                    }
                }
            }
            ffi::from_slice_f32(&vals, &[1, H, n_new, D])
        };

        let mut origin = CachePool::new(4);
        let id_a = origin
            .allocate_with_layout(
                &model,
                Some(SequenceStateLayout::paged_kv_cache(layout.clone())),
            )
            .unwrap();
        {
            let caches = origin.get_caches_mut(id_a).unwrap();
            for (layer_idx, cache) in caches.iter_mut().enumerate() {
                let _ =
                    cache.update_and_fetch(make_kv(layer_idx, 100.0), make_kv(layer_idx, 500.0));
            }
        }
        let mut contents = origin.extract_paged_blocks(id_a).unwrap();
        assert_eq!(contents.len(), 4);
        let runtime = (*origin.get_paged_state(id_a).unwrap()).clone();

        // Drop the last block's contents: the block table still references it, so
        // the remap misses it AFTER the loop has already acquired the other three.
        contents.pop();

        let mut decode = CachePool::new(4);
        let id_b = decode
            .allocate_with_layout(
                &model,
                Some(SequenceStateLayout::paged_kv_cache(layout.clone())),
            )
            .unwrap();
        assert_eq!(decode.paged_pool_ref().unwrap().live_block_count(), 0);

        let result = decode.restore_paged_state_with_contents(id_b, runtime, contents);
        assert!(
            result.is_err(),
            "restore must fail when a referenced block has no transferred contents"
        );
        assert_eq!(
            decode.paged_pool_ref().unwrap().live_block_count(),
            0,
            "a failed restore must release every acquired block (no leak)"
        );
    }

    #[test]
    fn cache_pool_paged_append_trim_release_and_reuse() {
        let layout = PagedKvLayout::uniform(2, 4, 128).unwrap();
        let model = PagedModel {
            layout: layout.clone(),
        };
        let mut pool = CachePool::new(4);

        let id1 = pool.allocate(&model).unwrap();
        pool.append_paged_tokens(id1, 0, 6).unwrap();

        let (first_block, second_block) = {
            let state = pool.get_paged_state(id1).unwrap();
            let layer = state.layer(0).unwrap();
            assert_eq!(layer.len, 6);
            assert_eq!(layer.visible_len(), 6);
            assert_eq!(layer.reserved_blocks(), 2);
            (layer.block_ids[0], layer.block_ids[1])
        };
        assert_eq!(
            pool.paged_stats().unwrap(),
            PagedCacheStats {
                allocated_blocks: 2,
                live_blocks: 2,
                free_blocks: 0,
                bytes_reserved: 0,
                bytes_in_use: 0,
                ..PagedCacheStats::default()
            }
        );
        assert_eq!(pool.memory_usage_bytes(), 192);

        assert_eq!(pool.trim_paged_tokens(id1, 0, 1).unwrap(), 1);
        assert_eq!(
            pool.paged_stats().unwrap(),
            PagedCacheStats {
                allocated_blocks: 2,
                live_blocks: 2,
                free_blocks: 0,
                bytes_reserved: 0,
                bytes_in_use: 0,
                ..PagedCacheStats::default()
            }
        );

        assert_eq!(pool.rewind_paged_tokens(id1, 0, 2).unwrap(), 2);
        {
            let state = pool.get_paged_state(id1).unwrap();
            let layer = state.layer(0).unwrap();
            assert_eq!(layer.len, 3);
            assert_eq!(layer.block_ids, vec![first_block]);
        }
        assert_eq!(
            pool.paged_stats().unwrap(),
            PagedCacheStats {
                allocated_blocks: 2,
                live_blocks: 1,
                free_blocks: 1,
                bytes_reserved: 0,
                bytes_in_use: 0,
                ..PagedCacheStats::default()
            }
        );

        pool.append_paged_tokens(id1, 1, 4).unwrap();
        assert_eq!(
            pool.paged_stats().unwrap(),
            PagedCacheStats {
                allocated_blocks: 3,
                live_blocks: 2,
                free_blocks: 1,
                bytes_reserved: 0,
                bytes_in_use: 0,
                ..PagedCacheStats::default()
            }
        );

        pool.release(id1);
        assert_eq!(
            pool.paged_stats().unwrap(),
            PagedCacheStats {
                allocated_blocks: 3,
                live_blocks: 0,
                free_blocks: 3,
                bytes_reserved: 0,
                bytes_in_use: 0,
                ..PagedCacheStats::default()
            }
        );

        let id2 = pool.allocate(&model).unwrap();
        pool.append_paged_tokens(id2, 0, 4).unwrap();
        let reused_block = pool
            .get_paged_state(id2)
            .unwrap()
            .layer(0)
            .unwrap()
            .block_ids[0];
        assert_eq!(reused_block, first_block);
        assert_ne!(reused_block, second_block);
    }

    #[test]
    fn cache_pool_can_override_dense_model_with_paged_sequence_state() {
        let model = StubModel { num_layers: 2 };
        let mut pool = CachePool::new(4);
        let layout = SequenceStateLayout::paged_kv_cache(PagedKvLayout::uniform(2, 4, 4).unwrap());

        let id = pool.allocate_with_layout(&model, Some(layout)).unwrap();
        let entry = pool.get_mut(id).unwrap();

        assert_eq!(entry.backend, SequenceStateBackend::PagedKvCache);
        assert_eq!(entry.caches.len(), 2);
        assert!(entry.paged_state().is_some());
    }

    #[test]
    fn sync_paged_state_with_dense_cache_offsets_tracks_rewinds() {
        // `ShadowDenseModel` is model-owned, so the `allocate` pool-backed gate
        // keeps its caches dense — this is the path where the dense-length
        // mirror is the authoritative length source (#121 keeps it for
        // non-pool-backed paged sequences).
        let model = ShadowDenseModel { num_layers: 1 };
        let mut pool = CachePool::new(4);
        let layout = SequenceStateLayout::paged_kv_cache(PagedKvLayout::uniform(1, 4, 4).unwrap());
        let id = pool.allocate_with_layout(&model, Some(layout)).unwrap();
        // Sanity: this sequence must NOT be pool-backed, otherwise the dense
        // mirror below would be (correctly) skipped.
        assert!(
            !pool.get_caches_mut(id).unwrap()[0].is_paged_backed(),
            "model-owned paged sequence must keep dense placeholder caches"
        );

        {
            let caches = pool.get_caches_mut(id).unwrap();
            let keys = ffi::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4, 1]);
            let values = ffi::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], &[1, 1, 4, 1]);
            caches[0].update(keys, values);
        }
        pool.sync_paged_state_with_dense(id).unwrap();
        assert_eq!(pool.get_paged_state(id).unwrap().layer(0).unwrap().len, 4);

        {
            let caches = pool.get_caches_mut(id).unwrap();
            assert_eq!(caches[0].trim(2), 2);
        }
        pool.sync_paged_state_with_dense(id).unwrap();
        assert_eq!(pool.get_paged_state(id).unwrap().layer(0).unwrap().len, 2);
    }

    #[test]
    fn sync_paged_state_with_dense_skips_pool_backed_sequences() {
        // A dense-natural Fp16 model gets pool-backed paged caches (#121). The
        // pool is authoritative: `update` writes straight into it and advances
        // `state.len` in lockstep, so `sync_paged_state_with_dense` must be a
        // no-op and must NOT mirror (and thus zero out) the live block table
        // from the empty dense placeholder buffers.
        let model = StubModel { num_layers: 1 };
        let mut pool = CachePool::new(4);
        let layout = SequenceStateLayout::paged_kv_cache(PagedKvLayout::uniform(1, 4, 4).unwrap());
        let id = pool.allocate_with_layout(&model, Some(layout)).unwrap();
        assert!(
            pool.get_caches_mut(id).unwrap()[0].is_paged_backed(),
            "dense-natural Fp16 paged sequence must be pool-backed"
        );

        {
            let caches = pool.get_caches_mut(id).unwrap();
            let keys = ffi::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4, 1]);
            let values = ffi::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], &[1, 1, 4, 1]);
            // Pool-backed `update` routes into the pool and bumps `state.len`.
            caches[0].update(keys, values);
        }
        assert_eq!(pool.get_paged_state(id).unwrap().layer(0).unwrap().len, 4);

        // The sync must leave the pool-driven length untouched (skip), rather
        // than mirroring the empty dense buffers down to 0.
        pool.sync_paged_state_with_dense(id).unwrap();
        assert_eq!(pool.get_paged_state(id).unwrap().layer(0).unwrap().len, 4);
    }

    #[test]
    fn batched_decode_metadata_tracks_heterogeneous_lengths() {
        let mut cache_a = KVCache::new();
        cache_a.offset = 3;
        let mut cache_b = KVCache::new();
        cache_b.offset = 9;
        let caches = vec![&mut cache_a, &mut cache_b];

        let metadata =
            BatchedAttentionMetadata::from_kv_caches(&caches, &[1, 4], &[0, 32]).unwrap();

        assert_eq!(metadata.rope_offsets, vec![3, 9]);
        assert_eq!(metadata.query_lens, vec![1, 4]);
        assert_eq!(metadata.kv_lens, vec![4, 13]);
        assert_eq!(metadata.window_sizes, vec![0, 32]);
    }

    #[test]
    fn batched_attention_metadata_rejects_mismatched_lengths() {
        let mut cache = KVCache::new();
        let caches = vec![&mut cache];

        assert!(BatchedAttentionMetadata::from_kv_caches(&caches, &[1, 2], &[0]).is_err());
        assert!(BatchedAttentionMetadata::from_kv_caches(&caches, &[1], &[0, 1]).is_err());
    }

    // -----------------------------------------------------------------
    // regression coverage — TurboQuant continuous-batching
    // batch-grow / batch-shrink mid-decode.
    //
    // These tests mirror upstream `mlx-vlm` PR #1110's
    // `test_turboquant.py` additions for `BatchTurboQuantKVCache.extend`
    // / `filter`, applied to mlxcel's per-row metadata struct. The
    // upstream Python crash mode (`mx.concatenate([scalar_int, mx_array])`)
    // is statically impossible in Rust because every per-row field is
    // typed `Vec<i32>`, but the *semantic* hazard — code that assumes a
    // uniform batch and silently degrades when composition changes — is
    // what these tests guard against.
    //
    // Each Rust test corresponds to one Python upstream test:
    //   - test_batch_turboquant_extend_supports_uniform_single_item_offsets
    //     -> batched_metadata_extend_uniform_single_item_offsets
    //   - test_batch_turboquant_extend_supports_empty_uniform_offsets
    //     -> batched_metadata_extend_empty_uniform_offsets
    //   - test_batch_turboquant_filter_supports_uniform_single_item_offsets
    //     -> batched_metadata_filter_uniform_single_item_offsets
    //   - test_batch_turboquant_extend_pads_shorter_uniform_batch
    //     -> batched_metadata_extend_grow_then_shrink_preserves_per_row_state
    // -----------------------------------------------------------------

    /// Two single-sequence caches with uniform offsets (the upstream
    /// "scalar fast-path" trigger condition) extend correctly into a
    /// 2-row batch with per-row offset arrays of length 2.
    #[test]
    fn batched_metadata_extend_uniform_single_item_offsets() {
        let mut cache_a = KVCache::new();
        cache_a.offset = 3;
        let mut cache_b = KVCache::new();
        cache_b.offset = 3;

        let mut first = {
            let caches = vec![&mut cache_a];
            BatchedAttentionMetadata::from_kv_caches(&caches, &[1], &[0]).unwrap()
        };
        let second = {
            let caches = vec![&mut cache_b];
            BatchedAttentionMetadata::from_kv_caches(&caches, &[1], &[0]).unwrap()
        };

        // Trigger condition: both halves are individually "uniform" (every
        // row has offset 3). Extending must produce a per-row batch of
        // size 2, mirroring upstream `assert first.offset.tolist() == [3, 3]`.
        first.extend(&second).unwrap();

        assert_eq!(first.rope_offsets, vec![3, 3]);
        assert_eq!(first.query_lens, vec![1, 1]);
        assert_eq!(first.kv_lens, vec![4, 4]);
        assert_eq!(first.window_sizes, vec![0, 0]);
        assert_eq!(first.len(), 2);
        first.assert_consistent().unwrap();
    }

    /// Two empty single-sequence metadata objects (the upstream
    /// "scalar fast-path with empty offsets" trigger condition) extend
    /// correctly into a 2-row batch.
    #[test]
    fn batched_metadata_extend_empty_uniform_offsets() {
        let mut cache_a = KVCache::new();
        cache_a.offset = 0;
        let mut cache_b = KVCache::new();
        cache_b.offset = 0;

        let mut first = {
            let caches = vec![&mut cache_a];
            BatchedAttentionMetadata::from_kv_caches(&caches, &[0], &[0]).unwrap()
        };
        let second = {
            let caches = vec![&mut cache_b];
            BatchedAttentionMetadata::from_kv_caches(&caches, &[0], &[0]).unwrap()
        };

        first.extend(&second).unwrap();

        assert_eq!(first.rope_offsets, vec![0, 0]);
        assert_eq!(first.kv_lens, vec![0, 0]);
        assert_eq!(first.len(), 2);
        first.assert_consistent().unwrap();
    }

    /// `filter_in_place` over a uniform single-item batch keeps the per-row
    /// vector shape and selects the correct row.
    #[test]
    fn batched_metadata_filter_uniform_single_item_offsets() {
        let mut cache = KVCache::new();
        cache.offset = 3;

        let mut metadata = {
            let caches = vec![&mut cache];
            BatchedAttentionMetadata::from_kv_caches(&caches, &[1], &[0]).unwrap()
        };

        // Identity filter on a single-row batch.
        metadata.filter_in_place(&[0]).unwrap();
        assert_eq!(metadata.rope_offsets, vec![3]);
        assert_eq!(metadata.kv_lens, vec![4]);
        assert_eq!(metadata.len(), 1);
        metadata.assert_consistent().unwrap();
    }

    /// follow-up: `rope_offsets` live on the monotonic RoPE
    /// position axis, but `kv_lens` must describe the visible cache window
    /// after `KVCache::trim_front` advances `live_start`.
    #[test]
    fn batched_metadata_uses_live_len_for_kv_lens_after_trim_front() {
        let mut cache = KVCache::new();
        cache.offset = 10;
        cache.live_start = 7; // visible window is 3 tokens, not 10.

        let metadata = {
            let caches = vec![&mut cache];
            BatchedAttentionMetadata::uniform_kv_caches(&caches, 1, 0).unwrap()
        };

        assert_eq!(
            metadata.rope_offsets,
            vec![10],
            "RoPE offset must remain monotonic after trim_front"
        );
        assert_eq!(
            metadata.kv_lens,
            vec![4],
            "visible KV length must be live_len + query_len, not offset + query_len"
        );
        metadata.assert_consistent().unwrap();
    }

    /// Regression for #419: a dense `KVCache` multi-token continuation chunk
    /// after a `--max-kv-size` `trim_front` must size its prefill mask from
    /// `live_len()` (the key count the cache actually returns), not the
    /// monotonic `offset`. The dense sliding-window models (cohere2, gemma3n,
    /// olmo3) build their model-level prefill masks from the cache before the
    /// chunk's `update_and_fetch`; under a trim (`live_start > 0`) a mask
    /// sized from `offset` is wider than the returned K/V, so the attention
    /// broadcast throws and the server aborts. This pins the cache invariant
    /// the fix relies on so a regression back to `offset` is caught.
    #[test]
    fn kv_cache_continuation_mask_sizes_from_live_len_not_offset_after_trim() {
        const H: i32 = 2;
        const D: i32 = 4;

        // Build a `[1, H, n, D]` Fp16-cache K/V tensor with arbitrary values;
        // only the key axis (n) matters for this shape invariant.
        let make_kv = |n: i32, base: f32| {
            let count = (H * n * D) as usize;
            let data: Vec<f32> = (0..count).map(|i| base + i as f32).collect();
            ffi::from_slice_f32(&data, &[1, H, n, D])
        };

        let mut cache = KVCache::new();

        // Prefill `n1` tokens, then trim the oldest `trimmed` (the
        // `--max-kv-size` cap path) so the live window starts at
        // `live_start > 0`.
        let n1 = 8;
        let trimmed = 3;
        let _ = cache.update_and_fetch(make_kv(n1, 0.0), make_kv(n1, 100.0));
        assert_eq!(cache.offset, n1);
        assert_eq!(cache.live_start, 0);

        assert_eq!(cache.trim_front(trimmed), trimmed);

        // RoPE invariant: `offset` stays monotonic and `live_start` advances,
        // so the visible window is `live_len = offset - live_start`, NOT
        // `offset`.
        assert_eq!(
            cache.offset, n1,
            "offset must stay monotonic after trim_front"
        );
        assert_eq!(cache.live_start, trimmed);
        assert_eq!(cache.live_len(), n1 - trimmed);

        // Snapshot what the model-level mask builder reads just before the
        // continuation chunk's `update_and_fetch`.
        let live_len_before = cache.live_len(); // correct mask width source
        let offset_before = cache.offset; // buggy mask width source

        // Continuation chunk of `m` tokens (the `l > 1` prefill path).
        let m = 4;
        let (cont_k, _cont_v) = cache.update_and_fetch(make_kv(m, 200.0), make_kv(m, 300.0));

        // The cache returns only the live window plus the new tokens.
        let returned_key_axis = ffi::array_shape(&cont_k)[2];
        assert_eq!(
            returned_key_axis,
            live_len_before + m,
            "Fp16 update_and_fetch must return live_len + new tokens"
        );
        assert_eq!(
            returned_key_axis,
            cache.live_len(),
            "returned key axis must equal the post-update live window"
        );
        assert_ne!(
            returned_key_axis,
            offset_before + m,
            "returned key axis must NOT equal offset + new tokens (the buggy assumption)"
        );

        // The correct (live_len-sized) prefill mask key axis matches the
        // returned K/V key axis.
        let correct_mask = crate::utils::create_causal_mask(m, live_len_before);
        let correct_klen = *ffi::array_shape(&correct_mask).last().unwrap();
        assert_eq!(
            correct_klen, returned_key_axis,
            "create_causal_mask(m, live_len) key axis must match the returned K/V"
        );

        // The buggy (offset-sized) mask is strictly wider than the returned
        // K/V; that mismatch is what crashes the attention broadcast.
        let buggy_mask = crate::utils::create_causal_mask(m, offset_before);
        let buggy_klen = *ffi::array_shape(&buggy_mask).last().unwrap();
        assert!(
            buggy_klen > returned_key_axis,
            "offset-sized mask ({buggy_klen}) must be wider than the returned K/V ({returned_key_axis})"
        );
    }

    /// End-to-end batch grow + shrink sequence: start with one sequence,
    /// admit a second mid-decode (extend), then evict the first
    /// (filter_in_place). Per-row offsets must remain coherent throughout.
    /// This is the strongest unit-level regression.
    #[test]
    fn batched_metadata_extend_grow_then_shrink_preserves_per_row_state() {
        let mut cache_a = KVCache::new();
        cache_a.offset = 5; // ongoing decode at position 5
        let mut cache_b = KVCache::new();
        cache_b.offset = 3; // freshly prefilled at position 3

        // Round 1: only cache_a in the batch.
        let mut metadata = {
            let caches = vec![&mut cache_a];
            BatchedAttentionMetadata::uniform_kv_caches(&caches, 1, 0).unwrap()
        };
        assert_eq!(metadata.rope_offsets, vec![5]);
        assert_eq!(metadata.kv_lens, vec![6]);

        // Mid-decode admission of cache_b: extend metadata with the new
        // sequence's per-row state.
        let new_metadata = {
            let caches = vec![&mut cache_b];
            BatchedAttentionMetadata::uniform_kv_caches(&caches, 1, 0).unwrap()
        };
        metadata.extend(&new_metadata).unwrap();

        // Per-row vectors must reflect both sequences' actual offsets.
        // This is the core property: even when the second batch was
        // "uniform" by itself (one row), extension preserves per-row
        // shape rather than collapsing to a scalar fast-path.
        assert_eq!(metadata.rope_offsets, vec![5, 3]);
        assert_eq!(metadata.kv_lens, vec![6, 4]);
        assert_eq!(metadata.len(), 2);
        metadata.assert_consistent().unwrap();

        // Mid-decode eviction of cache_a: filter to keep only row 1.
        // After this, the batch is "uniform" again (single row), but
        // the per-row vector shape must still hold.
        metadata.filter_in_place(&[1]).unwrap();
        assert_eq!(metadata.rope_offsets, vec![3]);
        assert_eq!(metadata.kv_lens, vec![4]);
        assert_eq!(metadata.len(), 1);
        metadata.assert_consistent().unwrap();
    }

    /// `extend` rejects metadata with mismatched per-row vector lengths,
    /// catching any regression that re-introduces a uniformity-collapsing
    /// optimization through a public field assignment.
    #[test]
    fn batched_metadata_extend_rejects_inconsistent_input() {
        let mut left = BatchedAttentionMetadata {
            rope_offsets: vec![0],
            query_lens: vec![1],
            kv_lens: vec![1],
            window_sizes: vec![0],
        };
        let inconsistent_right = BatchedAttentionMetadata {
            rope_offsets: vec![0, 0],
            query_lens: vec![1], // length 1 instead of 2 — bug
            kv_lens: vec![1, 1],
            window_sizes: vec![0, 0],
        };

        let err = left.extend(&inconsistent_right).unwrap_err();
        assert!(
            err.contains("query_lens"),
            "extend must reject mismatched per-row vectors: {err}"
        );

        // The left side must remain unchanged on error.
        assert_eq!(left.rope_offsets, vec![0]);
        assert_eq!(left.kv_lens, vec![1]);
        left.assert_consistent().unwrap();
    }

    /// `filter_in_place` rejects out-of-range and duplicate indices and
    /// preserves the original state on error.
    #[test]
    fn batched_metadata_filter_rejects_invalid_indices() {
        let original = BatchedAttentionMetadata {
            rope_offsets: vec![1, 2, 3],
            query_lens: vec![1, 1, 1],
            kv_lens: vec![2, 3, 4],
            window_sizes: vec![0, 0, 0],
        };

        let mut m = original.clone();
        let err = m.filter_in_place(&[0, 5]).unwrap_err();
        assert!(err.contains("out of range"), "expected range error: {err}");
        assert_eq!(m, original, "filter must not partially mutate on error");

        let mut m = original.clone();
        let err = m.filter_in_place(&[0, 0]).unwrap_err();
        assert!(err.contains("duplicate"), "expected duplicate error: {err}");
        assert_eq!(m, original, "filter must not partially mutate on error");
    }

    /// `assert_consistent` fails when per-row vectors disagree on length,
    /// even though all four fields are public. This protects future
    /// callers from constructing inconsistent metadata via direct field
    /// assignment — the upstream `mlx-vlm` PR #1110 hazard pattern in
    /// disguise.
    #[test]
    fn batched_metadata_assert_consistent_catches_field_skew() {
        let m = BatchedAttentionMetadata {
            rope_offsets: vec![0, 1],
            query_lens: vec![1], // inconsistent
            kv_lens: vec![1, 2],
            window_sizes: vec![0, 0],
        };
        let err = m.assert_consistent().unwrap_err();
        assert!(
            err.contains("query_lens"),
            "expected query_lens error: {err}"
        );

        let m = BatchedAttentionMetadata {
            rope_offsets: vec![0, 1],
            query_lens: vec![1, 1],
            kv_lens: vec![1], // inconsistent
            window_sizes: vec![0, 0],
        };
        let err = m.assert_consistent().unwrap_err();
        assert!(err.contains("kv_lens"), "expected kv_lens error: {err}");

        let m = BatchedAttentionMetadata {
            rope_offsets: vec![0, 1],
            query_lens: vec![1, 1],
            kv_lens: vec![1, 2],
            window_sizes: vec![0], // inconsistent
        };
        let err = m.assert_consistent().unwrap_err();
        assert!(
            err.contains("window_sizes"),
            "expected window_sizes error: {err}"
        );
    }

    /// Integration coverage: build metadata from caches that include a
    /// `Turbo4Asym`-mode KVCache alongside an `Fp16` KVCache. Their
    /// scalar `cache.offset` semantics are identical, so the per-row
    /// metadata stays correct across modes — the property that makes
    /// the upstream Python crash impossible to reach in mlxcel's
    /// architecture.
    #[test]
    fn batched_metadata_handles_mixed_mode_caches() {
        let mut fp16_cache = KVCache::new();
        fp16_cache.offset = 7;
        let mut turbo_cache = KVCache::new_with_mode(KVCacheMode::Turbo4Asym);
        turbo_cache.offset = 11;

        let caches = vec![&mut fp16_cache, &mut turbo_cache];
        let metadata = BatchedAttentionMetadata::from_kv_caches(&caches, &[1, 1], &[0, 0]).unwrap();

        assert_eq!(metadata.rope_offsets, vec![7, 11]);
        assert_eq!(metadata.kv_lens, vec![8, 12]);
        assert_eq!(metadata.len(), 2);
        metadata.assert_consistent().unwrap();
    }
}

#[cfg(test)]
#[path = "cache/rotating_ring_tests.rs"]
mod rotating_ring_tests;

#[cfg(test)]
#[path = "cache/rotating_turbo_window_tests.rs"]
mod rotating_turbo_window_tests;
