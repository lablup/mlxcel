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

use super::*;

impl BatchScheduler {
    /// Open a sequence on the engine and apply the configured KV cache mode
    /// to it. The error is the engine's: [`EngineError::Prepare`] when the
    /// model refused the sequence, otherwise a capacity failure; see
    /// [`allocation_failure_message`] for what a request is told.
    pub(super) fn allocate_sequence_state(&mut self) -> Result<SequenceId, EngineError> {
        match self.open_sequence_state() {
            // Decode pad rows (#3667) take pool slots only while no request
            // needs them: give the slots back and try once more, so a
            // request sees the capacity it always had.
            Err(EngineError::Open(_)) if !self.decode_pad_rows.is_empty() => {
                self.release_decode_pad_rows();
                self.open_sequence_state()
            }
            opened => opened,
        }
    }

    /// [`Self::allocate_sequence_state`] without the pad-row eviction: the
    /// open itself, for a request once the slots are free and for a pad row,
    /// which must never evict its siblings.
    pub(super) fn open_sequence_state(&mut self) -> Result<SequenceId, EngineError> {
        let layout_override = self.sequence_state_layout_override();
        let seq_id = self
            .engine
            .open(mlxcel_core::engine::SequenceSpec { layout_override })?;
        // `open` runs the model's `prepare_sequence_state` before the mode
        // upgrade below (main ran it after). That hook takes only the id and
        // the model never holds the pool, so it cannot observe the pool
        // caches' modes either way.
        //
        // apply the configured KV cache mode (with
        // Boundary-V policy for Turbo4 modes) to the freshly allocated
        // per-layer caches. `model.make_caches()` always returns Fp16
        // caches; this step upgrades them to the requested mode while
        // keeping boundary layers at FP16 quality. No-op when the
        // configured mode is `Fp16`.
        self.apply_kv_cache_mode_to(seq_id);
        self.configure_sliding_retention();
        Ok(seq_id)
    }
}

/// The text a request is answered with when its sequence could not be
/// allocated (#2727). A model that refused to prepare the sequence already
/// chose a client-safe message, which is passed through as is; every other
/// cause is capacity (pool slots, the paged budget) and keeps the `Server
/// busy` label.
pub(super) fn allocation_failure_message(err: &EngineError) -> String {
    match err {
        EngineError::Prepare(msg) => msg.clone(),
        other => format!("Server busy: {other}"),
    }
}

impl BatchScheduler {
    /// Apply the configured `kv_cache_mode` to every per-layer cache of
    /// `seq_id` (with the Boundary-V upgrade for Turbo4 modes).
    ///
    /// No-op for `KVCacheMode::Fp16` — the cache pool already returns
    /// FP16 caches from `model.make_caches()`. For Turbo4 modes the
    /// per-layer mode is resolved via
    /// [`mlxcel_core::cache::turbo::resolve_layer_modes`] so boundary
    /// layers stay FP16 for quality.
    ///
    /// when [`BatchKvQuantConfig::is_enabled`] returns
    /// `true`, the per-layer mode table is sourced from
    /// [`BatchKvQuantConfig::resolve_layer_modes`] instead — that table
    /// honours the `skip_last_layer` policy, which is distinct from
    /// (and composes with) the existing Boundary-V mechanism.
    ///
    /// Used by: [`Self::allocate_sequence_state`].
    pub(super) fn apply_kv_cache_mode_to(&mut self, seq_id: SequenceId) {
        let batch_kv_quant = self.batch_kv_quant;
        let kv_cache_mode = self.kv_cache_mode;
        let requested_boundary_layers = mlxcel_core::cache::turbo::boundary_v_layers_from_env();
        let Some(caches) = self.engine.pool_mut().get_caches_mut(seq_id) else {
            return;
        };
        if caches.is_empty() {
            // Model-owned / paged sequences without dense placeholder
            // caches — nothing to upgrade. The model's own decode path
            // is responsible for honoring the configured mode.
            return;
        }
        let layer_modes = if batch_kv_quant.is_enabled() {
            batch_kv_quant.resolve_layer_modes(caches.len())
        } else {
            mlxcel_core::cache::turbo::resolve_layer_modes(
                kv_cache_mode,
                caches.len(),
                requested_boundary_layers,
            )
        };
        for (cache, mode) in caches.iter_mut().zip(layer_modes) {
            cache.mode = mode;
        }
    }

    pub(super) fn resolved_kv_cache_layer_modes(&self, n_layers: usize) -> Vec<KVCacheMode> {
        if self.batch_kv_quant.is_enabled() {
            return self.batch_kv_quant.resolve_layer_modes(n_layers);
        }
        let requested = mlxcel_core::cache::turbo::boundary_v_layers_from_env();
        mlxcel_core::cache::turbo::resolve_layer_modes(self.kv_cache_mode, n_layers, requested)
    }

    pub(super) fn configured_model_kv_cache_layer_modes(&self) -> Vec<KVCacheMode> {
        self.resolved_kv_cache_layer_modes(self.engine.model().num_layers())
    }

    pub(super) fn inject_model_owned_kv_cache_modes(&self) {
        self.engine
            .model()
            .set_kv_cache_layer_modes(self.configured_model_kv_cache_layer_modes());
    }

    pub(super) fn log_effective_kv_cache_application(&self) {
        // A model-owned family reports the mode each cache actually stores:
        // one that refuses a mode (LongCat under Turbo) reports FP16 rather
        // than the request, a sliding-window layer whose `RotatingKVCache` falls back
        // to FP16 storage is not counted as applied (issue #2783), and a
        // layer with no KV cache (linear attention, SSM, recurrent, conv) is
        // counted apart as stateless (issue #2790). Only a dense model, whose
        // caches the scheduler builds from the table, reports `None`.
        let modes = self
            .engine
            .model()
            .kv_cache_storage_modes()
            .unwrap_or_else(|| {
                self.configured_model_kv_cache_layer_modes()
                    .into_iter()
                    .map(Some)
                    .collect()
            });
        let effective_mode = if self.batch_kv_quant.is_enabled() {
            self.batch_kv_quant.base_mode()
        } else {
            self.kv_cache_mode
        };
        let summary = KvStorageSummary::of(&modes, effective_mode);
        tracing::info!(
            kv_cache_mode_effective = %effective_mode,
            kv_cache_mode_applied_layers = summary.applied,
            kv_cache_mode_total_layers = summary.total,
            kv_cache_mode_stateless_layers = summary.stateless,
            "resolved KV cache mode applied to model caches"
        );
        // A family that reuses prefixes only through model-state snapshots
        // never stores one under a KV mode a snapshot cannot carry, and the
        // only other sign of that is `cached_tokens` staying at zero (issue
        // #3250). The prompt cache is installed before the KV mode in the
        // server's builder chain, so it is known here.
        if self.prompt_cache.is_some()
            && self.engine.model().supports_snapshot_reuse()
            && let Some(mode) = self.snapshot_unsupported_kv_mode()
        {
            tracing::warn!(
                kv_cache_mode = %mode,
                "prompt-cache prefix reuse is disabled for this model: its {mode} KV cache cannot be stored in a model-state snapshot, so every request prefills its whole prompt. Use `--cache-type-k fp16 --cache-type-v fp16` to turn prefix reuse back on"
            );
        }
    }

    /// The first KV mode a layer of the model stores that a model-state
    /// snapshot cannot carry (`Turbo4Delegated` or `Turbo3Asym` on a
    /// full-attention layer), or `None`.
    ///
    /// Read from the model's own storage table and from nothing else. A model
    /// that reports no table is not judged: the configured table says what was
    /// requested, not what a family that ignores it stores, and declining a
    /// donation on a guess would turn off reuse that works.
    pub(super) fn snapshot_unsupported_kv_mode(&self) -> Option<KVCacheMode> {
        let modes = self.engine.model().kv_cache_storage_modes()?;
        crate::models::kv_snapshot::first_snapshot_unsupported_mode(&modes)
    }

    pub(super) fn validate_dense_detached_kv_modes(
        &self,
        dense: &mlxcel_core::cache::DetachedCacheSet,
    ) -> Result<(), String> {
        let expected = self.resolved_kv_cache_layer_modes(dense.num_layers());
        validate_dense_detached_kv_modes_against_table(dense, &expected)
    }

    /// Prepare Turbo4Delegated cache state before a sequence enters decode.
    ///
    /// `finish_prefill` has already emitted the first token; when that token
    /// also satisfies `max_tokens` or EOS, the sequence never decodes and this
    /// helper is intentionally not called.
    pub(super) fn prepare_turbo4_delegated_for_sequence_decode(&mut self, seq_id: SequenceId) {
        let Some(caches) = self.engine.pool_mut().get_caches_mut(seq_id) else {
            return;
        };
        for cache in caches {
            cache.prepare_turbo4_delegated_for_decode();
        }
    }

    /// Enforce the resolved KV bound on a sequence's caches by context
    /// shifting (#1472, b10621 `--context-shift`).
    ///
    /// With shifting disabled (the default, upstream's too) this is a no-op:
    /// admission refuses an over-long prompt and the decode loop stops a
    /// sequence before its next token would overflow, so nothing here needs
    /// trimming. With it enabled, every plain `KVCache` layer whose live
    /// window exceeds the bound is front-trimmed keeping the sequence's
    /// resolved `keep` prefix (clamped to `bound - 4`, upstream's
    /// `n_ctx - 4` margin) and discarding `max(excess, resolved discard)`
    /// tokens past it, where the resolved discard is the request's
    /// `n_discard` or half of the non-retained window (upstream's `0`
    /// default). Discarding at least the excess is what keeps the cap an
    /// invariant when a prefill chunk overshoots it.
    ///
    /// Turbo-mode caches return `0` from `KVCache::trim_front_keep_sink`
    /// (safe no-op, see its per-mode support matrix). Sliding-window models
    /// manage their own internal `RotatingKVCache` and are never stored in
    /// the pool's `Vec<KVCache>`, so they are unaffected.
    ///
    /// ** H1**: `max_kv_size` has already been validated to fit
    /// in `i32` by [`crate::server::cli_input::resolve_max_kv_size`], so
    /// the `i32::try_from` here is a defensive belt-and-suspenders fallback
    /// — it returns silently rather than panicking, because the validation
    /// at startup ensures we never reach the failure branch in practice.
    /// We compare against `cache.live_len()` (not `cache.offset`) so the
    /// cap is enforced on the **live window** — the monotonic `offset`
    /// keeps growing past the cap by design.
    ///
    /// ** H2**: called from every cache-mutating path:
    /// [`Self::execute_full_prefill`], [`Self::start_chunked_prefill`],
    /// [`Self::continue_chunked_prefill`], [`Self::decode_single_step`],
    /// and [`Self::execute_batched_decode`].
    pub(super) fn enforce_max_kv_size_for(
        &mut self,
        seq_id: SequenceId,
        retention: SequenceRetention,
    ) {
        let Some(max) = self.max_kv_size else {
            return;
        };
        if !self.context_retention.context_shift {
            // The bound is enforced by refusal and by the decode-loop stop
            // (`truncated: true`), never by a silent trim; see the method
            // docs and `docs/llama-server-compat.md`'s migration note.
            return;
        }
        // Defensive: even though `resolve_max_kv_size` already clamps this
        // to `i32::MAX` at startup, a future caller that bypasses the CLI
        // validation could still construct an out-of-range scheduler. Use
        // `checked` arithmetic so the worst case is a no-op trim rather
        // than a wraparound that corrupts every cache.
        let Ok(max_i32) = i32::try_from(max) else {
            tracing::error!(
                "--max-kv-size value {max} does not fit in i32; skipping trim. \
                 This should have been rejected by ServerStartupInput::into_startup_config — \
                 please file a bug if you see this in production."
            );
            return;
        };
        let Some(caches) = self.engine.pool_mut().get_caches_mut(seq_id) else {
            return;
        };
        let keep = clamp_keep(retention.keep, max_i32);
        let requested_discard =
            i32::try_from(retention.discard.clamp(0, i64::from(i32::MAX))).unwrap_or(i32::MAX);
        for cache in caches {
            // `live_len() = offset - live_start`. We trim against the live
            // window length (what attention sees), not the monotonic
            // `offset` (which keeps growing by design — RoPE invariant in `KVCache::trim_front`).
            let live_len = cache.live_len();
            // `checked_sub` so a future arithmetic regression cannot
            // silently wrap into a negative trim depth that produces a
            // 4-billion-element slice and crashes Metal.
            let Some(excess) = live_len.checked_sub(max_i32).filter(|excess| *excess > 0) else {
                continue;
            };
            let trim = context_shift_trim_depth(live_len, excess, keep, requested_discard);
            cache.trim_front_keep_sink(trim, keep);
        }
    }

    /// Tokens a context shift keeps at the front of the window under
    /// `retention`; 0 when nothing shifts.
    ///
    /// Used by: `rope_reencode`
    pub(super) fn context_shift_keep(&self, retention: SequenceRetention) -> usize {
        self.max_kv_size
            .and_then(|max| i32::try_from(max).ok())
            .map_or(0, |max| clamp_keep(retention.keep, max) as usize)
    }

    pub(super) fn sequence_state_layout_override(&self) -> Option<SequenceStateLayout> {
        if self.decode_storage_backend != DecodeStorageBackend::Paged
            && !self.paged_sliding_family()
        {
            return None;
        }

        let num_layers = self.engine.model().num_layers();
        // prefer the batched KV quant config when active so
        // its `base_mode()` drives paged-layout selection (Turbo-aware
        // when scheme is TurboQuant, otherwise the legacy uniform path).
        let effective_mode = if self.batch_kv_quant.is_enabled() {
            self.batch_kv_quant.base_mode()
        } else {
            self.kv_cache_mode
        };
        // when a Turbo4 cache mode is configured, build a
        // packed-aware paged layout so per-page
        // sidecar accounting and detach/adopt round-trip work correctly.
        // Fp16/Int8 keep the historical `PagedKvLayout::uniform` path —
        // bit-identical to earlier.
        #[cfg(test)]
        let block_size = self
            .paged_block_size_override
            .unwrap_or(DEFAULT_PAGED_BLOCK_SIZE);
        #[cfg(not(test))]
        let block_size = DEFAULT_PAGED_BLOCK_SIZE;

        let paged_layout = if Self::is_turbo_mode(effective_mode) {
            // The actual per-token packed sidecar size depends on the
            // model's V head_dim, which is not known to the scheduler
            // at construction time (the dense `KVCache::update_turbo4_*`
            // path lazily allocates the right shape on first write).
            // We charge a per-block budget equal to `block_size`
            // as a placeholder so the layout passes the
            // `bytes % block_size == 0` validation in
            // [`PagedKvLayout::new_with_mode`]; the runtime
            // `turbo_sidecars.nbytes()` reports the true footprint via
            // `CachePool::memory_usage_bytes`.
            let sidecar_bytes_per_block = block_size;
            PagedKvLayout::uniform_with_mode(
                num_layers,
                block_size,
                block_size,
                effective_mode,
                sidecar_bytes_per_block,
            )
            .expect("valid paged Turbo4 decode layout")
        } else {
            // Carry the actual cache mode so the pool-backing gate in
            // `CachePool::allocate_with_layout` (`paged_layout.cache_mode ==
            // Fp16`) pool-backs ONLY genuine Fp16 sequences. Int8 (and
            // Turbo3Asym) keep their dense KV path — memory saving preserved —
            // until the pool gains native quantized storage; these modes carry
            // no per-page sidecars, so the sidecar budget is 0 (uniform_with_mode
            // treats non-Turbo4 modes as sidecar-free).
            PagedKvLayout::uniform_with_mode(num_layers, block_size, block_size, effective_mode, 0)
                .expect("valid paged decode layout")
        };
        Some(SequenceStateLayout::paged_kv_cache(paged_layout))
    }

    /// Whether the supplied KV cache mode requires Turbo*-aware paged
    /// layout (per-page sidecar storage on `PagedBlockPool`) and is
    /// **incompatible** with the `--max-kv-size` cap.
    ///
    /// All Turbo modes carry per-token rotation state in their sidecars
    /// (`turbo_params` / `turbo3_params` / `v_packed` / `v_norms` /
    /// `cold_offset`) that `KVCache::trim_front` cannot safely truncate
    /// from the head. H3: `Turbo3Asym` belongs in this set
    /// the 3-bit V sidecars (`v_packed` with 24-bit groups + `v_norms`)
    /// have the same per-token contract as `Turbo4*`. Omitting it from
    /// this match silently allowed `--max-kv-size` + `fp16+turbo3` to ship
    /// without the operator-facing warning that the cap will not be
    /// honoured on the V side.
    ///
    /// Used by: scheduler dispatch for sequence allocation, the
    /// `--max-kv-size` + Turbo combination warning.
    #[inline]
    pub(super) fn is_turbo_mode(mode: KVCacheMode) -> bool {
        matches!(
            mode,
            KVCacheMode::Turbo4Asym
                | KVCacheMode::Turbo4
                | KVCacheMode::Turbo4Delegated
                | KVCacheMode::Turbo3Asym
        )
    }

    pub(super) fn sync_sequence_storage(&mut self, seq_id: SequenceId) {
        self.engine.sync_sequence_storage(seq_id);
    }
}

/// The retained prefix of a context shift, clamped so a shift always has room
/// to free: upstream's `n_keep = std::min(slot.n_ctx - 4, n_keep)`.
fn clamp_keep(keep: i64, max: i32) -> i32 {
    i32::try_from(keep.clamp(0, i64::from(max - 4).max(0))).unwrap_or(0)
}

/// Per-layer counts of a KV storage report (issue #2790): `applied` layers
/// store the effective mode, `total` layers hold a KV cache at all, and
/// `stateless` layers hold none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct KvStorageSummary {
    pub(super) applied: usize,
    pub(super) total: usize,
    pub(super) stateless: usize,
}

impl KvStorageSummary {
    pub(super) fn of(modes: &[Option<KVCacheMode>], effective: KVCacheMode) -> Self {
        let total = modes.iter().filter(|mode| mode.is_some()).count();
        Self {
            applied: modes
                .iter()
                .filter(|mode| **mode == Some(effective))
                .count(),
            total,
            stateless: modes.len() - total,
        }
    }
}

#[cfg(test)]
mod kv_storage_summary_tests {
    use super::*;

    #[test]
    fn stateless_layers_count_toward_neither_applied_nor_total() {
        let modes = [
            None,
            Some(KVCacheMode::Int8),
            None,
            Some(KVCacheMode::Fp16),
            Some(KVCacheMode::Int8),
        ];
        assert_eq!(
            KvStorageSummary::of(&modes, KVCacheMode::Int8),
            KvStorageSummary {
                applied: 2,
                total: 3,
                stateless: 2,
            }
        );
    }

    #[test]
    fn an_all_recurrent_model_applies_nothing() {
        assert_eq!(
            KvStorageSummary::of(&[None, None], KVCacheMode::Int8),
            KvStorageSummary {
                applied: 0,
                total: 0,
                stateless: 2,
            }
        );
    }
}

#[cfg(test)]
mod allocation_failure_message_tests {
    use super::*;

    /// A refused prepare is passed through as the model's client-safe text,
    /// without the `Server busy` label (#2727).
    #[test]
    fn prepare_refusal_is_not_labelled_server_busy() {
        let msg = allocation_failure_message(&EngineError::Prepare(
            "model pipeline could not prepare this request; see the server log for the stage error"
                .to_string(),
        ));
        assert!(msg.starts_with("model pipeline could not prepare"), "{msg}");
        assert!(!msg.contains("Server busy"), "{msg}");
    }

    /// Pool and budget exhaustion keep the `Server busy` label.
    #[test]
    fn capacity_failure_keeps_server_busy_label() {
        let msg = allocation_failure_message(&EngineError::Open("pool full".to_string()));
        assert!(msg.starts_with("Server busy: "), "{msg}");
        assert!(msg.contains("pool full"), "{msg}");
    }
}
