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
use crate::models::qwen4_exp_token_only_gate::token_only_declined_width;

impl BatchScheduler {
    /// Create a new batch scheduler, taking ownership of the model and channel.
    ///
    /// Currently unused at the call site (`with_config` is what production
    /// constructs) but retained as a convenience for future tests/benches.
    /// The scheduler API is `pub(crate)` after the refactor so
    /// `dead_code` is silenced explicitly rather than dropped, keeping the
    /// preserved-behavior intent visible.
    #[allow(dead_code)]
    pub(crate) fn new(
        model: LoadedModel,
        tokenizer: MlxcelTokenizer,
        config_eos: Vec<i32>,
        request_rx: mpsc::Receiver<ModelRequest>,
        max_batch_size: usize,
        max_queue_depth: usize,
        batch_metrics: Arc<BatchMetrics>,
    ) -> Self {
        Self::with_config(
            model,
            tokenizer,
            config_eos,
            request_rx,
            max_batch_size,
            max_queue_depth,
            batch_metrics,
            Arc::new(BatchObservability::new()),
            0,
            false,
            PreemptionPolicy::default(),
            1,
            DecodeStorageBackend::Dense,
        )
    }

    /// Create a new batch scheduler with chunked-prefill and preemption config.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_config(
        model: LoadedModel,
        tokenizer: MlxcelTokenizer,
        config_eos: Vec<i32>,
        request_rx: mpsc::Receiver<ModelRequest>,
        max_batch_size: usize,
        max_queue_depth: usize,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
        prefill_chunk_size: usize,
        enable_preemption: bool,
        preemption_policy: PreemptionPolicy,
        max_batch_prefill: usize,
        decode_storage_backend: DecodeStorageBackend,
    ) -> Self {
        // The model worker builds a scheduler per idle-sleep wake on a thread
        // that lives as long as the server, so a fresh handle here would leave
        // a stream behind each time (#4357).
        let generation_stream = shared_thread_local_generation_stream();
        let max_batch_size = max_batch_size.max(1);
        let effective_decode_storage = effective_decode_storage_backend(
            decode_storage_backend,
            max_batch_size,
            model.supports_batching(),
            model.supports_paged_decode_backend(),
        );
        if decode_storage_backend == DecodeStorageBackend::Paged
            && effective_decode_storage != decode_storage_backend
        {
            tracing::info!(
                "Paged decode storage requested but unavailable for this worker; falling back to dense"
            );
            batch_observability.record_decode_storage_fallback();
        }
        // Non-batching models use lightweight placeholder entries in the pool
        // (no real KV caches), so we size the pool to cover both the active
        // batch and the prefill queue so requests can be queued while another
        // sequence is generating. The `--no-batch` worker passes an unbounded
        // queue (`usize::MAX`), which must not wrap to a pool of none (#4619).
        let pool_capacity = max_batch_size.saturating_add(max_queue_depth);
        // issue #350: resolve the model's reserved output-illegal placeholder
        // ids once, before `model` is moved into the scheduler. Empty for
        // non-multimodal models (zero cost on the enqueue path).
        let model_output_suppressed = model.output_suppressed_token_ids();
        Self {
            engine: Engine::new(model, CachePool::new(pool_capacity)),
            prefill_queue: PrefillQueue::with_capacity(max_queue_depth),
            active_batch: ActiveBatch::new(max_batch_size),
            tokenizer: Arc::new(tokenizer),
            forced_reasoning_message: std::cell::RefCell::new(None),
            sleep_idle: None,
            idle_sleep_due: false,
            lora_runtime: None,
            lora_applied: None,
            generation_stream,
            request_rx,
            batch_metrics,
            batch_observability,
            config_eos,
            request_memory_worker_path: true,
            prefill_chunk_policy: mlxcel_core::prefill_plan::PrefillChunkPolicy::resolve(Some(
                prefill_chunk_size,
            )),
            enable_preemption,
            preemption_policy,
            chunked_prefill_seq: None,
            #[cfg(test)]
            prefill_forward_lengths: Vec::new(),
            #[cfg(test)]
            request_memory_test_inputs: None,
            // A one-wide decode batch has nothing to mix a prefill into, and
            // that is also exactly b10621's `--no-cont-batching` gate:
            // upstream adds pending prompts to the batch only when
            // `params_base.cont_batching || batch.size() == 0`
            // (server-context.cpp). `--no-cont-batching` resolves to
            // `--max-batch-size 1` here, so anding the two makes the flag stop
            // prefill/decode interleaving outright rather than only pinning
            // the decode width, which is what upstream's `-nocb` does (#1473).
            mixed_step_enabled: mixed_step_enabled() && max_batch_size > 1,
            // #1011: resolve the env override / shipped default now;
            // `with_prefill_grant_interval` overrides this later with an
            // explicit CLI value when one was passed.
            prefill_grant_interval: resolve_prefill_grant_interval(None),
            max_num_batched_tokens: super::super::tick_policy::max_num_batched_tokens_default(),
            budget_inactive_warned: Arc::new(AtomicBool::new(false)),
            pending_budgeted_step: None,
            prefill_chunk_override: None,
            paged_admission_watermark: DEFAULT_KV_ADMISSION_WATERMARK,
            decode_ticks_since_prefill_grant: 0,
            shutdown_requested: false,
            recent_finishes: std::collections::VecDeque::new(),
            consecutive_decode_eval_failures: 0,
            max_batch_prefill: max_batch_prefill.max(1),
            // #715: resolve the batched-prefill token budget from the env
            // override or the derived default (`2 * max_batch_prefill *
            // min(prefill_chunk_size, 512)`). `with_max_batch_prefill_tokens` overrides
            // this later with an explicit CLI value when one was passed.
            max_batch_prefill_tokens: resolve_max_batch_prefill_tokens(
                None,
                prefill_chunk_size,
                max_batch_prefill.max(1),
            ),
            decode_storage_backend: effective_decode_storage,
            #[cfg(test)]
            paged_block_size_override: None,
            vision_caches: Rc::new(ModelVisionCaches::new(
                crate::vision::feature_cache::DEFAULT_VISION_CACHE_SIZE,
            )),
            token_bias: TokenBiasMap::default(),
            dry_vocab_texts: None,
            dry_breaker_cache: std::collections::HashMap::new(),
            model_output_suppressed,
            xtc_newline_token_ids: Vec::new(),
            reasoning_budget: None,
            thinking_token_ids: None,
            prompt_cache: None,
            prompt_cache_seq_ctx: std::collections::HashMap::new(),
            external_prefix: None,
            prompt_cache_prompt_end_stored: std::collections::HashSet::new(),
            burst_boundary_captured: std::collections::HashSet::new(),
            prompt_cache_boundary_adopted: std::collections::HashSet::new(),
            snapshot_growth_gate: super::prompt_cache::default_snapshot_growth_gate(),
            prompt_cache_adopted_lineage: std::collections::HashMap::new(),
            prompt_cache_warmups: std::collections::VecDeque::new(),
            kv_cache_mode: KVCacheMode::Fp16,
            paged_kv_scales: None,
            batch_kv_quant: BatchKvQuantConfig::default(),
            max_kv_size: None,
            shared_kv_budget: None,
            shared_budget_burst_decline_logged: false,
            context_retention: ContextRetentionPolicy::default(),
            context_shift_forced_off: false,
            context_shift_fallback_warned: Arc::new(AtomicBool::new(false)),
            swa_full: false,
            swa_full_model_type: None,
            swa_full_no_effect_warned: Arc::new(AtomicBool::new(false)),
            model_owned_slot_holder: None,
            // multimodal prefix-cache sharing stays off until the operator
            // opts in via `with_vlm_prefix_cache` (#124 step c).
            enable_vlm_prefix_cache: false,
            // dispatch defaults to Disabled so the scheduler's
            // hot path stays bit-exact for the non-speculative case. The
            // worker thread overrides this via `with_speculative_dispatch`
            // when the operator passed `--draft-model`.
            speculative_dispatch: crate::server::SpeculativeDispatch::Disabled,
            // empty slot, populated lazily on the first
            // speculative request when `speculative_dispatch` is
            // kind-specific. `with_speculative_dispatch` rebuilds this
            // slot from the dispatch passed by the worker.
            speculative_drafter_slot:
                crate::server::batch::speculative_burst::WorkerDrafterSlot::from_dispatch(
                    &crate::server::SpeculativeDispatch::Disabled,
                ),
            prompt_lookup_widths_warmed: false,
            full_model_drafter: None,
            full_model_input_vocab: None,
            // No adaptive MTP policy until `with_mtp_policy` builds one for an
            // MTP dispatch. The non-speculative hot path never touches it.
            mtp_policy: None,
            // No tick-cooperative slice in flight at startup (issue #734),
            // and nothing waiting for a slot grant (issue #746).
            speculative_slice: None,
            speculative_slice_yielded: false,
            dflash_handback: None,
            speculative_slice_backlog: std::collections::VecDeque::new(),
            speculative_slice_grant_slices: 0,
            speculative_slice_grant_budget: 0,
            speculative_short_rounds: 0,
            handoff_shape: None,
            pending_import: None,
            decode_lookahead: None,
            step_inputs: Default::default(),
            decode_padding: mlxcel_core::step_inputs::padding_enabled(),
            decode_graph_mode: mlxcel_core::step_graph::mode(),
            decode_graph_max_bucket: mlxcel_core::step_graph::max_bucket(),
            decode_graph_pipeline: mlxcel_core::step_graph::pipeline_requested(),
            admission_join: admission_join::admission_join_requested(),
            #[cfg(test)]
            admission_joins: 0,
            output_worker: None,
            decode_pad_rows: Vec::new(),
            rope_reencodes: std::collections::HashMap::new(),
            #[cfg(test)]
            decode_padded_forwards: 0,
            // Honor MLXCEL_FORCE_SYNC=1 as the pipeline kill switch, probed once
            // here (the server worker is long-lived, so a per-tick getenv would
            // be pure overhead).
            lookahead_force_sync: mlxcel_core::engine::force_sync_requested(),
            #[cfg(test)]
            decode_forward_calls: 0,
        }
    }

    /// Install the adaptive server chunk policy after the compatibility
    /// constructor has derived budgets from its alone value.
    pub fn with_prefill_chunk_policy(
        mut self,
        policy: mlxcel_core::prefill_plan::PrefillChunkPolicy,
    ) -> Self {
        self.prefill_chunk_policy = policy;
        self
    }

    /// Override the #715 batched-prefill padded-token budget with the explicit
    /// CLI/config value (`--max-batch-prefill-tokens`).
    ///
    /// `configured` is `None` when the flag was not passed (keep the env value
    /// or the derived default already resolved in [`Self::with_config`]),
    /// `Some(0)` for the uncapped escape hatch, or `Some(n)` for an explicit
    /// cap. An explicit value wins over `MLXCEL_MAX_BATCH_PREFILL_TOKENS` (see
    /// [`resolve_max_batch_prefill_tokens`]).
    pub fn with_max_batch_prefill_tokens(mut self, configured: Option<usize>) -> Self {
        self.max_batch_prefill_tokens = resolve_max_batch_prefill_tokens(
            configured,
            self.prefill_chunk_policy.alone,
            self.max_batch_prefill,
        );
        self
    }

    /// Override the #1011 prefill fairness interval with the explicit
    /// CLI/config value (`--prefill-grant-interval`).
    ///
    /// `None` keeps whatever [`Self::with_config`] resolved from
    /// `MLXCEL_PREFILL_GRANT_INTERVAL` or the shipped default; `Some(0)`
    /// disables the grant (pre-#1011 arbitration, unbounded parked-prefill
    /// wait); `Some(n)` sets an explicit interval.
    pub fn with_prefill_grant_interval(mut self, configured: Option<usize>) -> Self {
        self.prefill_grant_interval = resolve_prefill_grant_interval(configured);
        self
    }

    /// Set the per-step token budget (`--max-num-batched-tokens`, issue
    /// #3670). `None` keeps the classic tick alternation; `Some(n)` runs the
    /// budgeted planner whenever the scheduler can (see
    /// `BatchScheduler::budget_engaged`). `Some(0)` is treated as unset;
    /// startup refuses it before it gets here.
    pub fn with_max_num_batched_tokens(mut self, budget: Option<usize>) -> Self {
        self.max_num_batched_tokens = budget.filter(|&n| n > 0);
        self
    }

    /// Share the inactive-budget warning across this worker's scheduler builds.
    pub(crate) fn with_budget_inactive_warned(mut self, warned: Arc<AtomicBool>) -> Self {
        self.budget_inactive_warned = warned;
        self
    }

    /// Returns the configured per-step token budget. Exposed for tests.
    pub fn max_num_batched_tokens(&self) -> Option<usize> {
        self.max_num_batched_tokens
    }

    /// Install the paged KV admission watermark (issue #2088,
    /// `--kv-admission-watermark`): the fraction of the block budget a prefill
    /// admission keeps free for decode growth while rows are decoding. Clamped
    /// to `0.0..=MAX_KV_ADMISSION_WATERMARK`; inert without a block budget.
    pub fn with_paged_admission_watermark(mut self, fraction: f64) -> Self {
        self.paged_admission_watermark = clamp_kv_admission_watermark(fraction);
        self
    }

    /// Returns the resolved prefill fairness interval (0 = grant disabled).
    /// Exposed for tests.
    pub fn prefill_grant_interval(&self) -> u32 {
        self.prefill_grant_interval
    }

    /// Returns the resolved batched-prefill padded-token budget (0 = uncapped).
    /// Exposed for tests.
    pub fn max_batch_prefill_tokens(&self) -> usize {
        self.max_batch_prefill_tokens
    }

    /// Attach the server-wide KV cache quantization mode.
    ///
    /// When `mode == KVCacheMode::Fp16` this builder is a no-op — every new
    /// sequence keeps the default Fp16 caches and the paged layout uses
    /// `PagedKvLayout::uniform`. For Turbo4 modes (`Turbo4Asym`, `Turbo4`,
    /// `Turbo4Delegated`) the scheduler additionally picks
    /// [`PagedKvLayout::uniform_with_mode`] so per-page sidecars are
    /// reserved, preserving the cross-tenant isolation contract.
    ///
    /// [`KVCacheMode::Fp8E4m3`] (issue #3666) is a property of the paged
    /// pool, not of a sequence's caches: the per-sequence mode stays `Fp16`
    /// (so every pool-backing gate keyed on `Fp16` still routes sequences into
    /// the pool, and dense ring caches keep f16), and the pool is told to
    /// store E4M3 bytes. Scales from the checkpoint come through
    /// [`Self::with_paged_kv_scales`].
    pub fn with_kv_cache_mode(mut self, mode: KVCacheMode) -> Self {
        self.kv_cache_mode = mode.dense_storage_mode();
        let kv_dtype = if mode.is_paged_fp8() {
            mlxcel_core::cache::PagedKvDtype::Fp8E4m3
        } else {
            mlxcel_core::cache::PagedKvDtype::Native
        };
        let scales = self.paged_kv_scales.clone();
        // The worker validates fp8 applicability and scales before its memory
        // plan (`cli::kv_fp8::decide_paged_fp8`), and the pool has no storage
        // yet, so this cannot fail on the server path. If it ever does, keep
        // the pool native rather than store a dtype the plan did not size.
        if let Err(reason) = self.engine.pool_mut().set_paged_kv_dtype(kv_dtype, scales) {
            tracing::error!("paged KV storage dtype not applied, keeping f16: {reason}");
            let _ = self
                .engine
                .pool_mut()
                .set_paged_kv_dtype(mlxcel_core::cache::PagedKvDtype::Native, None);
            self.inject_model_owned_kv_cache_modes();
            return self;
        }
        if mode.is_paged_fp8() {
            tracing::info!(
                paged_kv_dtype = kv_dtype.label(),
                "paged KV pool stores fp8_e4m3 (per-layer scales: {}); dense caches outside the \
                 pool keep f16",
                if self.paged_kv_scales.is_some() {
                    "from the checkpoint"
                } else {
                    "1.0"
                }
            );
        }
        self.inject_model_owned_kv_cache_modes();
        self
    }

    /// Per-layer FP8 dequantization scales from the checkpoint (issue
    /// #3666). Call before [`Self::with_kv_cache_mode`]; `None` keeps 1.0.
    pub fn with_paged_kv_scales(
        mut self,
        scales: Option<Vec<mlxcel_core::cache::PagedKvScale>>,
    ) -> Self {
        self.paged_kv_scales = scales;
        self
    }

    /// The paged pool's configured K/V storage dtype (issue #3666).
    pub fn paged_kv_dtype(&self) -> mlxcel_core::cache::PagedKvDtype {
        self.engine.pool().paged_kv_dtype()
    }

    /// Returns the server-wide KV cache quantization mode (for tests).
    pub fn kv_cache_mode(&self) -> KVCacheMode {
        self.kv_cache_mode
    }

    /// Attach the server-wide batch KV quantization configuration
    ///
    /// When `config.is_enabled()` returns `true`, every newly-allocated
    /// sequence's per-layer caches are upgraded from the default Fp16
    /// to the resolved nominal [`KVCacheMode`], with the last layer
    /// optionally forced back to Fp16 per `config.skip_last_layer`. When
    /// `config.is_enabled()` is `false` (the default) this builder is a
    /// no-op and the legacy [`Self::with_kv_cache_mode`] path is used
    /// bit-exactly.
    pub fn with_batch_kv_quant(mut self, config: BatchKvQuantConfig) -> Self {
        self.batch_kv_quant = config;
        self.inject_model_owned_kv_cache_modes();
        self.log_effective_kv_cache_application();
        self
    }

    /// Returns the server-wide batch KV quantization configuration (for
    /// tests).
    pub fn batch_kv_quant(&self) -> BatchKvQuantConfig {
        self.batch_kv_quant
    }

    /// Set the maximum KV cache size for plain (non-sliding) caches.
    ///
    /// When `max_kv_size.is_some()`, the scheduler advances `live_start` on
    /// every plain `KVCache` after each prefill chunk and each decode step
    /// so the live window stays bounded. `self.offset` stays monotonic so
    /// RoPE relative positions are preserved across the cap — see
    /// [`KVCache::trim_front`] for the position invariant. Sliding-window
    /// model caches (managed by the model itself as internal
    /// `RotatingKVCache` instances, not via this pool's `Vec<KVCache>`)
    /// are unaffected.
    ///
    /// Turbo-quantized caches (`Turbo4Asym` / `Turbo4` / `Turbo4Delegated`
    /// / `Turbo3Asym`) are silently skipped by `KVCache::trim_front` — a
    /// warning is emitted here so the operator knows the combination is
    /// unsupported. ** H3**: the warning now inspects *both* the
    /// legacy `kv_cache_mode` flag *and* the per-layer modes resolved
    /// from `batch_kv_quant` so the combination
    /// `--kv-bits=N --kv-quant-scheme=turboquant --max-kv-size=M` is
    /// flagged even when `kv_cache_mode` is the default `Fp16`.
    ///
    /// Mirrors upstream mlx-lm `BatchGenerator(max_kv_size=N)` (PR #1106).
    pub fn with_max_kv_size(mut self, max_kv_size: Option<usize>) -> Self {
        if max_kv_size.is_some() {
            // Legacy `--kv-cache-mode`-driven path.
            let legacy_is_turbo = Self::is_turbo_mode(self.kv_cache_mode);
            // `--kv-bits` / `--kv-quant-scheme` path. When
            // batch KV quant is enabled, `base_mode()` reports the
            // effective per-layer mode driving the paged-layout
            // selection; we treat any Turbo base mode the same way as
            // the legacy Turbo flags.
            let batched_is_turbo = self.batch_kv_quant.is_enabled()
                && Self::is_turbo_mode(self.batch_kv_quant.base_mode());
            if legacy_is_turbo || batched_is_turbo {
                tracing::warn!(
                    "--max-kv-size is set together with a Turbo KV quantization mode \
                     (legacy_mode={:?}, batch_kv_quant_base_mode={:?}); Turbo-quantized \
                     layers will NOT be capped — the cap only applies to plain Fp16/Int8 \
                     KVCache layers. Consider omitting --max-kv-size or switching to a \
                     non-Turbo KV cache mode.",
                    self.kv_cache_mode,
                    if self.batch_kv_quant.is_enabled() {
                        Some(self.batch_kv_quant.base_mode())
                    } else {
                        None
                    },
                );
            }
            // Note: Int8 KV forces the dense decode backend (only genuine Fp16
            // sequences are pool-backed on the paged path). The dense
            // batched-decode front-trim used to mis-decode prompts longer than
            // the cap because it dropped the leading attention-sink tokens
            // (issue #718). `enforce_max_kv_size_for` now pins a small sink
            // prefix via `KVCache::trim_front_keep_sink`, matching mlx-lm
            // `RotatingKVCache(keep=4)`, so `--max-kv-size` decodes correctly on
            // the dense backend (and therefore under Int8); no warning needed.
        }
        self.max_kv_size = max_kv_size;
        let (policy, forced_off) = self.effective_context_retention(self.context_retention);
        self.context_retention = policy;
        // A policy forced off earlier already reads `context_shift: false`, so
        // re-evaluating it never reports the fallback again; keep the record.
        self.context_shift_forced_off |= forced_off;
        self
    }

    /// Publish this scheduler's prompt admission capability before serving.
    pub(crate) fn publish_prompt_admission(&self) {
        self.batch_metrics
            .publish_prompt_admission_bound(self.context_bound().max_kv_size);
    }

    /// Returns the configured maximum KV cache size (for tests).
    pub fn max_kv_size(&self) -> Option<usize> {
        self.max_kv_size
    }

    /// Set the logical live-token budget shared by every slot in unified mode.
    /// `None` keeps the legacy split-window accounting.
    pub fn with_shared_kv_budget(mut self, budget: Option<usize>) -> Self {
        self.shared_kv_budget = budget;
        self
    }

    /// Install the context-retention policy (#1472, b10621 `--context-shift`
    /// / `--keep`). Default: shifting disabled, retain 0, which is upstream's
    /// default and makes the KV bound a hard stop.
    ///
    /// A model whose K/V lives in the model (`SequenceStateBackend::ModelOwned`)
    /// keeps no `KVCache` in the pool for [`Self::enforce_max_kv_size_for`] to
    /// trim, so shifting would let it grow past `--max-kv-size` unnoticed.
    /// With a bound set, such a model gets the policy with `context_shift`
    /// off and one warning when the scheduler starts
    /// ([`Self::warn_context_shift_fallback_once`]): the bound then holds
    /// through admission refusal and the `truncated: true` stop.
    pub fn with_context_retention(mut self, policy: ContextRetentionPolicy) -> Self {
        let (policy, forced_off) = self.effective_context_retention(policy);
        self.context_retention = policy;
        self.context_shift_forced_off = forced_off;
        self
    }

    /// Share the "context-shift fallback already logged" flag with earlier
    /// schedulers of the same model.
    ///
    /// The worker rebuilds the scheduler on every wake from idle sleep and
    /// passes one flag per worker thread, so a model warns once however often
    /// it wakes while every model of a multi-model server still warns for
    /// itself (issue #2783). Default: a fresh flag per scheduler.
    pub fn with_context_shift_fallback_warned(mut self, warned: Arc<AtomicBool>) -> Self {
        self.context_shift_fallback_warned = warned;
        self
    }

    /// `policy` with context shifting turned off when nothing could honor it
    /// (a KV bound is set and the model owns its caches), and whether that
    /// happened. The warning is left to [`Self::warn_context_shift_fallback_once`]
    /// so it does not depend on builder order.
    fn effective_context_retention(
        &self,
        policy: ContextRetentionPolicy,
    ) -> (ContextRetentionPolicy, bool) {
        if self.max_kv_size.is_none()
            || !policy.context_shift
            || !self
                .engine
                .model()
                .sequence_state_layout()
                .backend
                .keeps_state_outside_kv_slice()
        {
            return (policy, false);
        }
        (
            ContextRetentionPolicy {
                context_shift: false,
                ..policy
            },
            true,
        )
    }

    /// Log the context-shift fallback warning unless this model already did.
    ///
    /// Returns whether it logged. Called when [`Self::run`] starts, after the
    /// builder has settled the policy.
    pub(crate) fn warn_context_shift_fallback_once(&self) -> bool {
        if !self.context_shift_forced_off
            || self
                .context_shift_fallback_warned
                .swap(true, Ordering::Relaxed)
        {
            return false;
        }
        tracing::warn!(
            max_kv_size = self.max_kv_size.unwrap_or_default(),
            "--context-shift cannot trim this model's KV caches (they live inside the \
             model, not in the scheduler's cache pool); serving with context shifting \
             disabled, so a sequence that reaches the KV bound stops with truncated: true"
        );
        true
    }

    /// The configured context-retention policy (for tests).
    pub fn context_retention(&self) -> ContextRetentionPolicy {
        self.context_retention
    }

    /// Enable or disable `--swa-full` full-size sliding-window KV retention
    /// (issue #3257).
    pub fn with_swa_full(mut self, swa_full: bool) -> Self {
        self.swa_full = swa_full;
        self.engine.pool_mut().set_swa_full(swa_full);
        self
    }

    /// Record the model's `model_type` string for the `--swa-full` no-effect
    /// warning (issue #3257).
    pub fn with_swa_full_model_type(mut self, model_type: Option<String>) -> Self {
        self.swa_full_model_type = model_type;
        self
    }

    /// Share the worker's one-shot `--swa-full` no-effect warning flag across
    /// idle sleep/wake cycles (issue #3257).
    pub fn with_swa_full_no_effect_warned(mut self, warned: Arc<AtomicBool>) -> Self {
        self.swa_full_no_effect_warned = warned;
        self
    }

    /// Log the `--swa-full` no-effect warning once when `--swa-full` is
    /// requested on a model without scheduler-owned sliding layers (issue
    /// #3257). Returns whether it logged.
    pub(crate) fn warn_swa_full_no_effect_once(&self) -> bool {
        if !self.swa_full
            || self.has_scheduler_owned_sliding_layers()
            || self.swa_full_no_effect_warned.swap(true, Ordering::Relaxed)
        {
            return false;
        }
        let model_type = self.swa_full_model_type.as_deref().unwrap_or("unknown");
        tracing::warn!(
            model_type,
            "--swa-full has no effect for model type '{model_type}': this model has no \
             scheduler-owned sliding-window layers"
        );
        true
    }

    /// Enable experimental VLM prompt-prefix cache sharing (#124 step c,
    /// `--enable-vlm-prefix-cache`).
    ///
    /// Default off. When on, multimodal chat requests may adopt and donate KV
    /// prefixes for multi-turn same-image conversations (whole-entry match, so
    /// the prefilled suffix is the newly-appended text turn). Text-only and
    /// non-VLM behavior is unchanged.
    pub fn with_vlm_prefix_cache(mut self, enabled: bool) -> Self {
        self.enable_vlm_prefix_cache = enabled;
        self
    }

    /// Install the paged KV block budget (epic #116 #122 b3).
    ///
    /// `Some(n)` caps the paged pool at `n` blocks — the admission gate in
    /// [`Self::admit_paged_prefill`] then evicts cold prefixes / preempts to
    /// stay within it. `None` (the default) keeps the pool unbounded, the
    /// behaviour-preserving path. The block count is resolved from the
    /// operator's `--kv-cache-budget` directive by
    /// [`crate::memory_estimate::resolve_paged_block_budget`] on the worker
    /// thread (where the model geometry is known). Only meaningful for
    /// pool-backed (Fp16, dense-natural-backend) sequences; inert for
    /// model-owned / quantized families that keep dense caches and never mint
    /// pool blocks.
    pub fn with_paged_block_budget(mut self, budget: Option<usize>) -> Self {
        self.engine.pool_mut().set_paged_block_budget(budget);
        self
    }

    /// Install the paged KV slab size in blocks (issue #899).
    ///
    /// `Some(n)` makes each layer's pool storage one contiguous `n`-row slab,
    /// which is the precondition for the fused paged-attention decode kernels:
    /// they read one pool buffer per side, so a layer spread across several
    /// slabs is declined and falls back to gather-then-SDPA. `None` leaves the
    /// pool's own default (32 rows), which is the pre-#899 behaviour.
    ///
    /// Resolved from the operator's `--ctx-size` / `--parallel` and the KV
    /// budget by [`crate::memory_estimate::resolve_paged_slab_blocks`] on the
    /// worker thread. Applied to the pool when it is lazily created; a failure
    /// (a pool that already has storage) is logged and ignored, because an
    /// unsized slab costs performance, not correctness.
    ///
    /// Since issue #3664 the value is one entry per layer. A uniform vector
    /// (every family without [`mlxcel_core::generate::LanguageModel::paged_layer_geometry`],
    /// and the `MLXCEL_PAGED_SLAB_BLOCKS` override) installs exactly the
    /// single slab size it did before; differing entries install per-layer
    /// slabs, which also arms the pool's one-time planning-miss warning. So
    /// does a uniform vector once [`Self::with_paged_slab_budget`] adds the
    /// budget of a plan.
    pub fn with_paged_slab_blocks(mut self, slab_blocks: Option<Vec<usize>>) -> Self {
        let result = match slab_blocks.as_deref() {
            None => self.engine.pool_mut().set_paged_slab_blocks(None),
            Some([first, rest @ ..]) if rest.iter().all(|n| n == first) => {
                self.engine.pool_mut().set_paged_slab_blocks(Some(*first))
            }
            Some([]) => Ok(()),
            Some(_) => self
                .engine
                .pool_mut()
                .set_paged_layer_slab_blocks(slab_blocks),
        };
        if let Err(reason) = result {
            tracing::warn!("could not install the paged KV slab size: {reason}");
        }
        self
    }

    /// Hold the planned per-layer slabs to a byte budget (issue #4314): a
    /// layer that outgrows its slab appends another only within it. Without
    /// one the slab rows are held to the block budget. Call it after
    /// [`Self::with_paged_slab_blocks`]: a budget says that the sizes given
    /// there are a plan, also when every layer got the same one (a short
    /// context, or a budget that shrinks them all to the smallest slab).
    pub fn with_paged_slab_budget(
        mut self,
        budget: Option<mlxcel_core::cache::PagedSlabBudget>,
    ) -> Self {
        let pool = self.engine.pool_mut();
        let mut result = Ok(());
        if let (Some(budget), Some(blocks), None) = (
            budget.as_ref(),
            pool.paged_slab_blocks(),
            pool.paged_layer_slab_blocks(),
        ) {
            let layers = budget.layer_block_bytes.len();
            result = pool.set_paged_layer_slab_blocks(Some(vec![blocks; layers]));
        }
        if let Err(reason) = result.and_then(|()| pool.set_paged_slab_budget(budget)) {
            tracing::warn!("could not install the paged KV slab budget: {reason}");
        }
        self
    }

    /// Hand the scheduler the loaded draft model of a
    /// [`crate::server::SpeculativeDispatch::FullModel`] dispatch (#2757).
    /// The worker loads it on its own thread, next to the target, after
    /// [`Self::with_speculative_dispatch`]; without it a full-model dispatch
    /// primes no row and every request decodes plainly. A dispatch the
    /// exactness gate turned off keeps no drafter.
    pub fn with_full_model_drafter(mut self, drafter: Option<LoadedModel>) -> Self {
        self.full_model_input_vocab = self
            .speculative_dispatch
            .full_model_draft_path()
            .and_then(mlxcel_core::drafter::checkpoint_vocab_size);
        self.full_model_drafter =
            drafter.filter(|_| self.speculative_dispatch.full_model_draft_path().is_some());
        self
    }

    /// Attach the resolved speculative-decoding dispatch.
    ///
    /// Default (constructed by [`Self::with_config`]) is
    /// [`crate::server::SpeculativeDispatch::Disabled`], so callers that
    /// don't pass `--draft-model` keep the bit-exact classic decode path
    /// with zero overhead.
    ///
    /// When `dispatch` is [`crate::server::SpeculativeDispatch::Mtp`] or
    /// [`crate::server::SpeculativeDispatch::DFlash`], the scheduler logs
    /// the dispatch at the next decode tick and (in a follow-up issue)
    /// constructs the matching round-loop driver per request when the
    /// per-request preconditions hold.
    ///
    /// **Preconditions for the kind-specific dispatch (Mtp / DFlash)**:
    ///
    /// 1. The active batch has size exactly 1 (continuous batching at
    ///    B>1 is incompatible with the existing self-contained round-loop
    ///    drivers — they own the full round loop, not a single tick — so
    ///    the integration falls back to classic decode at B>1 and logs a
    ///    one-time warning at worker startup; see `model_worker.rs`).
    /// 2. The target wraps a model that implements the matching
    ///    [`mlxcel_core::speculative::mtp::target::MtpTarget`] trait (for
    ///    MTP) or
    ///    [`mlxcel_core::drafter::dflash::SpeculativeTarget`] (for
    ///    DFlash). Today that means:
    ///    - **MTP**: `Gemma4Wrapper` / `Gemma4VLModel` (Gemma 4 assistant
    ///      drafter, see the `MtpTarget` impls in
    ///      [`crate::models::gemma4_mtp_target`]) and, since issue #1165,
    ///      `Qwen35Model` / `Qwen35VLModel` (`qwen3_5_mtp` drafter, Metal
    ///      only, see [`crate::models::qwen3_5_mtp_target`]).
    ///    - **DFlash**: `Qwen35Model` / `Qwen35VLModel` — see the
    ///      `SpeculativeTarget` impl in `crate::models::qwen3_5`; and
    ///      `LagunaWrapper` (#1351) — see `crate::models::laguna_speculative`.
    /// 3. The drafter weights are loadable at the recorded
    ///    `draft_model_path`. Drafter loading itself happens lazily on
    ///    the worker thread the first time the dispatch arm is selected
    ///    (so a never-used drafter never costs anything beyond the
    ///    config-file parse already done at startup).
    pub fn with_speculative_dispatch(
        mut self,
        dispatch: crate::server::SpeculativeDispatch,
    ) -> Self {
        // rebuild the (still-empty) drafter slot to carry
        // the path + kind from the new dispatch. The drafter weights
        // are NOT loaded here — `ensure_loaded` on the first
        // speculative request is what reads from disk.
        self.speculative_drafter_slot =
            crate::server::batch::speculative_burst::WorkerDrafterSlot::from_dispatch(&dispatch);
        self.speculative_dispatch = dispatch;

        // Warm the block-vs-chain exactness probe here rather than letting
        // the first request pay for it. The probe is memoized per (model,
        // block width), so this is the same call the per-request gate
        // makes; running it at worker startup keeps a few hundred
        // milliseconds of GPU work off the request path and puts the
        // verdict in the startup log, where an operator will see a decline
        // before wondering why throughput looks like classic decode.
        if let crate::server::SpeculativeDispatch::Mtp { block_size, .. } =
            &self.speculative_dispatch
        {
            let block_size = *block_size as usize;
            if block_size >= 2 {
                let _ = crate::server::batch::speculative_burst::mtp_capable_target(
                    self.engine.model(),
                    block_size,
                );
            }
        }
        // Muse Glimmer DFlash (issue #4172): warm the B = 1 gate at the served
        // width and, for a drafter that drafts batched windows, the batched
        // gate of every window size this worker can form. The request path
        // reads only these memoized verdicts, so the probes' past-window
        // draws never stall queued requests on the worker.
        if let crate::server::SpeculativeDispatch::DFlash { block_size, .. } =
            &self.speculative_dispatch
            && *block_size >= 2
            && matches!(
                self.engine.model(),
                crate::LoadedModel::MuseGlimmer(_) | crate::LoadedModel::MuseGlimmerVLM(_)
            )
        {
            let dflash2 = self.speculative_drafter_slot.is_dflash2_drafter();
            let started = std::time::Instant::now();
            let _ = crate::server::batch::speculative_burst::dflash_target_exactness_allows(
                self.engine.model(),
                *block_size as usize,
                dflash2,
            );
            if !dflash2 {
                crate::server::batch::dflash_batched_width::warm_batched_dflash_gates(
                    self.engine.model(),
                    self.active_batch.max_size(),
                    *block_size,
                );
            }
            crate::server::batch::dflash_batched_width::release_probe_chains(self.engine.model());
            tracing::info!(
                elapsed_ms = started.elapsed().as_millis() as u64,
                "DFlash exactness warm finished"
            );
        }
        // Token-only rounds (prompt lookup #2880, the full-model drafter
        // #4426) on Qwen4-Exp need the same byte-identical verify block an MTP
        // block does; see `qwen4_exp_token_only_gate`. A decline turns the
        // dispatch off for this worker rather than serving rows whose
        // temperature-0 output could differ from classic decode.
        if let Some(rounds) = self.speculative_dispatch.token_only_rounds()
            && let Some(width) = token_only_declined_width(self.engine.model(), rounds.max_draft)
        {
            let kind = self
                .speculative_dispatch
                .drafter_kind()
                .map_or_else(String::new, |kind| kind.to_string());
            tracing::warn!(
                block_size = width,
                "{kind} declined on Qwen4-Exp: the verify block is not byte-identical \
                 to the single-token chain on this GPU; serving classic decode"
            );
            self.speculative_dispatch = crate::server::SpeculativeDispatch::Disabled;
            // `with_mtp_policy` no longer sees a dispatch, so release the
            // probe's buffers here.
            self.release_startup_probe_buffers();
        }
        self
    }

    /// Release what the startup exactness probes left behind (issue #4420):
    /// the probe chains a row-window target keeps, then the allocator's cache
    /// of the buffers the probes freed. A fresh CUDA start that runs the
    /// startup memory plan has cleared that cache after the load, so the
    /// first request runs on the allocator state of a server without a
    /// drafter.
    ///
    /// The cache matters for the bytes, not only for memory. On GB10 the
    /// cuDNN engine that serves the one-row decode attention from 256 cached
    /// positions (`eng8_..._k38=1`, stream-K, #2128) is not bitwise
    /// reproducible, and its result moved with the allocator state the
    /// probes left. A Muse Glimmer 30B 4-bit server whose drafter the probe
    /// declined returned other temperature-0 text than the classic server,
    /// the same text every run, until the cache was cleared here; with
    /// `MLXCEL_SDPA_DETERMINISTIC=1` the two agreed without it.
    ///
    /// Only the cache of freed buffers goes: arrays still referenced (the
    /// weights, an accepted dispatch's state, a captured decode step) keep
    /// their buffers, and MLX returns a buffer to the cache only after the
    /// GPU work that used it has completed. The clear is process-wide, as the
    /// idle-sleep and worker-exit clears are: in a router process it also
    /// drops the cached buffers of the other loaded models, and it cannot
    /// break a CUDA graph capture on another worker's thread (MLX captures
    /// in thread-local mode).
    ///
    /// An idle-sleep wake reruns this with the verdicts memoized, so no
    /// probe runs and the clear drops what the reload freed. A server
    /// without a drafter keeps those buffers after a wake, because the
    /// memory plan does not rerun; the two were compared on fresh servers
    /// only.
    ///
    /// Used by: [`Self::with_mtp_policy`] (after its probes, whenever a
    /// speculative dispatch was attached) and [`Self::with_speculative_dispatch`]
    /// (when the gate declines a token-only dispatch: prompt lookup or the
    /// full-model drafter).
    fn release_startup_probe_buffers(&self) {
        crate::server::batch::dflash_batched_width::release_probe_chains(self.engine.model());
        let cached_bytes = mlxcel_core::memory::cache_memory();
        let started = std::time::Instant::now();
        mlxcel_core::memory::clear_cache();
        // The cache also holds what the load freed, and only that after an
        // idle-sleep wake, so the bytes are not attributed to the probes.
        tracing::debug!(
            cached_bytes,
            elapsed_us = started.elapsed().as_micros() as u64,
            "cleared the allocator cache before serving (startup exactness probes, issue #4420)"
        );
    }

    /// Attach the adaptive MTP enable/decline policy (issue #333).
    ///
    /// Must be chained **after** [`Self::with_speculative_dispatch`] so the
    /// resolved dispatch (and the drafter checkpoint identity) are in place.
    /// The policy is built only for [`crate::server::SpeculativeDispatch::Mtp`]
    /// and only when the adaptive path is enabled; for any other dispatch, or
    /// when `MLXCEL_MTP_ADAPTIVE` is set to an off value, the field stays
    /// `None` and the B=1 gate keeps the pre-#333 static per-hardware default.
    ///
    /// `target_model_id` is the coarse, non-request-identifying target
    /// identity (the model directory basename) used as one third of the
    /// persisted-hint key; the worker passes the served model's basename.
    /// Building the policy reads the persisted hint from disk once here, at
    /// worker startup, so the per-request gate performs no IO.
    ///
    /// Whatever this resolves to, including "no policy at all", is published
    /// into [`super::observability::BatchObservability`] for the
    /// `GET /v1/internal/mtp-policy` endpoint (issue #1257). Publishing here is
    /// what lets the endpoint answer without touching `MtpPolicy`, which the
    /// worker thread owns unsynchronized.
    pub fn with_mtp_policy(mut self, target_model_id: Option<String>) -> Self {
        use crate::server::batch::mtp_policy::{MtpPolicySnapshot, MtpPolicyUnavailableReason};

        // Every speculative dispatch can run exactness probes here or in
        // `with_speculative_dispatch`; their buffers are released at the end
        // (issue #4420). A server without a drafter ran none and keeps its
        // allocator state untouched.
        let probes_may_have_run = !matches!(
            self.speculative_dispatch,
            crate::server::SpeculativeDispatch::Disabled
        );

        // Snapshot to publish when the exactness gate has vetoed the
        // pairing (issue #1298). Checked here, at attach time, because the
        // gate is memoized per block width and cannot change later in the
        // process: publishing the attached policy instead would report
        // `profiling` forever, since the burst the policy waits to sample
        // never dispatches past `mtp_capable_target`.
        let mut exactness_veto: Option<MtpPolicySnapshot> = None;
        // Whether the served block plan batches the verify's weight reads
        // (issue #3929); read after the exactness gate has run at the served
        // width, and fed to both the adaptive and the static B = 1 default.
        let mut mtp_verify_batches_weight_reads = false;
        // A target whose verify block is known to cost more than classic
        // decode on this backend (issue #4336): the policy declines it
        // without profiling and the static gate declines it too.
        let mtp_verify_slower =
            crate::server::batch::mtp_policy::mtp_verify_slower_than_decode(self.engine.model());
        let mtp_dispatch = if let crate::server::SpeculativeDispatch::Mtp {
            draft_model_path,
            block_size,
            ..
        } = &self.speculative_dispatch
        {
            let drafter_id = draft_model_path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| "unknown-drafter".to_string());
            let target_id = target_model_id
                .clone()
                .unwrap_or_else(|| "unknown-target".to_string());
            let block = *block_size as usize;
            if block >= 2
                && !crate::server::batch::speculative_burst::mtp_capable_target(
                    self.engine.model(),
                    block,
                )
            {
                exactness_veto = Some(MtpPolicySnapshot::exactness_declined(
                    target_id.clone(),
                    drafter_id.clone(),
                    *block_size,
                    crate::models::speculative_exactness::decline_reason(*block_size),
                ));
            }
            mtp_verify_batches_weight_reads =
                crate::server::batch::speculative_burst::mtp_verify_batches_weight_reads(
                    self.engine.model(),
                    block,
                );
            self.mtp_policy = crate::server::batch::mtp_policy::MtpPolicy::initialize(
                target_id,
                drafter_id,
                *block_size,
                self.engine.model().supports_batching(),
                mtp_verify_batches_weight_reads,
                mtp_verify_slower,
            );
            true
        } else {
            false
        };
        // Whether the exactness gates leave this DFlash dispatch no burst it
        // could ever run (issue #4400). Off Metal only, where the drop was
        // measured; a Metal worker keeps the dispatch and declines each
        // request, as before.
        let mut dflash_never_bursts = false;
        // A DFlash dispatch (issue #3374) has no adaptive policy, but the
        // endpoint still names the pairing, and its exactness verdict, so a
        // consumer can tell a served DFlash pairing from "no drafter". The
        // probe is memoized per (model, width): running it here moves it off
        // the first request, as the MTP warm-up above does.
        if let crate::server::SpeculativeDispatch::DFlash {
            draft_model_path,
            block_size,
            ..
        } = &self.speculative_dispatch
        {
            let drafter_id = draft_model_path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| "unknown-drafter".to_string());
            let target_id = target_model_id
                .clone()
                .unwrap_or_else(|| "unknown-target".to_string());
            let exact = crate::server::batch::speculative_burst::dflash_target_exactness_allows(
                self.engine.model(),
                *block_size as usize,
                self.speculative_drafter_slot.is_dflash2_drafter(),
            );
            dflash_never_bursts = exact == Some(false)
                && !mlxcel_core::metal_is_available()
                && !(2..=self.active_batch.max_size()).any(|rows| {
                    crate::server::batch::dflash_batched_width::batched_window_is_exact(
                        self.engine.model(),
                        rows,
                        *block_size,
                    )
                });
            exactness_veto = Some(if exact == Some(false) {
                MtpPolicySnapshot::exactness_declined(
                    target_id,
                    drafter_id,
                    *block_size,
                    crate::models::speculative_exactness::decline_reason(*block_size),
                )
            } else {
                MtpPolicySnapshot::dflash_dispatch(target_id, drafter_id, *block_size)
            });
        }
        // Publish the resolved policy state for the supported read interface
        // (issue #1257). Doing it here, rather than letting the endpoint reach
        // into `self.mtp_policy`, is what keeps `MtpPolicy` single-threaded and
        // lock-free on the decode path.
        // The exactness veto outranks the attached policy's own view: a
        // vetoed pairing's policy is structurally starved and its
        // `profiling` state would be a lie (issue #1298).
        let published = if let Some(veto) = exactness_veto {
            veto
        } else {
            match (&self.mtp_policy, mtp_dispatch) {
                (Some(policy), _) => policy.snapshot(),
                // MTP dispatch with the adaptive path switched off
                // (`MLXCEL_MTP_ADAPTIVE=0`): the pre-#333 static per-hardware gate
                // decides, so report what it decided rather than leaving a
                // consumer to guess whether MTP runs.
                (None, true) => MtpPolicySnapshot::unavailable(
                    MtpPolicyUnavailableReason::AdaptiveDisabled,
                    Some(crate::server::batch::mtp_policy::static_b1_gate(
                        std::env::var("MLXCEL_ENABLE_MTP_B1").ok().as_deref(),
                        crate::server::batch::speculative_burst::mtp_b1_burst_enabled(
                            self.engine.model().supports_batching(),
                            mtp_verify_batches_weight_reads,
                        ),
                        mtp_verify_slower,
                    )),
                ),
                // No MTP dispatch at all: there is no pairing and no burst.
                (None, false) => MtpPolicySnapshot::unavailable(
                    MtpPolicyUnavailableReason::NoMtpDispatch,
                    Some(false),
                ),
            }
        };
        self.batch_observability.set_mtp_policy(published);
        if dflash_never_bursts {
            // The verdicts are memoized for the process, so every request
            // would decline to classic decode anyway. Dropping the dispatch
            // makes that decode the one a server without a drafter runs: a
            // tick a speculative dispatch drives takes another route (it is
            // not a decode-graph step, `decode_graph_tick`). On GB10 a Muse
            // Glimmer server with a declined drafter returned temperature-0
            // text that changed from one run to the next until its ticks
            // were the plain ones; what the probes left in the allocator is
            // released below (issue #4420). The policy endpoint keeps the
            // decline published above.
            tracing::warn!(
                "DFlash speculative dispatch disabled for this worker: the block-versus-chain \
                 exactness probe declined the B = 1 burst and every window size on this host, \
                 so no request could draft; serving classic decode (see the probe verdict \
                 logged above; MLXCEL_MTP_ALLOW_INEXACT=1 engages anyway and forfeits the \
                 temperature-0 contract)"
            );
            self.speculative_dispatch = crate::server::SpeculativeDispatch::Disabled;
        }
        if probes_may_have_run {
            self.release_startup_probe_buffers();
        }
        self
    }

    /// Returns the configured speculative-decoding dispatch (for tests
    /// and operator-visible diagnostic endpoints).
    pub fn speculative_dispatch(&self) -> &crate::server::SpeculativeDispatch {
        &self.speculative_dispatch
    }

    /// Whether the scheduler has a kind-specific speculative dispatch
    /// configured (wired this into the actual runtime dispatch).
    ///
    /// Returns `true` when [`Self::speculative_dispatch`] is one of the
    /// kind-specific variants ([`crate::server::SpeculativeDispatch::Mtp`]
    /// or [`crate::server::SpeculativeDispatch::DFlash`]).
    ///
    /// **Semantics**: a `true` return only means a
    /// speculative *path* is configured — the actual per-request
    /// decision happens inside [`Self::execute_prefill`] via
    /// [`crate::server::batch::speculative_burst::should_burst_for_sequence`], which
    /// adds per-sequence preconditions (no multimodal payload / VLM
    /// embeddings, no structured-output constraint, no adopted
    /// prompt-cache prefix).
    /// The active-batch size is NOT consulted by this gate any more:
    /// the burst takes the full request lifecycle (prefill + decode)
    /// in one tick, so it never enters [`Self::active_batch`] and the
    /// B-size of concurrent classic requests is independent of whether
    /// this gate fires for a speculative request.
    ///
    /// Backwards compatibility: earlier callers (the worker-startup log and the integration tests) used this method as a
    /// "would we dispatch?" probe. The semantics remain compatible:
    /// `true` ↔ "speculative is on and a future request could enter
    /// the burst path"; `false` ↔ "every request takes the classic
    /// path." The active-batch-size restriction was a earlier
    /// over-approximation that the burst design removes.
    pub fn should_dispatch_speculative(&self) -> bool {
        self.speculative_dispatch.is_kind_specific()
    }

    /// Replace the default vision feature cache with one sized per the server
    /// configuration.
    ///
    /// `max_size == 0` disables the cache entirely; non-zero values mirror
    /// the `--vision-cache-size` CLI flag. Callers that do not invoke this
    /// method get the default size from
    /// [`crate::vision::feature_cache::DEFAULT_VISION_CACHE_SIZE`].
    pub fn with_vision_cache_size(mut self, max_size: usize) -> Self {
        self.vision_caches = Rc::new(ModelVisionCaches::new(max_size));
        self
    }

    /// Attach the runtime-LoRA serving state (#1439). The scheduler applies
    /// each executing group's scale snapshot to the shared handles before its
    /// forwards, mirroring b10621's once-per-batch `common_set_adapter_lora`.
    pub fn with_lora_runtime(
        mut self,
        lora_runtime: Option<Arc<crate::lora::RuntimeLoraSet>>,
    ) -> Self {
        self.lora_runtime = lora_runtime;
        self
    }

    /// Attach a pre-resolved Axis B `TokenBiasMap` to this scheduler (B8).
    ///
    /// The bias is cached for the scheduler's lifetime and applied to every
    /// queued sequence's [`SamplingConfig`] at enqueue time (see the merge in
    /// [`Self::enqueue_request`]). An empty map is a zero-overhead no-op on
    /// the hot sampling path — [`sample_token_optimized`] still short-circuits
    /// via the existing `config.token_bias.is_empty()` branch.
    ///
    /// **Phase 1 limitation**: one policy per batch (scheduler-wide).
    /// Per-sequence overrides via request-body `lang_bias` are reserved for
    /// the B12 follow-up outside this Epic.
    /// The DRY breaker head map for `strings` (#1485), derived against this
    /// model's vocabulary (`crate::server::dry_breakers::derive_breaker_heads`)
    /// and cached per breaker-string set. The decoded vocabulary texts are
    /// computed once, on the first derivation.
    pub(crate) fn dry_breaker_heads_for(
        &mut self,
        strings: &[String],
    ) -> std::sync::Arc<std::collections::HashMap<i32, Vec<Vec<i32>>>> {
        if let Some(cached) = self.dry_breaker_cache.get(strings) {
            return cached.clone();
        }
        if self.dry_vocab_texts.is_none() {
            self.dry_vocab_texts = Some(std::sync::Arc::new(
                crate::server::dry_breakers::decode_vocab_texts(&self.tokenizer),
            ));
        }
        let texts = self.dry_vocab_texts.as_ref().expect("filled above").clone();
        let heads = std::sync::Arc::new(crate::server::dry_breakers::derive_breaker_heads(
            &self.tokenizer,
            &texts,
            strings,
        ));
        if self.dry_breaker_cache.len() >= 16 {
            self.dry_breaker_cache.clear();
        }
        self.dry_breaker_cache
            .insert(strings.to_vec(), heads.clone());
        heads
    }

    pub fn with_token_bias(mut self, bias: TokenBiasMap) -> Self {
        self.token_bias = bias;
        self
    }

    /// Returns a reference to the cached token-bias map (for tests).
    pub fn token_bias(&self) -> &TokenBiasMap {
        &self.token_bias
    }

    /// Attach the tokenizer's newline token id(s), resolved once at worker
    /// startup, for the XTC special-token allowlist.
    ///
    /// Cached for the scheduler's lifetime and combined with each request's
    /// merged end-of-sequence set at enqueue time (see
    /// [`Self::enqueue_request`]). An empty list is a no-op — it simply
    /// contributes nothing to the allowlist.
    pub fn with_xtc_newline_token_ids(mut self, ids: Vec<i32>) -> Self {
        self.xtc_newline_token_ids = ids;
        self
    }

    /// Attach the server-wide thinking-token budget and resolved
    /// `<think>` / `</think>` token ids.
    ///
    /// `token_ids == None` means the model is non-thinking; the budget is
    /// then silently ignored for every sequence. Callers resolve the token
    /// ids once via
    /// [`crate::server::thinking_budget::resolve_thinking_token_ids`] after
    /// the tokenizer is loaded.
    /// Attach b10621's idle-sleep window (#1440). A negative value is
    /// upstream's disabled sentinel and leaves the loop blocking forever on an
    /// empty queue, exactly as it did before the flag existed.
    pub fn with_sleep_idle_seconds(mut self, seconds: i64) -> Self {
        self.sleep_idle = resolve_sleep_idle(seconds);
        self
    }

    pub fn with_reasoning_budget(
        mut self,
        budget: Option<ThinkingBudget>,
        token_ids: Option<ThinkingTokenIds>,
    ) -> Self {
        self.reasoning_budget = budget;
        self.thinking_token_ids = token_ids;
        self
    }

    /// Attach the shared prompt-prefix KV cache store
    ///
    /// When `Some(..)`, the scheduler:
    /// * Looks up either a longest-prefix KV match or an exact-prefix
    ///   recurrent-state snapshot on each new request, then adopts/restores on
    ///   hit to skip re-prefill of the shared prefix.
    /// * Donates the sequence's full KV cache or model-owned snapshot back to
    ///   the store on a healthy finish (normal stop / length / cancelled
    ///   without error).
    /// * Never donates back on OOM, transition errors, or
    ///   `Finished(FinishReason::Error(..))`.
    ///
    /// When `None` every hot path short-circuits on the `is_some()` check
    /// before any store access so the bit-exact baseline is preserved.
    /// Replace the host-memory gate snapshot growth goes through, so a test
    /// can simulate a host below its memory reserve (#3146).
    #[cfg(test)]
    pub(crate) fn with_snapshot_growth_gate(
        mut self,
        gate: Arc<mlxcel_core::host_memory::AvailabilityGate>,
    ) -> Self {
        self.snapshot_growth_gate = gate;
        self
    }

    pub fn with_prompt_cache(mut self, store: Option<Arc<PromptCacheStore>>) -> Self {
        self.prompt_cache = store;
        self
    }
}

/// b10621's `--sleep-idle-seconds` value domain (#1440).
///
/// Upstream disables the sleep with `sleep_idle_seconds < 0` (its default is
/// `-1`) and arms it at any non-negative value, `0` included, which means
/// "sleep as soon as the queue empties". `None` here is that disabled state,
/// and it is what keeps the scheduler's `Idle` arm on the unbounded block it
/// used before the flag existed.
pub(crate) fn resolve_sleep_idle(seconds: i64) -> Option<std::time::Duration> {
    (seconds >= 0).then(|| std::time::Duration::from_secs(seconds as u64))
}

#[cfg(test)]
mod sleep_idle_tests {
    use super::resolve_sleep_idle;
    use std::time::Duration;

    #[test]
    fn a_negative_window_is_upstreams_disabled_sentinel() {
        assert_eq!(resolve_sleep_idle(-1), None, "the b10621 default");
        assert_eq!(resolve_sleep_idle(-30), None, "any negative disables");
    }

    #[test]
    fn zero_arms_the_sleep_rather_than_disabling_it() {
        // Upstream's gate is `sleep_idle_seconds < 0`, so `0` is a legal
        // "sleep as soon as the queue empties" and must not fold into None.
        assert_eq!(resolve_sleep_idle(0), Some(Duration::ZERO));
    }

    #[test]
    fn a_positive_window_is_taken_in_seconds() {
        assert_eq!(resolve_sleep_idle(5), Some(Duration::from_secs(5)));
        assert_eq!(resolve_sleep_idle(3600), Some(Duration::from_secs(3600)));
    }
}
