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

//! Scheduler side of the external prefix tier (issue #3699, ADR 0011).
//!
//! Ownership follows the ADR: the adapter owns external I/O and runs only on
//! the [`PrefixWorker`] thread; the engine owns array evaluation and pool
//! mutation; the scheduler owns admission, reservations and the decision to
//! use a completed load. The scheduler never waits on the store.
//!
//! * `external_prefix_restore`: a request whose local hit the store might
//!   extend is parked with a request generation and a deadline while the
//!   worker reads into bounded host staging; the verified prefix is attached
//!   at one scheduler boundary, or the request prefills from its local
//!   boundary.
//! * `external_prefix_publish`: at donation, full prompt chunks are copied
//!   into host staging and queued for the worker.
//!
//! [`ExternalPrefixRuntime`] outlives a scheduler: an idle-sleep rebuild
//! reuses it, and its generation counter keeps rising, so a completion from
//! before the rebuild can never match a request admitted after it. A rebuild
//! under another precision selection (#4593) opens a new one, because the
//! identity differs.

use super::*;
use crate::distributed::disaggregated::handoff_impl::probe_block_geometry;
use crate::distributed::external_prefix::adapter::PrefixAdapter;
use crate::distributed::external_prefix::chunk_chain;
use crate::distributed::external_prefix::codec::{ChunkSpec, Layout};
use crate::distributed::external_prefix::config::ExternalPrefixConfig;
use crate::distributed::external_prefix::fs_adapter::{FsAdapter, FsLimits};
use crate::distributed::external_prefix::identity::{ModelIdentity, PoolGeometry, runtime_layout};
use crate::distributed::external_prefix::metrics::ExternalPrefixMetrics;
use crate::distributed::external_prefix::worker::{PrefixWorker, WorkerLimits};
use crate::server::prompt_cache::{ApcHashAlgo, BlockHashChain, MultimodalDigest};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::AtomicU64;
use std::time::Duration;

/// The identity's position regime with what else changes the numbers a stored
/// KV block holds: the settings that select its arithmetic (#4620) and the
/// precision selection the model runs under (#4593). A start with neither
/// keeps `regime` unchanged, so keys written before stay valid.
fn numeric_regime(
    mut regime: String,
    settings: &BTreeMap<String, String>,
    precision: Option<&str>,
) -> String {
    for (name, value) in settings {
        // Quoted, so that no value can pass for another setting.
        regime.push_str(&format!(";{name}={value:?}"));
    }
    if let Some(key) = precision {
        regime.push_str(&format!(";precision:{key}"));
    }
    regime
}

/// Chunks one lookup may name; longer prompts ask for their first chunks.
pub(super) const MAX_CHAIN_CHUNKS: usize = 256;

/// Process-wide state of the tier for one served model.
pub(crate) struct ExternalPrefixRuntime {
    pub(super) config: ExternalPrefixConfig,
    pub(super) identity: ModelIdentity,
    pub(super) layout: Layout,
    /// MLX dtype code of the pool tensors, bound into `layout.fingerprint`.
    pub(super) dtype: i32,
    pub(super) worker: Arc<PrefixWorker>,
    pub(super) metrics: Arc<ExternalPrefixMetrics>,
    next_generation: AtomicU64,
}

impl ExternalPrefixRuntime {
    /// Open the external tier named by `config` and start its worker.
    pub(crate) fn open(
        config: ExternalPrefixConfig,
        identity: ModelIdentity,
        geometry: PoolGeometry,
        metrics: Arc<ExternalPrefixMetrics>,
    ) -> anyhow::Result<Arc<Self>> {
        anyhow::ensure!(
            !(config.mooncake && config.lmcache),
            "Mooncake Store and LMCache external prefix bridges cannot both be enabled"
        );
        if config.mooncake {
            #[cfg(not(unix))]
            anyhow::bail!("Mooncake Store requires a Unix socket");
            #[cfg(unix)]
            {
                let layout = runtime_layout(geometry, config.chunk_tokens)?;
                let adapter =
                    crate::distributed::external_prefix::mooncake::Mooncake::new(&config, layout)?;
                tracing::info!("External prefix tier: Mooncake Store TCP, registered host staging");
                return Self::with_adapter(config, identity, geometry, Box::new(adapter), metrics);
            }
        }
        if config.lmcache {
            #[cfg(not(unix))]
            anyhow::bail!("LMCache requires Unix sockets");
            #[cfg(unix)]
            {
                use crate::distributed::external_prefix::lmcache::LmCache;
                let adapter = LmCache::new(&config)?;
                tracing::info!(dir = %config.dir.display(), "LMCache prefix bridge configured");
                return Self::with_adapter(config, identity, geometry, Box::new(adapter), metrics);
            }
        }
        let limits = FsLimits {
            quota_bytes: config.quota_bytes,
            ttl: config.ttl,
            ..FsLimits::default()
        };
        let (adapter, recovery) = FsAdapter::open(&config.dir, limits).map_err(|err| {
            anyhow::anyhow!("external prefix directory {}: {err}", config.dir.display())
        })?;
        tracing::info!(
            dir = %config.dir.display(),
            namespace = %config.namespace,
            chunk_tokens = config.chunk_tokens,
            quota_bytes = config.quota_bytes,
            recovered_temp_files = recovery.temp_files,
            recovered_abandoned_chunks = recovery.abandoned_chunks,
            expired_chunks = recovery.expired_chunks,
            "External prefix tier enabled"
        );
        Self::with_adapter(config, identity, geometry, Box::new(adapter), metrics)
    }

    /// Start the worker over any adapter. The manager bridges (#3700, #3701)
    /// and the tests enter here.
    pub(crate) fn with_adapter(
        config: ExternalPrefixConfig,
        identity: ModelIdentity,
        geometry: PoolGeometry,
        adapter: Box<dyn PrefixAdapter + Send>,
        metrics: Arc<ExternalPrefixMetrics>,
    ) -> anyhow::Result<Arc<Self>> {
        let layout = runtime_layout(geometry, config.chunk_tokens)?;
        let capabilities = adapter.capabilities();
        anyhow::ensure!(
            capabilities.codec_version == 1 && capabilities.host_staging,
            "the external prefix store does not speak codec v1 over host staging"
        );
        let limits = WorkerLimits {
            max_pending_reads: config.max_pending_reads,
            max_pending_writes: config.max_pending_writes,
            staging_bytes: config.staging_bytes,
            // Leases outlive any restore deadline and are released explicitly;
            // the tick bound only collects handles a crash abandoned.
            lease_ticks: (config.restore_timeout.as_secs() + 1).max(60),
        };
        let worker = PrefixWorker::spawn(adapter, limits, Arc::clone(&metrics))?;
        metrics.set_enabled();
        Ok(Arc::new(Self {
            config,
            identity,
            layout,
            dtype: geometry.dtype,
            worker,
            metrics,
            next_generation: AtomicU64::new(1),
        }))
    }

    pub(super) fn chunk_tokens(&self) -> usize {
        self.layout.chunk_tokens as usize
    }

    pub(super) fn block_tokens(&self) -> usize {
        self.layout.block_tokens as usize
    }

    pub(super) fn next_generation(&self) -> u64 {
        self.next_generation.fetch_add(1, Ordering::Relaxed)
    }

    /// The first `chunks` chunk specs of `tokens`, in order from the root.
    ///
    /// The chain is derived from the request's prompt key and an APC block
    /// chain computed at the pool block size with SHA-256, both deterministic
    /// across processes. The display model id and the session key are left
    /// out of the prompt key on purpose: the identity's content revisions and
    /// the namespace are what scope sharing, so two replicas that name the
    /// model differently still agree. The `cache_salt` seed is kept in: it is
    /// derived from the salt alone, so replicas agree on it too.
    pub(super) fn chain(
        &self,
        ctx: &PromptCacheRequestContext,
        tokens: &[i32],
        chunks: usize,
    ) -> anyhow::Result<Vec<ChunkSpec>> {
        let covered = chunks * self.chunk_tokens();
        anyhow::ensure!(covered <= tokens.len(), "chain past the prompt");
        let tokens = &tokens[..covered];
        let mm = MultimodalDigest::empty();
        // The request's `cache_salt` seed scopes both the prompt key and the
        // APC chain (issue #4106), so a shard published under one salt has a
        // different name from the same prefix under another salt or none.
        // Unsalted names are unchanged.
        let key = PromptCacheKey::new_full("", None, ctx.template_sig.as_str(), None, mm, tokens)
            .with_cache_salt_seed(ctx.cache_salt_seed);
        let apc = BlockHashChain::compute_with_mm_seeded(
            tokens,
            self.block_tokens(),
            ApcHashAlgo::Sha256,
            &mm,
            key.apc_seed(),
        );
        chunk_chain(self.identity.as_identity(), self.layout, key, &apc, chunks)
    }
}

/// A request waiting for its restore. It is fully built and holds its local
/// hit; nothing about it is provisional except the reservation.
pub(super) struct ParkedRestore {
    /// Request generation the completion must carry.
    pub generation: u64,
    pub seq: Box<SequenceInfo>,
    pub deadline: Instant,
    /// Tells the worker to abandon the read.
    pub cancel: Arc<AtomicBool>,
    /// Tokens the local prompt cache already attached.
    pub local_len: usize,
    /// First chunk the worker was asked to fetch.
    pub first_chunk: usize,
    /// Pool blocks set aside for the attach.
    pub reserved: mlxcel_core::cache::PagedBlockNeed,
}

/// Per-scheduler state of the tier.
pub(super) struct ExternalPrefixState {
    pub runtime: Arc<ExternalPrefixRuntime>,
    pub parked: VecDeque<ParkedRestore>,
}

impl BatchScheduler {
    /// Whether this scheduler can run the tier, and the pool geometry the
    /// keys bind. An error names the first unsupported fact; an explicitly
    /// enabled tier on such a configuration fails startup.
    pub(crate) fn external_prefix_geometry(&self) -> Result<PoolGeometry, String> {
        if !self.prompt_cache_active() {
            return Err("the prompt cache is disabled".to_string());
        }
        if !matches!(self.decode_storage_backend, DecodeStorageBackend::Paged) {
            return Err(
                "the decode storage backend is not paged (it needs a batching server, \
                 --decode-storage-backend paged or auto)"
                    .to_string(),
            );
        }
        if !self.handoff_supported() || self.paged_sliding_family() {
            return Err(
                "the model does not keep its whole per-token state in pool-backed \
                 full-attention KV (model-owned, recurrent and sliding-window families are \
                 not supported)"
                    .to_string(),
            );
        }
        if self.kv_cache_mode != KVCacheMode::Fp16 || self.batch_kv_quant.is_enabled() {
            return Err("the KV cache is quantized; only the FP16 cache mode is supported".into());
        }
        if self.lora_runtime.is_some() {
            return Err("runtime LoRA scales are active; their identity is per request".into());
        }
        let geometry = probe_block_geometry(self.engine.model(), DEFAULT_PAGED_BLOCK_SIZE)
            .map_err(|err| format!("probing the KV pool geometry failed: {err}"))?;
        let (Ok(kv_heads), Ok(head_dim)) = (
            usize::try_from(geometry.n_kv_heads),
            usize::try_from(geometry.head_dim),
        ) else {
            return Err("the probed KV geometry is negative".to_string());
        };
        Ok(PoolGeometry {
            layers: geometry.num_layers,
            block_tokens: geometry.block_size,
            kv_heads,
            head_dim,
            dtype: geometry.dtype,
        })
    }

    /// Build the tier's runtime for this scheduler's model: check the
    /// configuration is supported, derive the identity from the model
    /// directory's content, and open the selected tier.
    ///
    /// An error is fatal to serving: the operator asked for the tier, and
    /// silently serving without it would hide the misconfiguration.
    /// `adapters` are the ones fused into the weights, in load order, and
    /// `precision` is `PrecisionScope::cache_key` of the loaded model.
    pub(crate) fn open_external_prefix(
        &self,
        config: ExternalPrefixConfig,
        model_dir: &std::path::Path,
        adapters: &[mlxcel_core::autotune::precision::AdapterFiles],
        precision: Option<&str>,
    ) -> Result<Arc<ExternalPrefixRuntime>, String> {
        let flag = config.directory_flag();
        let geometry = self.external_prefix_geometry().map_err(|why| {
            format!("{flag} is not supported for this model and configuration: {why}")
        })?;
        // A runtime RoPE override changes every key the model writes; bind
        // it. Families whose table depends on the prompt length are declined
        // per request instead.
        let regime = match crate::models::rope_overrides::installed() {
            Some(rope) => format!("rope-override:{}", rope.describe()),
            None => "checkpoint".to_string(),
        };
        let unknown = |why: String| {
            format!("{flag}: the model identity is unknown, so external reuse is refused: {why}")
        };
        let settings = mlxcel_core::autotune::precision::current_settings()
            .map_err(|err| unknown(err.to_string()))?;
        let regime = numeric_regime(regime, &settings, precision);
        let started = Instant::now();
        let mut identity = ModelIdentity::from_model_dir(
            model_dir,
            &config.namespace,
            config.weights_revision.as_deref(),
            None,
            &regime,
        )
        .map_err(|err| unknown(format!("{err:#}")))?;
        identity.adapter_revision = ModelIdentity::fused_adapters_revision(adapters)
            .map_err(|err| unknown(format!("{err:#}")))?;
        tracing::info!(
            seconds = started.elapsed().as_secs_f64(),
            weights_revision = %String::from_utf8_lossy(&identity.weights_revision),
            "External prefix identity derived from the model directory"
        );
        ExternalPrefixRuntime::open(
            config,
            identity,
            geometry,
            Arc::clone(&self.batch_metrics.external_prefix),
        )
        .map_err(|err| format!("{flag}: {err:#}"))
    }

    /// Install (or leave off, with `None`) the external prefix tier.
    pub(crate) fn with_external_prefix(
        mut self,
        runtime: Option<Arc<ExternalPrefixRuntime>>,
    ) -> Self {
        self.external_prefix = runtime.map(|runtime| ExternalPrefixState {
            runtime,
            parked: VecDeque::new(),
        });
        self
    }

    /// Requests parked on a restore.
    pub(super) fn external_prefix_parked(&self) -> usize {
        self.external_prefix
            .as_ref()
            .map_or(0, |state| state.parked.len())
    }

    /// Pool blocks set aside for restores in flight.
    pub(super) fn external_prefix_reserved(&self) -> mlxcel_core::cache::PagedBlockNeed {
        let parked = self.external_prefix.iter().flat_map(|s| &s.parked);
        parked.map(|p| p.reserved.clone()).sum()
    }

    /// The block count of [`Self::external_prefix_reserved`].
    pub(super) fn external_prefix_reserved_blocks(&self) -> usize {
        self.external_prefix_reserved().blocks
    }

    pub(super) fn publish_external_prefix_gauges(&self) {
        if let Some(state) = self.external_prefix.as_ref() {
            state.runtime.metrics.reserved_blocks.store(
                self.external_prefix_reserved_blocks() as u64,
                Ordering::Relaxed,
            );
        }
    }

    /// Push a newly admitted sequence onto the prefill queue, answering it
    /// with the queue-full error when the queue cannot take it. A request
    /// parked on an external prefix restore holds a queue slot, so it is
    /// counted against the capacity here; with the tier off nothing is
    /// parked and this is the plain enqueue.
    pub(super) fn enqueue_built_sequence(&mut self, seq: SequenceInfo) {
        let parked = self.external_prefix_parked();
        let result =
            if parked > 0 && self.prefill_queue.len() + parked >= self.prefill_queue.max_size() {
                Err(Box::new(seq))
            } else {
                self.prefill_queue.enqueue(seq)
            };
        if let Err(rejected) = result {
            self.prompt_cache_seq_ctx.remove(&rejected.seq_id);
            self.release_sequence_caches(rejected.seq_id);
            let _ = rejected.response_tx.send(GenerateEvent::Error(
                "Server busy: prefill queue full".to_string(),
            ));
        }
    }

    /// Return a request that was parked on a restore to the prefill queue.
    /// It was admitted when it parked and kept its slot, so it is never
    /// answered "queue full" here (issue #3699).
    pub(super) fn requeue_unparked_sequence(&mut self, seq: SequenceInfo) {
        self.prefill_queue.enqueue_readmitted(seq);
    }

    /// While a restore is parked and nothing else is runnable, wait briefly
    /// for a request instead of blocking on the channel, so the completion
    /// and the deadline are still observed. Returns `true` on shutdown.
    pub(super) fn external_prefix_idle_wait(&mut self) -> bool {
        const POLL: Duration = Duration::from_micros(500);
        match self.request_rx.recv_timeout(POLL) {
            Ok(req) => self.handle_incoming(req),
            Err(mpsc::RecvTimeoutError::Timeout) => false,
            Err(mpsc::RecvTimeoutError::Disconnected) => true,
        }
    }
}

#[cfg(test)]
#[path = "external_prefix_tests.rs"]
mod tests;
