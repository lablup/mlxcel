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

//! Memory estimates for a pipeline of models, whose caller sizes the parts.

use super::{
    HEADROOM_FACTOR_ENV, KVCacheMode, KvSource, MemoryEstimate, QuantHint, WeightsSource,
    backend_inflight_reserve_bytes, compute_runtime_headroom, format_bytes, get_hardware,
    resolve_available_memory, resolve_headroom_factor,
};

/// What a pipeline of models needs at its highest point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineParts {
    /// Weights held for the whole run.
    pub weights_bytes: u64,
    /// Per-token state of the model that keeps some.
    pub cache_bytes: u64,
    /// What `cache_bytes` was sized for.
    pub cache_detail: String,
    /// Tokens `cache_bytes` was sized for.
    pub cache_tokens: u64,
    /// Transient buffers on top of both.
    pub working_bytes: u64,
}

/// The estimate and the fit verdict for `parts`, with the allocator headroom
/// and the available memory every other estimate uses.
///
/// Used by: the music family's memory estimate.
#[must_use]
pub fn estimate_pipeline(parts: PipelineParts) -> MemoryEstimate {
    let headroom_factor = resolve_headroom_factor();
    let held = parts.weights_bytes.saturating_add(parts.cache_bytes);
    let backend_inflight_bytes = backend_inflight_reserve_bytes();
    let runtime_headroom_bytes = compute_runtime_headroom(held, headroom_factor)
        .saturating_add(parts.working_bytes)
        .saturating_add(backend_inflight_bytes);
    let total_bytes = held.saturating_add(runtime_headroom_bytes);
    let available_bytes = resolve_available_memory(get_hardware());
    MemoryEstimate {
        weights_bytes: parts.weights_bytes,
        kv_cache_bytes: parts.cache_bytes,
        runtime_headroom_bytes,
        activation_bytes: parts.working_bytes,
        backend_inflight_bytes,
        host_shadow_bytes: 0,
        host_ram_available_bytes: 0,
        host_shadow_fits: true,
        total_bytes,
        available_bytes,
        fits: total_bytes <= available_bytes,
        weights_source: WeightsSource::ExactSafetensors,
        kv_source: KvSource::Config,
        kv_detail: parts.cache_detail,
        headroom_factor,
        ctx_len: parts.cache_tokens,
        batch: 1,
        quant: QuantHint::Default,
        kv_dtype_int8: false,
        kv_mode: KVCacheMode::Fp16,
    }
}

/// Render an estimate of [`estimate_pipeline`] under `title`.
///
/// Used by: `mlxcel generate-music`, `mlxcel serve --music-model`.
#[must_use]
pub fn format_pipeline_estimate(title: &str, est: &MemoryEstimate) -> String {
    let overhead = est
        .runtime_headroom_bytes
        .saturating_sub(est.activation_bytes);
    format!(
        "=== Memory Estimate: {title} ===\n  \
         Weights:         {}\n  \
         Caches:          {}  ({})\n  \
         Working set:     {}\n  \
         Overhead:        {}  ({HEADROOM_FACTOR_ENV} {:.2})\n  \
         -----\n  \
         Total estimate:  {}\n  \
         Available:       {}\n",
        format_bytes(est.weights_bytes),
        format_bytes(est.kv_cache_bytes),
        est.kv_detail,
        format_bytes(est.activation_bytes),
        format_bytes(overhead),
        est.headroom_factor,
        format_bytes(est.total_bytes),
        format_bytes(est.available_bytes),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_parts_add_up_and_decide_the_fit() {
        let _env = crate::test_support::env_lock::env_lock();
        let parts = |working_bytes| PipelineParts {
            weights_bytes: 1000,
            cache_bytes: 200,
            cache_detail: "12 tokens".to_string(),
            cache_tokens: 12,
            working_bytes,
        };
        let small = estimate_pipeline(parts(50));
        assert_eq!(
            small.total_bytes,
            1200 + small.runtime_headroom_bytes,
            "{small:?}"
        );
        assert!(small.runtime_headroom_bytes >= 50 + small.backend_inflight_bytes);
        assert!(small.fits);
        let text = format_pipeline_estimate("a model", &small);
        assert!(
            text.contains("a model") && text.contains("12 tokens"),
            "{text}"
        );
        assert!(!estimate_pipeline(parts(u64::MAX)).fits);
    }
}
