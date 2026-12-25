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

//! A worker whose speculative dispatch ran the startup exactness probes
//! releases the allocator cache they filled before serving, so its first
//! request runs on the allocator state of a server without a drafter (issue
//! #4420). On GB10 the cached buffers alone changed a Muse Glimmer server's
//! temperature-0 text: the decode attention's cuDNN engine rounds differently
//! on the buffers it is handed. A worker without a drafter ran no probe and
//! keeps its cache.
//!
//! The byte-level failure needs a real checkpoint on CUDA; the reproduction
//! is in `TECHNICAL_REPORTS/0.10/` (the #4420 report). These tests pin the
//! mechanism: the probes' freed buffers stand in as a filled cache.

use std::sync::Arc;
use std::sync::mpsc;

use super::*;
use crate::models::qwen4_exp::parity_tests::{fixture, tiny_model};

fn qwen4(text_model: crate::models::Qwen4ExpModel) -> LoadedModel {
    LoadedModel::Qwen4ExpVLM(crate::vision::Qwen4ExpVLModel {
        text_model,
        vision_encoder: None,
        text_only_path: None,
        processor: crate::vision::processors::qwen2_vl::Qwen2VLProcessor::new_with_norm(
            16, 2, 2, [0.5; 3], [0.5; 3],
        ),
        image_token_id: 0,
        video_token_id: 0,
        vision_start_token_id: 0,
        spatial_merge_size: 2,
    })
}

fn scheduler(model: LoadedModel) -> BatchScheduler {
    use crate::server::config::{DecodeStorageBackend, PreemptionPolicy, ServerConfig};
    use crate::server::state::BatchMetrics;

    let (_tx, rx) = mpsc::channel();
    BatchScheduler::with_config(
        model,
        crate::tokenizer::MlxcelTokenizer::stub(),
        Vec::new(),
        rx,
        4,
        8,
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
        0,
        false,
        PreemptionPolicy::default(),
        ServerConfig::default().max_batch_prefill,
        DecodeStorageBackend::Dense,
    )
}

/// Leave about 16 MiB of freed buffers in the allocator's cache, as a probe
/// leaves the arrays it evaluated, and return the cache size.
fn fill_allocator_cache() -> usize {
    let scratch = mlxcel_core::ones(&[4 * 1024 * 1024], mlxcel_core::dtype::FLOAT32);
    let total = mlxcel_core::sum_all(&scratch);
    mlxcel_core::eval(&total);
    drop(total);
    drop(scratch);
    // The GPU backends return a buffer to the cache once the work that used
    // it has completed.
    mlxcel_core::synchronize_default();
    mlxcel_core::get_cache_memory()
}

/// A DFlash pairing the gate declines (seeded at a width no other test
/// probes or seeds; the verdict cache is process-wide) starts serving with an
/// empty allocator cache, whatever its startup left there.
#[test]
fn a_declined_dflash_worker_releases_the_probe_buffers() {
    use crate::models::speculative_exactness::{ProbeFamily, ProbeKey, seed_decision_for_test};
    let _runtime = crate::initialize_runtime();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if std::env::var_os("MLXCEL_MTP_ALLOW_INEXACT").is_some() {
        eprintln!("MLXCEL_MTP_ALLOW_INEXACT is set; skipping");
        return;
    }
    let block_size = 31u32;
    let text_model = tiny_model(&fixture("model"));
    seed_decision_for_test(
        ProbeKey {
            family: ProbeFamily::Qwen4Exp,
            block_size,
            hidden_size: text_model.config().raw.hidden_size as u32,
            num_hidden_layers: text_model.config().raw.num_hidden_layers as u32,
        },
        false,
    );
    let sched = scheduler(qwen4(text_model));
    let filled = fill_allocator_cache();
    assert!(filled > 0, "the allocator keeps freed buffers in its cache");

    let sched = sched
        .with_speculative_dispatch(crate::server::SpeculativeDispatch::DFlash {
            draft_model_path: std::path::PathBuf::from(
                "/nonexistent/mlxcel-4420-declined-dflash/must-not-load-drafter",
            ),
            block_size,
            block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
            user_requested_explicit_kind: true,
        })
        .with_mtp_policy(Some("tiny-qwen4-4420".to_string()));
    let snapshot = sched
        .batch_observability
        .mtp_policy_snapshot()
        .expect("the policy state is published at attach");
    assert_eq!(
        snapshot.status,
        crate::server::batch::mtp_policy::MtpPolicyStatus::ExactnessDeclined
    );
    assert_eq!(
        mlxcel_core::get_cache_memory(),
        0,
        "the worker serves its first request on an empty allocator cache \
         ({filled} bytes were cached before the dispatch was attached)"
    );
}

/// A worker without a drafter runs no probe, so attaching its (disabled)
/// dispatch and policy leaves its allocator state as it was.
#[test]
fn a_worker_without_a_drafter_keeps_its_allocator_cache() {
    let _runtime = crate::initialize_runtime();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let sched = scheduler(qwen4(tiny_model(&fixture("model"))));
    let filled = fill_allocator_cache();
    assert!(filled > 0, "the allocator keeps freed buffers in its cache");

    let _sched = sched
        .with_speculative_dispatch(crate::server::SpeculativeDispatch::Disabled)
        .with_mtp_policy(Some("tiny-qwen4-4420".to_string()));
    assert!(
        mlxcel_core::get_cache_memory() >= filled,
        "a server without a drafter keeps the allocator state it had"
    );
    mlxcel_core::memory::clear_cache();
}
