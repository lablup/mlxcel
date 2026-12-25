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
//! mechanism on each attach path that probes (a declined DFlash pairing, an
//! admitted one, and each token-only dispatch the gate declines, prompt
//! lookup and the full-model drafter): the probes' freed
//! buffers stand in as a filled cache. The allocator is process-wide, so the
//! assertions compare with what was filled rather than with zero, as
//! `observe_worker_exit_releases_the_workers_mlx_cache` does.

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

/// Elements of the scratch array [`fill_allocator_cache`] frees (16 MiB).
const SCRATCH_FLOATS: i32 = 4 * 1024 * 1024;

/// Leave about 16 MiB of freed buffers in the allocator's cache, as a probe
/// leaves the arrays it evaluated, and return the cache size; `None` on a
/// backend whose allocator reports no cache (MLX's no-gpu CPU allocator
/// returns 0 by upstream design), where there is nothing to observe.
fn fill_allocator_cache() -> Option<u64> {
    let scratch = mlxcel_core::ones(&[SCRATCH_FLOATS], mlxcel_core::dtype::FLOAT32);
    let total = mlxcel_core::sum_all(&scratch);
    mlxcel_core::eval(&total);
    drop(total);
    drop(scratch);
    // The GPU backends return a buffer to the cache once the work that used
    // it has completed.
    mlxcel_core::synchronize_default();
    let filled = mlxcel_core::memory::cache_memory();
    if filled < SCRATCH_FLOATS as u64 * 4 / 2 {
        eprintln!(
            "skipped: the allocator cache reads {filled} bytes after freeing a 16 MiB array; \
             this MLX backend does not track the free-buffer cache"
        );
        return None;
    }
    Some(filled)
}

/// Assert the startup released the cache [`fill_allocator_cache`] filled.
fn assert_cache_released(filled: u64, path: &str) {
    let after = mlxcel_core::memory::cache_memory();
    assert!(
        after < filled / 2,
        "{path}: the worker serves its first request with {after} bytes left in the allocator \
         cache ({filled} bytes were cached before the dispatch was attached)"
    );
}

/// A buffer the worker still holds across the attach.
fn live_array() -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let live = mlxcel_core::ones(&[1024], mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&live);
    live
}

/// The release clears only freed buffers: an array still referenced keeps
/// its contents.
fn assert_live_kept(live: &mlxcel_core::MlxArray) {
    let total = mlxcel_core::sum_all(live);
    mlxcel_core::eval(&total);
    assert_eq!(mlxcel_core::item_f32(&total), 1024.0);
}

/// Seed the gate's verdict for the tiny Qwen4-Exp fixture at `block_size`.
fn seed_qwen4_verdict(text_model: &crate::models::Qwen4ExpModel, block_size: u32, exact: bool) {
    use crate::models::speculative_exactness::{ProbeFamily, ProbeKey, seed_decision_for_test};
    seed_decision_for_test(
        ProbeKey {
            family: ProbeFamily::Qwen4Exp,
            block_size,
            hidden_size: text_model.config().raw.hidden_size as u32,
            num_hidden_layers: text_model.config().raw.num_hidden_layers as u32,
        },
        exact,
    );
}

fn dflash_dispatch(block_size: u32) -> crate::server::SpeculativeDispatch {
    crate::server::SpeculativeDispatch::DFlash {
        draft_model_path: std::path::PathBuf::from(
            "/nonexistent/mlxcel-4420-startup-probe-release/must-not-load-drafter",
        ),
        block_size,
        block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
        user_requested_explicit_kind: true,
    }
}

/// The process environment pins the gate when it is set; the verdicts these
/// tests seed only decide without it.
fn gate_pinned() -> bool {
    let pinned = std::env::var_os("MLXCEL_MTP_ALLOW_INEXACT").is_some();
    if pinned {
        eprintln!("MLXCEL_MTP_ALLOW_INEXACT is set; skipping");
    }
    pinned
}

/// A DFlash pairing the gate declines (seeded at a width no other test
/// probes or seeds; the verdict cache is process-wide) starts serving with the
/// allocator cache released, whatever its startup left there.
#[test]
fn a_declined_dflash_worker_releases_the_probe_buffers() {
    let _runtime = crate::initialize_runtime();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if gate_pinned() {
        return;
    }
    let block_size = 31u32;
    let text_model = tiny_model(&fixture("model"));
    seed_qwen4_verdict(&text_model, block_size, false);
    let sched = scheduler(qwen4(text_model));
    let live = live_array();
    let Some(filled) = fill_allocator_cache() else {
        return;
    };

    let sched = sched
        .with_speculative_dispatch(dflash_dispatch(block_size))
        .with_mtp_policy(Some("tiny-qwen4-4420".to_string()));
    let snapshot = sched
        .batch_observability
        .mtp_policy_snapshot()
        .expect("the policy state is published at attach");
    assert_eq!(
        snapshot.status,
        crate::server::batch::mtp_policy::MtpPolicyStatus::ExactnessDeclined
    );
    assert_cache_released(filled, "declined DFlash");
    assert_live_kept(&live);
}

/// A DFlash pairing the gate admits keeps its dispatch and also starts on a
/// released cache: the clear drops only buffers nothing holds. Seeded at a
/// width no other test probes or seeds; width 2, which an admitted Qwen4-Exp
/// pairing also probes off Metal, is left to its real probe, since other
/// tests read the fixture's width-2 verdict.
#[test]
fn an_admitted_dflash_worker_releases_the_probe_buffers_and_keeps_its_dispatch() {
    let _runtime = crate::initialize_runtime();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if gate_pinned() {
        return;
    }
    let block_size = 21u32;
    let text_model = tiny_model(&fixture("model"));
    seed_qwen4_verdict(&text_model, block_size, true);
    let sched = scheduler(qwen4(text_model));
    let live = live_array();
    let Some(filled) = fill_allocator_cache() else {
        return;
    };

    let sched = sched
        .with_speculative_dispatch(dflash_dispatch(block_size))
        .with_mtp_policy(Some("tiny-qwen4-4420".to_string()));
    assert!(
        matches!(
            sched.speculative_dispatch(),
            crate::server::SpeculativeDispatch::DFlash { .. }
        ),
        "an admitted pairing keeps its dispatch"
    );
    assert_cache_released(filled, "admitted DFlash");
    assert_live_kept(&live);
}

/// Prompt lookup the Qwen4-Exp gate declines turns off in
/// `with_speculative_dispatch`, so `with_mtp_policy` sees no dispatch; the
/// release runs at the decline instead. Seeded at a width no other test
/// probes or seeds.
#[test]
fn declined_prompt_lookup_releases_the_probe_buffers() {
    let _runtime = crate::initialize_runtime();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if gate_pinned() {
        return;
    }
    let max_draft = 22usize;
    let text_model = tiny_model(&fixture("model"));
    seed_qwen4_verdict(&text_model, max_draft as u32 + 1, false);
    let sched = scheduler(qwen4(text_model));
    let Some(filled) = fill_allocator_cache() else {
        return;
    };

    let sched = sched
        .with_speculative_dispatch(crate::server::SpeculativeDispatch::PromptLookup {
            config: mlxcel_core::speculative::prompt_lookup::PromptLookupConfig {
                max_draft,
                ..Default::default()
            },
            max_batch: 4,
        })
        .with_mtp_policy(Some("tiny-qwen4-4420".to_string()));
    assert!(
        matches!(
            sched.speculative_dispatch(),
            crate::server::SpeculativeDispatch::Disabled
        ),
        "the gate turns declined prompt lookup off"
    );
    assert_cache_released(filled, "declined prompt lookup");
}

/// The full-model drafter (#4426) takes the same token-only decline as
/// prompt lookup, so its worker releases there too. Seeded at a width no
/// other test probes or seeds.
#[test]
fn a_declined_full_model_drafter_releases_the_probe_buffers() {
    let _runtime = crate::initialize_runtime();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if gate_pinned() {
        return;
    }
    let block_size = 51u32;
    let text_model = tiny_model(&fixture("model"));
    seed_qwen4_verdict(&text_model, block_size + 1, false);
    let sched = scheduler(qwen4(text_model));
    let Some(filled) = fill_allocator_cache() else {
        return;
    };

    let sched = sched
        .with_speculative_dispatch(crate::server::SpeculativeDispatch::FullModel {
            draft_model_path: std::path::PathBuf::from("unused-draft-model"),
            block_size,
            block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
            user_requested_explicit_kind: true,
            max_batch: 2,
        })
        .with_mtp_policy(Some("tiny-qwen4-4420".to_string()));
    assert!(
        matches!(
            sched.speculative_dispatch(),
            crate::server::SpeculativeDispatch::Disabled
        ),
        "the gate turns a declined full-model drafter off"
    );
    assert_cache_released(filled, "declined full-model drafter");
}

/// A worker without a drafter runs no probe, so attaching its (disabled)
/// dispatch and policy leaves its allocator state as it was.
#[test]
fn a_worker_without_a_drafter_keeps_its_allocator_cache() {
    let _runtime = crate::initialize_runtime();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let sched = scheduler(qwen4(tiny_model(&fixture("model"))));
    let Some(filled) = fill_allocator_cache() else {
        return;
    };

    let _sched = sched
        .with_speculative_dispatch(crate::server::SpeculativeDispatch::Disabled)
        .with_mtp_policy(Some("tiny-qwen4-4420".to_string()));
    assert!(
        mlxcel_core::memory::cache_memory() >= filled,
        "a server without a drafter keeps the allocator state it had"
    );
    mlxcel_core::memory::clear_cache();
}
