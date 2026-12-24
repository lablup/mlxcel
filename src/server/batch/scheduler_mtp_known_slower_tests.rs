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

//! The scheduler declines the B = 1 MTP burst for a Qwen4-Exp target whose
//! verify block is known to cost more than classic decode (issue #4336):
//! off Metal, a target with dense non-expert projections and 4-bit routed
//! experts (the ModelOpt NVFP4 pack's layout, which the tiny fixture takes
//! with only its routed experts packed) settles to decline at attach time
//! without a profiling window, and publishes why.

use std::sync::Arc;
use std::sync::mpsc;

use super::*;
use crate::models::qwen4_exp::parity_tests::{
    fixture, quantized_tiny_model, routed_expert_quantized_tiny_model, tiny_model,
};
use crate::server::batch::mtp_policy::{MtpPolicyStatus, Verdict};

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

/// A scheduler serving `model` with an MTP dispatch, its policy attached the
/// way `model_worker` attaches it.
fn mtp_scheduler(model: LoadedModel, target: &str) -> BatchScheduler {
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
    .with_speculative_dispatch(crate::server::SpeculativeDispatch::Mtp {
        draft_model_path: std::path::PathBuf::from(
            "/nonexistent/mlxcel-4336-known-slower/must-not-load-drafter",
        ),
        block_size: 2,
        block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
        user_requested_explicit_kind: true,
    })
    .with_mtp_policy(Some(target.to_string()))
}

/// The process environment pins the gate when either switch is set; the
/// default-path assertions below only hold without them.
fn policy_env_is_default() -> bool {
    std::env::var_os("MLXCEL_ENABLE_MTP_B1").is_none()
        && std::env::var_os("MLXCEL_MTP_ADAPTIVE").is_none()
}

#[test]
fn nvfp4_layout_qwen4_target_is_declined_without_profiling_off_metal() {
    let _runtime = crate::initialize_runtime();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !policy_env_is_default() {
        eprintln!("MLXCEL_ENABLE_MTP_B1 or MLXCEL_MTP_ADAPTIVE is set; skipping");
        return;
    }
    let model = qwen4(routed_expert_quantized_tiny_model(&fixture("model"), 4));
    let slower = crate::server::batch::mtp_policy::mtp_verify_slower_than_decode(&model);
    let sched = mtp_scheduler(model, "tiny-qwen4-4336-nvfp4-layout");
    let snapshot = sched
        .batch_observability
        .mtp_policy_snapshot()
        .expect("the policy state is published at attach");
    if mlxcel_core::metal_is_available() {
        assert!(
            slower.is_none(),
            "on Metal the NVFP4-layout verify is not declined"
        );
        return;
    }
    let reason = slower.expect("off Metal the NVFP4-layout verify is known to be slower");
    assert!(!sched.mtp_b1_should_run(), "the B = 1 burst is declined");
    let policy = sched
        .mtp_policy
        .as_ref()
        .expect("the adaptive policy is attached");
    assert!(!policy.is_profiling());
    assert_eq!(policy.profile_probe_rounds(), 0);
    if snapshot.status == MtpPolicyStatus::ExactnessDeclined {
        // The probe's veto outranks the policy's own view in the snapshot;
        // the policy behind it still declines without profiling.
        eprintln!("the probe declined the NVFP4-layout fixture here: {snapshot:?}");
        return;
    }
    assert_eq!(snapshot.status, MtpPolicyStatus::Settled);
    assert_eq!(snapshot.verdict, Some(Verdict::Decline));
    assert_eq!(snapshot.mtp_enabled, Some(false));
    assert_eq!(snapshot.samples, 0, "nothing was profiled");
    assert_eq!(snapshot.acceptance_rate, None);
    assert_eq!(snapshot.decline_detail.as_deref(), Some(reason));
}

/// Targets outside the measured layout are not known to be slower, so the
/// adaptive policy profiles them as before: quantized non-expert projections
/// (`oQ4e-mtp`, the mlx-lm conversions), 8-bit routed experts (the vendor FP8
/// build) and dense routed experts (the bf16 build).
#[test]
fn qwen4_targets_outside_the_measured_layout_still_profile() {
    let _runtime = crate::initialize_runtime();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !policy_env_is_default() {
        eprintln!("MLXCEL_ENABLE_MTP_B1 or MLXCEL_MTP_ADAPTIVE is set; skipping");
        return;
    }
    let fixture = fixture("model");
    for (label, text_model) in [
        ("quantized", quantized_tiny_model(&fixture)),
        (
            "fp8 layout",
            routed_expert_quantized_tiny_model(&fixture, 8),
        ),
        ("dense", tiny_model(&fixture)),
    ] {
        let model = qwen4(text_model);
        assert!(
            crate::server::batch::mtp_policy::mtp_verify_slower_than_decode(&model).is_none(),
            "{label}"
        );
        let sched = mtp_scheduler(
            model,
            &format!("tiny-qwen4-4336-{}", label.replace(' ', "-")),
        );
        let snapshot = sched
            .batch_observability
            .mtp_policy_snapshot()
            .expect("the policy state is published at attach");
        if snapshot.status == MtpPolicyStatus::ExactnessDeclined {
            eprintln!("the probe declined the {label} fixture here: {snapshot:?}");
            continue;
        }
        assert_eq!(snapshot.decline_detail, None, "{label}");
        assert!(
            sched.mtp_policy.as_ref().is_some_and(|p| p.is_profiling()),
            "the {label} target is profiled: {snapshot:?}"
        );
        assert!(
            sched.mtp_b1_should_run(),
            "{label}: profiling forces the burst on"
        );
    }
}
