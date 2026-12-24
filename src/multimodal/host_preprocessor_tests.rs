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

use std::sync::OnceLock;

use image::DynamicImage;
use mlxcel_core::dtype;
use mlxcel_core::streams::{DefaultDeviceGuard, lock_default_device};

use super::export::validate_sequence_capacity;
use super::{
    CONTEXT_CAPACITY_ENV, FakeHostMultimodalPreprocessor, HostMultimodalPreprocessor,
    HostPreprocessorError, XlaVisionBackend, XlaVisionBackendPolicy,
    ensure_xla_image_context_capacity, export_llava_prefill, export_mlx_tensor,
    export_qwen2_vl_prefill, load_xla_image_preprocessor, validate_processor_shape,
    xla_image_context_floor, xla_image_surviving_bucket_warning,
};
#[cfg(feature = "xla-iree")]
use super::{prepare_youtu_vl_prompt, reject_qwen3_standard_prefill};
use crate::multimodal::vlm_prompt::ImageTokenBlockError;
use crate::vision::merge::merge_llava;

/// Where MLX's default device was before the first test here moved it, so
/// [`the_default_device_is_restored_after_the_export_tests`] can check that it
/// came back.
static DEFAULT_DEVICE_BEFORE: OnceLock<bool> = OnceLock::new();

/// Run one export test on the CPU. Bind the result to a named local for the
/// test's duration: the lock keeps other tests from observing a half-moved
/// device, and the guard restores the previous default device when it drops.
/// The `Once` this replaces moved the process-wide default device for good, so
/// under `--test-threads=1` every real-checkpoint gate that sorted after this
/// module measured the CPU backend (issue #1421).
///
/// The lock is `mlx_test_guard`, which holds
/// `mlxcel_core::streams::lock_default_device`, the one process-wide lock
/// every default-device mover takes, and not a lock private to this module.
/// It also keeps these evaluations off the GPU stream while another test runs
/// there (issue #3660). A private lock would exclude only the tests in this file,
/// while `vision::merge` holds a CPU guard for each of its own four tests and
/// `mlx_test_guard` measures real checkpoints through the same device; with
/// two separate locks those spans interleave and the baseline recorded below
/// is whichever device the other module happened to be holding.
///
/// The tuple order is load-bearing. Tuple fields drop in declaration order,
/// so the device guard must come first: releasing the lock before the device
/// is restored would let the next test take the lock and record the *moved*
/// device as its baseline, which is the leak this helper exists to prevent.
fn cpu_device() -> (
    DefaultDeviceGuard,
    crate::models::embedding_test_support::MlxTestGuard,
) {
    let lock = crate::models::embedding_test_support::mlx_test_guard();
    DEFAULT_DEVICE_BEFORE.get_or_init(mlxcel_core::default_device_is_gpu);
    let device = DefaultDeviceGuard::cpu();
    (device, lock)
}

fn images(count: usize) -> Vec<DynamicImage> {
    (0..count).map(|_| DynamicImage::new_rgb8(2, 2)).collect()
}

fn fake() -> FakeHostMultimodalPreprocessor {
    FakeHostMultimodalPreprocessor {
        image_token_id: -200,
        tokens_per_image: 2,
        hidden_size: 3,
        max_sequence_len: 32,
    }
}

#[cfg(feature = "xla-iree")]
#[test]
fn youtu_vl_placeholder_selection_prefers_image_then_video_then_insertion() {
    const IMAGE: i32 = 100;
    const VIDEO: i32 = 101;
    const START: i32 = 102;
    const END: i32 = 103;
    let shapes = [(4, 4)];

    let (tokens, target) =
        prepare_youtu_vl_prompt(&[1, VIDEO, IMAGE, 2], &shapes, 2, IMAGE, VIDEO, START, END)
            .unwrap();
    assert_eq!(target, IMAGE);
    assert_eq!(tokens, vec![1, VIDEO, IMAGE, IMAGE, IMAGE, IMAGE, 2]);

    let (tokens, target) = prepare_youtu_vl_prompt(
        &[1, VIDEO, VIDEO, VIDEO, VIDEO, 2],
        &shapes,
        2,
        IMAGE,
        VIDEO,
        START,
        END,
    )
    .unwrap();
    assert_eq!(target, VIDEO);
    assert!(!tokens.contains(&IMAGE));

    let (tokens, target) =
        prepare_youtu_vl_prompt(&[1, 2], &shapes, 2, IMAGE, VIDEO, START, END).unwrap();
    assert_eq!(target, IMAGE);
    assert_eq!(tokens, vec![1, START, IMAGE, IMAGE, IMAGE, IMAGE, END, 2]);
}

#[cfg(feature = "xla-iree")]
#[test]
fn youtu_vl_prompt_expands_one_placeholder_per_image() {
    const IMAGE: i32 = 100;
    const VIDEO: i32 = 101;
    const START: i32 = 102;
    const END: i32 = 103;

    let (tokens, target) = prepare_youtu_vl_prompt(
        &[1, IMAGE, 2, IMAGE, 3],
        &[(4, 4), (2, 2)],
        2,
        IMAGE,
        VIDEO,
        START,
        END,
    )
    .unwrap();

    assert_eq!(target, IMAGE);
    assert_eq!(tokens, vec![1, IMAGE, IMAGE, IMAGE, IMAGE, 2, IMAGE, 3]);
}

#[cfg(feature = "xla-iree")]
#[test]
fn youtu_vl_prompt_rejects_ambiguous_partial_expansion() {
    const IMAGE: i32 = 100;
    let error = prepare_youtu_vl_prompt(&[1, IMAGE, IMAGE, 2], &[(4, 4)], 2, IMAGE, 101, 102, 103)
        .unwrap_err();
    assert!(matches!(
        error,
        HostPreprocessorError::ExpandedLength {
            actual: 2,
            expected: 4
        }
    ));
}

#[cfg(feature = "xla-iree")]
#[test]
#[ignore = "requires YOUTU_VL_MODEL_DIR and the pinned production IREE runtime/compiler"]
fn pinned_youtu_vl_checkpoint_executes_one_iree_vision_bucket() {
    let model_dir =
        std::env::var("YOUTU_VL_MODEL_DIR").expect("set YOUTU_VL_MODEL_DIR to the checkpoint");
    let device = std::env::var("MLXCEL_XLA_DEVICE").unwrap_or_else(|_| "local-task".to_string());
    let mut projector =
        mlxcel_xla::IreeYoutuVlProjector::load(std::path::Path::new(&model_dir), &device).unwrap();
    let patch_width = 3 * 16 * 16;
    let patch_rows = (0..16 * patch_width)
        .map(|index| (index % 257) as f32 / 128.0 - 1.0)
        .collect::<Vec<_>>();
    let projection = projector.project(&patch_rows, &[(4, 4)]).unwrap();
    assert_eq!(projection.shape, [4, projector.text_hidden()]);
    assert!(projection.values.iter().all(|value| value.is_finite()));
    assert_eq!(projection.merged_tokens_per_image, vec![4]);
    assert_eq!(projector.active_bucket(), Some(16));
}

#[test]
fn iree_vision_contract_policy_is_explicit_and_strict() {
    assert_eq!(
        XlaVisionBackendPolicy::from_value(None).unwrap(),
        XlaVisionBackendPolicy::Auto
    );
    assert_eq!(
        XlaVisionBackendPolicy::from_value(Some("auto")).unwrap(),
        XlaVisionBackendPolicy::Auto
    );
    assert_eq!(
        XlaVisionBackendPolicy::from_value(Some("host")).unwrap(),
        XlaVisionBackendPolicy::Host
    );
    assert_eq!(
        XlaVisionBackendPolicy::from_value(Some("iree")).unwrap(),
        XlaVisionBackendPolicy::Iree
    );
    assert!(XlaVisionBackendPolicy::from_value(Some("cuda")).is_err());
    assert_eq!(fake().backend(), XlaVisionBackend::Host);
}

#[cfg(feature = "xla-backend")]
#[test]
fn ordinary_preprocessors_do_not_claim_the_deepstack_entry() {
    assert!(
        fake()
            .prepare_deepstack(&[1, -200, 2], &images(1))
            .unwrap()
            .is_none()
    );
}

#[cfg(feature = "xla-iree")]
#[test]
fn qwen3_standard_prefill_is_rejected_instead_of_dropping_deepstack() {
    let error = reject_qwen3_standard_prefill().unwrap_err();
    assert!(error.to_string().contains("refusing to omit side features"));
}

#[test]
fn xla_loader_keeps_text_and_unqualified_vlm_image_capability_false() {
    // `llama` and root `gemma3` (without `vision_config`) are text-only, and
    // `mllama` is a VLM family whose processor and position contract has never
    // been qualified for XLA. All three are capability downgrades rather than
    // errors. `qwen2_vl` is deliberately not in this set: it is qualified, so a
    // build that cannot run it is an error instead, pinned by
    // `xla_loader_rejects_qwen2_vl_without_the_iree_feature` below.
    for model_type in ["llama", "mllama", "gemma3"] {
        let model_dir = tempfile::tempdir().unwrap();
        std::fs::write(
            model_dir.path().join("config.json"),
            format!(r#"{{"model_type":"{model_type}"}}"#),
        )
        .unwrap();
        let preprocessor = load_xla_image_preprocessor(model_dir.path()).unwrap();
        assert!(
            preprocessor.is_none(),
            "{model_type} is not a qualified LLaVA host/runtime pair"
        );
    }
}

/// Ministral 3 runs as text on OpenXLA (#4282); its Pixtral tower is not
/// qualified, so an image request keeps the "does not support image input"
/// refusal its callers raise on `None`.
#[test]
fn xla_loader_keeps_ministral3_image_capability_false() {
    let model_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        model_dir.path().join("config.json"),
        r#"{"model_type":"mistral3","text_config":{"model_type":"ministral3"},
            "vision_config":{"model_type":"pixtral"}}"#,
    )
    .unwrap();
    assert!(
        load_xla_image_preprocessor(model_dir.path())
            .unwrap()
            .is_none()
    );
}

/// Qwen2-VL is qualified for the XLA vision path but has no MLX fallback, so a
/// build without `xla-iree` has no way to embed its images. The loader reports
/// that as a build-configuration error instead of downgrading capability to
/// `Ok(None)`, which would be indistinguishable from a text-only checkpoint and
/// would start a session that silently ignores images. Gated to the build the
/// contract is about: with `xla-iree` the same config takes the IREE load path.
#[cfg(not(feature = "xla-iree"))]
#[test]
fn xla_loader_rejects_qwen2_vl_without_the_iree_feature() {
    for (model_type, family) in [("qwen2_vl", "Qwen2-VL"), ("qwen2_5_vl", "Qwen2.5-VL")] {
        let model_dir = tempfile::tempdir().unwrap();
        std::fs::write(
            model_dir.path().join("config.json"),
            format!(r#"{{"model_type":"{model_type}"}}"#),
        )
        .unwrap();
        let error = load_xla_image_preprocessor(model_dir.path())
            .err()
            .expect("qwen_vl without xla-iree must fail startup, not downgrade image capability");
        let HostPreprocessorError::InvalidConfig(message) = &error else {
            panic!("expected a build-configuration error, got {error:?}");
        };
        assert!(
            message.contains(family),
            "the message must name the family {family}: {message}"
        );
        assert!(
            message.contains("requires the xla-iree feature"),
            "the message must name the missing feature: {message}"
        );
        assert!(
            message.contains("--features xla-iree"),
            "the message must carry the actionable rebuild instruction: {message}"
        );
    }
}

#[test]
fn xla_loader_fails_startup_for_llava_missing_required_artifacts() {
    let model_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        model_dir.path().join("config.json"),
        r#"{
            "model_type": "llava",
            "text_config": {
                "model_type": "llama",
                "hidden_size": 8,
                "max_position_embeddings": 32
            },
            "vision_config": {
                "model_type": "siglip_vision_model",
                "num_hidden_layers": 1,
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 1,
                "patch_size": 2,
                "image_size": 4,
                "num_channels": 3
            },
            "image_token_index": -200
        }"#,
    )
    .unwrap();

    let error = load_xla_image_preprocessor(model_dir.path())
        .err()
        .expect("qualified LLaVA without projector/vision/embedding artifacts must fail");
    assert!(
        !matches!(error, HostPreprocessorError::FamilyMismatch { .. }),
        "a qualified family must fail startup, not silently downgrade capability: {error}"
    );
}

#[test]
fn fake_preprocessor_handles_zero_one_and_multiple_placeholders() {
    let zero = fake().prepare(&[1, 2], &[]).unwrap();
    assert_eq!(zero.token_ids, vec![1, 2]);
    assert!(zero.modalities.is_empty());

    let one = fake().prepare(&[1, -200, 2], &images(1)).unwrap();
    assert_eq!(one.token_ids, vec![1, -200, -200, 2]);
    assert_eq!(one.modalities[0].item_count, 1);
    assert_eq!(one.modalities[0].token_count, 2);

    let multiple = fake().prepare(&[1, -200, 2, -200, 3], &images(2)).unwrap();
    assert_eq!(multiple.token_ids, vec![1, -200, -200, 2, -200, -200, 3]);
    assert_eq!(multiple.modalities[0].item_count, 2);
    assert_eq!(multiple.modalities[0].token_count, 4);
}

#[test]
fn fake_preprocessor_rejects_media_count_mismatch() {
    let error = fake().prepare(&[1, -200, 2], &images(2)).unwrap_err();
    assert!(matches!(
        error,
        HostPreprocessorError::Placeholder(ImageTokenBlockError::MediaCardinality {
            placeholder_count: 1,
            image_count: 2,
        })
    ));
}

#[test]
fn fake_preprocessor_rejects_expanded_sequence_over_capacity() {
    let preprocessor = FakeHostMultimodalPreprocessor {
        max_sequence_len: 3,
        ..fake()
    };
    let error = preprocessor.prepare(&[1, -200, 2], &images(1)).unwrap_err();
    assert!(matches!(
        error,
        HostPreprocessorError::SequenceCapacity {
            actual: 4,
            maximum: 3,
        }
    ));
}

#[test]
fn canonical_two_image_expansion_still_obeys_model_context_capacity() {
    let visual_tokens = 2 * 64;
    let prompt_tokens = 2;
    let expanded = visual_tokens + prompt_tokens;
    let error = validate_sequence_capacity(expanded, expanded - 1).unwrap_err();
    assert!(matches!(
        error,
        HostPreprocessorError::SequenceCapacity {
            actual,
            maximum
        } if actual == expanded && maximum == expanded - 1
    ));
}

#[test]
fn processor_shape_validation_rejects_layout_and_size_drift() {
    let error = validate_processor_shape(&[1, 224, 224, 3], 1, 224).unwrap_err();
    assert!(matches!(
        error,
        HostPreprocessorError::ProcessorShape { .. }
    ));

    let error = validate_processor_shape(&[1, 3, 336, 336], 1, 224).unwrap_err();
    assert!(matches!(
        error,
        HostPreprocessorError::ProcessorShape { .. }
    ));
}

#[test]
fn owned_llava_export_matches_existing_mlx_merge_fixture() {
    let _cpu = cpu_device();
    let text = mlxcel_core::from_slice_f32(&[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5], &[1, 4, 2]);
    let ids = mlxcel_core::from_slice_i32(&[7, 42, 42, 8], &[1, 4]);
    let vision = mlxcel_core::from_slice_f32(&[10.0, 11.0, 12.0, 13.0], &[1, 2, 2]);
    let merged = merge_llava(42, &vision, &text, &ids);
    let expected_bytes = mlxcel_core::try_array_to_raw_bytes(&merged.inputs_embeds).unwrap();

    let prepared = export_llava_prefill(vec![7, 42, 42, 8], merged, 42, 1, 2, 2).unwrap();

    assert_eq!(prepared.embeddings.bytes, expected_bytes);
    assert_eq!(prepared.embeddings.shape, vec![1, 4, 2]);
    assert_eq!(
        prepared.positions,
        mlxcel_core::session::PreparedPositions::Sequential {
            start: 0,
            length: 4,
        }
    );
    assert!(prepared.attention_bias.causal);
    assert_eq!(prepared.attention_bias.tensor.shape, vec![1, 1, 1, 4]);
    assert!(
        prepared
            .attention_bias
            .tensor
            .bytes
            .iter()
            .all(|&byte| byte == 0)
    );
}

#[test]
fn mlx_export_supports_f16_bf16_and_f32_with_exact_byte_counts() {
    let _cpu = cpu_device();
    let values = mlxcel_core::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2]);
    for mlx_dtype in [dtype::FLOAT16, dtype::BFLOAT16, dtype::FLOAT32] {
        let array = mlxcel_core::astype(&values, mlx_dtype);
        let exported = export_mlx_tensor(&array, "test tensor").unwrap();
        assert_eq!(exported.bytes.len(), 4 * exported.dtype.size_bytes());
        assert_eq!(exported.shape, vec![1, 2, 2]);
    }
}

#[test]
fn llava_export_rejects_hidden_size_mismatch() {
    let _cpu = cpu_device();
    let text = mlxcel_core::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2]);
    let merged = crate::vision::merge::InputEmbeddings {
        inputs_embeds: text,
        attention_mask_4d: None,
    };
    let error = export_llava_prefill(vec![1, 2], merged, 42, 0, 2, 3).unwrap_err();
    assert!(matches!(
        error,
        HostPreprocessorError::EmbeddingShape { .. }
    ));
}

#[test]
fn qwen2_vl_export_builds_exact_mrope_positions_and_delta() {
    let _cpu = cpu_device();
    let merged = crate::vision::merge::InputEmbeddings {
        inputs_embeds: mlxcel_core::from_slice_f32(&[0.0; 12], &[1, 6, 2]),
        attention_mask_4d: None,
    };
    let prepared = export_qwen2_vl_prefill(
        vec![10, 42, 42, 42, 42, 11],
        merged,
        &[(1, 4, 4)],
        42,
        43,
        2,
        2,
    )
    .unwrap();

    let mlxcel_core::session::PreparedPositions::Mrope3D { tensor, rope_delta } =
        prepared.positions
    else {
        panic!("Qwen2-VL must export M-RoPE positions");
    };
    assert_eq!(rope_delta, -2);
    assert_eq!(tensor.shape, vec![3, 6]);
    let positions = tensor
        .bytes
        .chunks_exact(4)
        .map(|bytes| i32::from_ne_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(
        positions,
        vec![
            0, 1, 1, 1, 1, 3, // temporal axis
            0, 1, 1, 2, 2, 3, // height axis
            0, 1, 2, 1, 2, 3, // width axis
        ]
    );
    assert_eq!(prepared.modalities[0].family, "qwen2_vl");
    assert_eq!(prepared.modalities[0].item_count, 1);
    assert_eq!(prepared.modalities[0].token_count, 4);
}

#[test]
fn qwen2_vl_export_rejects_video_and_cross_image_run_drift() {
    let _cpu = cpu_device();
    let input = || crate::vision::merge::InputEmbeddings {
        inputs_embeds: mlxcel_core::from_slice_f32(&[0.0; 12], &[1, 6, 2]),
        attention_mask_4d: None,
    };
    let video = export_qwen2_vl_prefill(
        vec![10, 43, 42, 42, 42, 11],
        input(),
        &[(1, 4, 4)],
        42,
        43,
        2,
        2,
    )
    .unwrap_err();
    assert!(matches!(video, HostPreprocessorError::InvalidConfig(_)));

    let split_runs = export_qwen2_vl_prefill(
        vec![42, 42, 10, 42, 42, 11],
        input(),
        &[(1, 4, 4)],
        42,
        43,
        2,
        2,
    )
    .unwrap_err();
    assert!(matches!(
        split_runs,
        HostPreprocessorError::InvalidConfig(_)
    ));
}

/// Issue #1421: once every test here that moved the default device has run
/// (they all sort before this one, and the gates run tests in name order under
/// `--test-threads=1`), the default device is where it was before the first of
/// them touched it. The old `Once` left it on the CPU, and the real-checkpoint
/// gates that sorted after this module scored a reranker on the CPU backend.
/// Without `--test-threads=1` the shared lock still makes the check
/// meaningful for whichever export tests ran before it.
#[test]
fn the_default_device_is_restored_after_the_export_tests() {
    let _lock = lock_default_device();
    // A guard taken without the shared lock is somebody else's live span, not
    // a leak this test can diagnose, so stand down rather than report one.
    // Same exemption `mlx_test_guard` carries, and for the same reason.
    if mlxcel_core::streams::default_device_guards_held() > 0 {
        return;
    }
    let before = *DEFAULT_DEVICE_BEFORE.get_or_init(mlxcel_core::default_device_is_gpu);
    assert_eq!(
        mlxcel_core::default_device_is_gpu(),
        before,
        "an export test moved MLX's default device and did not restore it"
    );
    // The same invariant `mlx_test_guard` asserts for the gates: with a GPU
    // backend and no operator request for the CPU, the default device is the
    // GPU. This catches a leak from any module that ran before this one, not
    // only from this file.
    if mlxcel_core::gpu_backend_available() && !crate::execution::runtime::cpu_override_requested()
    {
        assert!(
            before,
            "a test that ran before this module left MLX's default device on the CPU"
        );
    }
}

/// The pinned 4B checkpoint's geometry, so the expected numbers below are the
/// ones a real Molmo2 load would produce rather than invented ones.
fn molmo2_checkpoint_dir() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"molmo2","image_patch_id":151938}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("preprocessor_config.json"),
        r#"{"max_crops":8,"patch_size":14,"pooling_size":[2,2],"size":{"height":378,"width":378}}"#,
    )
    .unwrap();
    dir
}

#[test]
fn surviving_buckets_without_an_image_shape_warn_about_the_dropped_capacity() {
    let warning = xla_image_surviving_bucket_warning(&[256], &[256, 2048], Some(1834))
        .expect("dropping the only image-capable bucket must warn");
    assert!(warning.contains("refused at admission"), "{warning}");
    assert!(
        warning.contains("2048"),
        "the warning must name the dropped capacity: {warning}"
    );
    assert!(
        warning.contains("1834"),
        "the warning must name the image floor: {warning}"
    );
    assert!(
        warning.contains("256"),
        "the warning must name the largest surviving shape: {warning}"
    );
}

#[test]
fn a_surviving_image_bucket_produces_no_warning() {
    assert_eq!(
        xla_image_surviving_bucket_warning(&[256, 2048], &[256, 2048], Some(1834)),
        None,
        "an image-capable surviving bucket needs no warning"
    );
}

#[test]
fn dropping_a_smaller_bucket_while_an_image_bucket_survives_produces_no_warning() {
    assert_eq!(
        xla_image_surviving_bucket_warning(&[2048], &[256, 2048], Some(1834)),
        None,
        "text can lose a shape without losing image capability"
    );
}

#[test]
fn no_floor_or_no_image_capable_request_produces_no_warning() {
    assert_eq!(
        xla_image_surviving_bucket_warning(&[256], &[256, 2048], None),
        None,
        "a checkpoint with no derived floor is never warned about"
    );
    assert_eq!(
        xla_image_surviving_bucket_warning(&[256], &[256], Some(1834)),
        None,
        "the pre-load guard owns the case where nothing was requested above the floor"
    );
}

#[test]
fn molmo2_image_floor_is_the_tallest_tiling_not_the_square_one() {
    let dir = molmo2_checkpoint_dir();
    let floor = xla_image_context_floor(dir.path()).expect("Molmo2 geometry must derive a floor");
    // 8x1 tiling: low-res 14*(14+1)=210, high-res 108*(14+1)=1620, framing 4.
    assert_eq!(floor, 1834);
    // A square image reaches only 424 (210 + 210 + 4), which is what the
    // 224x224 fixture produces. Sizing on that would reject tall photographs,
    // so the floor must be strictly larger.
    assert!(
        floor > 424,
        "floor {floor} must exceed the square-image case"
    );
}

#[test]
fn a_checkpoint_without_a_derived_formula_has_no_floor() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"qwen2_vl"}"#,
    )
    .unwrap();
    assert_eq!(xla_image_context_floor(dir.path()), None);
    // No floor means no guard, not a rejection.
    assert!(ensure_xla_image_context_capacity(dir.path(), 256, false).is_ok());
}

#[test]
fn a_missing_preprocessor_config_reports_no_floor_instead_of_guessing() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"molmo2","image_patch_id":151938}"#,
    )
    .unwrap();
    assert_eq!(xla_image_context_floor(dir.path()), None);
}

#[test]
fn the_default_capacity_is_rejected_with_the_derived_requirement() {
    let dir = molmo2_checkpoint_dir();
    let error = ensure_xla_image_context_capacity(dir.path(), 256, false)
        .expect_err("a graph that cannot admit any image must fail at startup");
    let HostPreprocessorError::InvalidConfig(message) = &error else {
        panic!("expected a configuration error, got {error:?}");
    };
    assert!(
        message.contains("1834"),
        "the message must carry the derived requirement: {message}"
    );
    assert!(
        message.contains(CONTEXT_CAPACITY_ENV),
        "the message must name the variable to set: {message}"
    );
    assert!(
        message.contains("256"),
        "the message must show the capacity that was rejected: {message}"
    );
    assert!(
        message.contains("accepts every image that fits it"),
        "the message must say a smaller capacity still serves images: {message}"
    );
    assert!(
        !message.contains('#'),
        "operator-facing text must not carry issue numbers: {message}"
    );
}

#[test]
fn an_operator_pinned_capacity_is_never_second_guessed() {
    let dir = molmo2_checkpoint_dir();
    // Text-only serving from a VLM checkpoint is a real workload, and capacity
    // is what every decode step attends over, so a deliberately small graph
    // must start.
    assert!(ensure_xla_image_context_capacity(dir.path(), 256, true).is_ok());
}

#[test]
fn a_graph_that_fits_the_worst_case_image_starts_without_pinning() {
    let dir = molmo2_checkpoint_dir();
    assert!(ensure_xla_image_context_capacity(dir.path(), 1834, false).is_ok());
    assert!(ensure_xla_image_context_capacity(dir.path(), 1833, false).is_err());
}

#[cfg(feature = "xla-backend")]
#[test]
fn the_capacity_variable_name_matches_the_xla_crate() {
    // The name is duplicated so this guard compiles without the xla crate; this
    // catches a rename on either side.
    assert_eq!(CONTEXT_CAPACITY_ENV, mlxcel_xla::CONTEXT_CAPACITY_ENV);
}

/// A LLaVA checkpoint's geometry. 336px images over 14px patches is the
/// llava-1.5 vision tower, and 384px is the llava-interleave one.
fn llava_checkpoint_dir(
    image_size: u32,
    patch_size: u32,
    explicit: Option<u32>,
) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let explicit = explicit
        .map(|count| format!(r#","mm_tokens_per_image":{count}"#))
        .unwrap_or_default();
    std::fs::write(
        dir.path().join("config.json"),
        format!(
            r#"{{"model_type":"llava","image_token_index":32000,"text_config":{{"model_type":"llama"}},"vision_config":{{"image_size":{image_size},"patch_size":{patch_size}}}{explicit}}}"#
        ),
    )
    .unwrap();
    dir
}

fn qwen2_vl_checkpoint_dir(patch_size: u32, merge_size: u32) -> tempfile::TempDir {
    qwen_vl_checkpoint_dir("qwen2_vl", patch_size, merge_size)
}

fn qwen2_5_vl_checkpoint_dir(patch_size: u32, merge_size: u32) -> tempfile::TempDir {
    qwen_vl_checkpoint_dir("qwen2_5_vl", patch_size, merge_size)
}

fn qwen_vl_checkpoint_dir(model_type: &str, patch_size: u32, merge_size: u32) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        format!(
            r#"{{"model_type":"{model_type}","vision_config":{{"patch_size":{patch_size},"spatial_merge_size":{merge_size}}}}}"#
        ),
    )
    .unwrap();
    dir
}

#[test]
fn llava_image_floor_matches_the_loader_expression() {
    // `load_llava_host_preprocessor` computes `(image_size / patch_size)^2`
    // unless the checkpoint states `mm_tokens_per_image`. These are the two
    // real geometries: llava-1.5 at 336/14 and llava-interleave at 384/14.
    let one_five = llava_checkpoint_dir(336, 14, None);
    assert_eq!(xla_image_context_floor(one_five.path()), Some(576));
    let interleave = llava_checkpoint_dir(384, 14, None);
    assert_eq!(xla_image_context_floor(interleave.path()), Some(729));

    // 384 / 14 truncates to 27, so the floor is 729 rather than the 753 an
    // exact division would suggest. The loader truncates the same way.
    assert_eq!(27usize * 27, 729);

    // An explicit count wins, because the loader prefers it too.
    let explicit = llava_checkpoint_dir(336, 14, Some(1024));
    assert_eq!(xla_image_context_floor(explicit.path()), Some(1024));
}

#[test]
fn qwen2_vl_image_floor_bounds_every_admissible_image() {
    // With the OpenXLA crate the IREE host preprocessor caps the resize at the
    // vision graph's largest patch bucket (issue #4192): 256 patches, 64
    // merged tokens. Without it the processor default bounds the count.
    #[cfg(feature = "xla-backend")]
    let (expected_floor, processor) = (
        64,
        crate::multimodal::xla_vision_capacity::cap_processor(
            crate::vision::processors::qwen2_vl::Qwen2VLProcessor::new(14, 2, 2),
            mlxcel_xla::QWEN2_VL_MAX_IMAGE_PATCHES,
        ),
    );
    #[cfg(not(feature = "xla-backend"))]
    let (expected_floor, processor) = (
        16384,
        crate::vision::processors::qwen2_vl::Qwen2VLProcessor::new(14, 2, 2),
    );
    for dir in [
        qwen2_vl_checkpoint_dir(14, 2),
        qwen2_5_vl_checkpoint_dir(14, 2),
    ] {
        let floor = xla_image_context_floor(dir.path()).expect("qwen_vl must derive a floor");
        assert_eq!(floor, expected_floor);
    }

    // Validation against the processor rather than against the same formula:
    // run the real `smart_resize` and token count over extreme shapes and
    // confirm none exceeds the floor. A floor that is too low reinstates the
    // late-admission failure the guard exists to prevent, so this is the
    // property that matters.
    let floor = expected_floor;
    let mut worst = 0usize;
    for (h, w) in [
        (224u32, 224u32),
        (768, 1024),
        (1512, 378),
        (378, 1512),
        (4000, 4000),
        (8000, 8000),
        (20000, 300),
        (300, 20000),
        (10000, 12000),
    ] {
        let image = DynamicImage::new_rgb8(w, h);
        let grids = processor.compute_grid_thw(std::slice::from_ref(&image));
        let (t, gh, gw) = grids[0];
        let tokens = (t as usize) * (gh as usize / 2) * (gw as usize / 2);
        assert!(
            tokens <= floor,
            "{h}x{w} expands to {tokens} tokens, above the derived floor {floor}"
        );
        worst = worst.max(tokens);
    }
    // The bound is tight, not merely safe: a square image at the pixel cap
    // reaches it exactly, so the floor is not an arbitrary overestimate.
    assert_eq!(worst, floor);
}

#[test]
fn the_new_families_report_no_floor_for_an_unreadable_config() {
    let empty = tempfile::tempdir().unwrap();
    assert_eq!(xla_image_context_floor(empty.path()), None);

    // A LLaVA config without the geometry keys must not fall back to a guess.
    let partial = tempfile::tempdir().unwrap();
    std::fs::write(
        partial.path().join("config.json"),
        r#"{"model_type":"llava","image_token_index":32000,"text_config":{"model_type":"llama"},"vision_config":{}}"#,
    )
    .unwrap();
    assert_eq!(xla_image_context_floor(partial.path()), None);

    // A zero patch size must report no floor rather than divide.
    let degenerate = qwen2_vl_checkpoint_dir(0, 2);
    assert_eq!(xla_image_context_floor(degenerate.path()), None);
    let degenerate_qwen25 = qwen2_5_vl_checkpoint_dir(0, 2);
    assert_eq!(xla_image_context_floor(degenerate_qwen25.path()), None);
}

#[test]
fn the_capacity_guard_covers_the_new_families_at_the_boundary() {
    let llava = llava_checkpoint_dir(336, 14, None);
    assert!(ensure_xla_image_context_capacity(llava.path(), 576, false).is_ok());
    assert!(ensure_xla_image_context_capacity(llava.path(), 575, false).is_err());
    assert!(ensure_xla_image_context_capacity(llava.path(), 575, true).is_ok());

    for qwen in [
        qwen2_vl_checkpoint_dir(14, 2),
        qwen2_5_vl_checkpoint_dir(14, 2),
    ] {
        // 16384 tokens at the processor default, 64 under the OpenXLA vision
        // capacity cap (issue #4192); the boundary is the derived floor either way.
        let floor = xla_image_context_floor(qwen.path()).expect("qwen_vl floor");
        assert!(ensure_xla_image_context_capacity(qwen.path(), floor, false).is_ok());
        assert!(ensure_xla_image_context_capacity(qwen.path(), floor - 1, false).is_err());
        assert!(ensure_xla_image_context_capacity(qwen.path(), floor - 1, true).is_ok());
    }
}

/// Close the loop on a real checkpoint instead of a synthetic config.
///
/// The other tests build the config themselves, so they can only prove the
/// derivation is self-consistent. This one reads a checkpoint from
/// `MLXCEL_FLOOR_MODEL`, derives the floor from its actual `config.json`, and
/// for Qwen2-VL runs the real processor over extreme shapes to confirm nothing
/// exceeds it. No weights are loaded, so it stays fast, but the geometry is the
/// checkpoint's own.
#[test]
#[ignore = "requires a real LLaVA or Qwen2-VL checkpoint in MLXCEL_FLOOR_MODEL"]
fn a_real_checkpoint_never_exceeds_its_derived_floor() {
    let Ok(path) = std::env::var("MLXCEL_FLOOR_MODEL") else {
        panic!("MLXCEL_FLOOR_MODEL is required");
    };
    let model = std::path::PathBuf::from(path);
    let floor = xla_image_context_floor(&model).expect("this checkpoint must derive a floor");
    let model_type = crate::models::get_model_type(&model).expect("model type");
    println!("{}: floor={floor} ({model_type:?})", model.display());

    match model_type {
        crate::models::ModelType::Qwen2VL => {
            let config: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(model.join("config.json")).unwrap())
                    .unwrap();
            let vision = &config["vision_config"];
            let patch = vision["patch_size"].as_u64().unwrap() as usize;
            let merge = vision["spatial_merge_size"].as_u64().unwrap() as usize;
            let temporal = vision["temporal_patch_size"].as_u64().unwrap_or(2) as usize;
            let processor =
                crate::vision::processors::qwen2_vl::Qwen2VLProcessor::new(patch, temporal, merge);
            // The OpenXLA host preprocessor resizes under its vision capacity cap
            // (issue #4192), and the floor is derived for that processor.
            #[cfg(feature = "xla-backend")]
            let processor = crate::multimodal::xla_vision_capacity::cap_processor(
                processor,
                mlxcel_xla::QWEN2_VL_MAX_IMAGE_PATCHES,
            );
            let mut worst = 0usize;
            for (h, w) in [
                (224u32, 224u32),
                (768, 1024),
                (4000, 4000),
                (8000, 8000),
                (20000, 300),
                (300, 20000),
            ] {
                let image = DynamicImage::new_rgb8(w, h);
                let grids = processor.compute_grid_thw(std::slice::from_ref(&image));
                let (t, gh, gw) = grids[0];
                let tokens = (t as usize) * (gh as usize / merge) * (gw as usize / merge);
                println!("  {h}x{w} -> {tokens} tokens");
                assert!(
                    tokens <= floor,
                    "{h}x{w} produced {tokens} above floor {floor}"
                );
                worst = worst.max(tokens);
            }
            println!("  worst={worst} floor={floor}");
        }
        crate::models::ModelType::LlavaVLM => {
            // LLaVA's block is a fixed count with no shape dependence, so the
            // check is that the floor equals what the loader would compute from
            // this checkpoint's own vision config.
            let config: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(model.join("config.json")).unwrap())
                    .unwrap();
            let expected = config
                .get("mm_tokens_per_image")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or_else(|| {
                    let vision = &config["vision_config"];
                    let side = vision["image_size"].as_u64().unwrap() as usize
                        / vision["patch_size"].as_u64().unwrap() as usize;
                    side * side
                });
            assert_eq!(floor, expected);
        }
        other => panic!("unexpected family for this test: {other:?}"),
    }
}
