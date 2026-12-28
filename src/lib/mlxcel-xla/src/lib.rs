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

//! OpenXLA / StableHLO compiler-family inference backend (issue #449, ADR 0004
//! Track B). Default-off: the root crate compiles this only under the
//! `xla-backend` feature, so Apple-Silicon and CUDA shipping builds never touch
//! it.
//!
//! This crate hosts [`XlaInferenceSession`], the engine that fills in the
//! engine-neutral [`InferenceSession`](mlxcel_core::session::InferenceSession)
//! contract for the StableHLO/MLIR compiler family. The validated route (issue
//! #449 Phase 0 to 2b) is: a model is authored once as a StableHLO graph (the
//! Rust emitter, issue #451, or the JAX reference), `iree-compile` lowers
//! `prefill` and a single-token `decode_step` to a vmfb, and the IREE runtime
//! executes them with weights resident and sampling (argmax) on-device, so a
//! step returns a token id rather than logits.
//!
//! # Milestone state
//!
//! Phase 3 M2 wires real execution behind the `iree` feature: [`prefill`] seeds
//! the KV cache through the bucketed prefill graph and [`decode_step`] advances
//! one token through the decode graph, both driven by the IREE runtime C API via
//! the [`iree`] module's FFI shim, with the model weights resident on the device
//! and the next-token argmax computed on-device. The drive loop
//! ([`XlaInferenceSession::generate_greedy`] /
//! [`generate_streaming_greedy`](XlaInferenceSession::generate_streaming_greedy))
//! sits on top of those object-safe primitives.
//!
//! Without the `iree` feature the crate is pure Rust (no native toolchain, no
//! IREE distribution needed, so CI builds `--features xla-backend` unchanged) and
//! `prefill` / `decode_step` return [`NOT_WIRED`]. Nothing in the default build
//! depends on this crate.
//!
//! [`prefill`]: InferenceSession::prefill
//! [`decode_step`]: InferenceSession::decode_step

use std::path::{Path, PathBuf};

use mlxcel_core::session::{InferenceSession, PreparedPrefill, SessionCapabilities};

// Owner-private locations for the compiled-artifact caches (#3248).
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod cache_dir;
mod checkpoint_root;
#[cfg(feature = "iree")]
mod checkpoint_shards;
// The tensor-shape check the loader runs before it widens anything (#4272).
// Pure Rust, so its tests run without an IREE distribution.
#[cfg(any(feature = "iree", test))]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod checkpoint_shapes;
mod context;
#[cfg(any(feature = "diagnostics", test))]
mod diagnostic_flags;
mod float;
mod gemma3n_audio_config;
mod gemma3n_audio_rows;
#[cfg(feature = "iree")]
mod gemma3n_audio_runtime;
mod gemma3n_audio_weights;
#[cfg(any(feature = "iree", test))]
#[allow(dead_code)]
mod numeric_dtype_contract;
#[cfg(feature = "micro-oracle")]
mod numeric_oracle;
#[cfg(feature = "micro-oracle")]
mod numeric_probe;
#[cfg(any(feature = "iree", test))]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod operator_numeric_contract;
// IREE compiler/runtime identity shared by the probes and production artifacts.
#[cfg(feature = "iree")]
mod iree_identity;
#[cfg(any(feature = "iree", test))]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod prepared;
mod prepared_deepstack;
mod prepared_gemma3;
mod prepared_gemma3n;
mod prepared_gemma3n_audio;
mod prepared_molmo;

#[cfg(any(feature = "iree", test))]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod aux_manifest;
#[cfg(feature = "iree")]
mod aux_smoke;
#[cfg(any(feature = "iree", test))]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod auxiliary;
#[cfg(feature = "iree")]
mod iree;
mod local_task;
#[cfg(any(feature = "iree", test))]
mod molmo2;
#[cfg(feature = "iree")]
mod molmo2_vision_runtime;
#[cfg(feature = "iree")]
mod molmo_vision_runtime;
// Plain shard file names from an untrusted safetensors index (#3338), shared by
// the loader and the emitter-side checkpoint cross-check.
#[cfg(any(feature = "iree", test))]
mod shard_path;
// HF text-config defaults and the tolerant `config.json` reader live in the
// backend-neutral spec crate (#4203); re-exported here so existing callers keep
// their `mlxcel_xla::` paths.
pub use mlxcel_model_spec::config_defaults::{
    apply_llava_text_config_defaults, is_llava_text_defaults_wrapper, llava_text_field_missing,
};
#[cfg(test)]
mod iree_compile_check;
// Judges a token divergence from a reference by its logit margin (#4248).
mod divergence;
pub use divergence::{
    DEFAULT_NEAR_TIE_MARGIN, Divergence, EXIT_NEEDS_ANALYSIS, NearTieRule, REPORTED_CANDIDATES,
    ReferenceStream, Verdict, follow_reference, gate_exit_code, judge_divergence, judge_stream,
    longest_decode_run, same_top_two, top_candidates, uninformative_reference,
};
// Starts `iree-compile` so it dies with this process and holds none of its
// descriptors, such as the `gpu-lock` flock (#4248).
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod tool_process;
// Qualified Qwen-VL vision capacities, readable without the IREE runtime (#4192).
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod vision_capacity;
pub use vision_capacity::{QWEN2_VL_MAX_IMAGE_PATCHES, QWEN3_VL_MAX_IMAGE_PATCHES};
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod native_qmv;
#[cfg(feature = "iree")]
mod phi4_audio;
#[cfg(feature = "iree")]
mod qwen2_vl_runtime;
#[cfg(feature = "iree")]
mod qwen3_vl_runtime;
#[cfg(all(test, feature = "iree"))]
mod qwen_vl_packed_weight_tests;
#[cfg(feature = "iree")]
mod ssm_model_check;
#[cfg(any(feature = "iree", test))]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod state_ffi;
// The spec, length checks and `.npy` codec are pure Rust and unit-tested
// without IREE; only `run_ssm_probe` needs the runtime.
#[cfg(any(feature = "iree", test))]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod ssm_probe;
// The gated delta-rule probe (issue #3352) follows the same split.
#[cfg(any(feature = "iree", test))]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod delta_probe;
#[cfg(any(feature = "iree", test))]
mod hyper_probe;
#[cfg(any(feature = "iree", test))]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod tuning;
#[cfg(feature = "iree")]
mod vision_runtime;
#[cfg(feature = "iree")]
mod youtu_vl_runtime;

#[cfg(feature = "micro-oracle")]
pub use numeric_oracle::{
    AlgorithmIdentity, ComparisonMode, ComparisonSummary, ExecutionTiming, FirstDivergence,
    NumericBackendIdentity, NumericOracleCase, NumericOracleClaim, NumericOracleReport,
    NumericTensor, TensorSummary, run_bounded_numeric_oracle,
};
#[cfg(feature = "micro-oracle")]
pub use numeric_probe::{
    ProductionProbeOperator, ProductionProbeSpec, SscpConvolutionGeometry, pack_affine_q4_lanes,
    production_probe_spec, run_core_operator_probes, run_dense_matmul_probe, run_production_probe,
};

// The continuous-batching engine (#449 M3 Stage 2b). Present under `iree` (real
// execution) and under `test` (so its backend-neutral Scheduler bookkeeping is
// unit-tested without the IREE runtime, which the crate's own tests cannot link).
// Absent from a plain `--features xla-backend` build, so CI is unaffected.
#[cfg(any(feature = "iree", test))]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod batch;

// Host-side token sampler (#449 M3 Stage 2d). Pure Rust; present under `iree` (the
// engine samples with it) and under `test` (unit-tested without the IREE runtime).
#[cfg(any(feature = "iree", test))]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod sampler;

// Safetensors weight-dtype widening (#449 M3 Stage 2d). Pure Rust bf16/f16 -> f32
// converters; present under `iree` (the loader widens weights with them) and under
// `test` (the f16 conversion is unit-tested without the IREE runtime).
#[cfg(any(feature = "iree", test))]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod weights;

// Load-time MXFP4 / NVFP4 dequantization beside the affine decoder in
// `weights` (issue #4193).
#[cfg(any(feature = "iree", test))]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod weights_block_float;

// Per-architecture checkpoint tensor naming (#449 M3 Stage 2d; generalized in
// #499). Pure Rust; present under `iree` (the loader orders weights with it) and
// under `test` (the naming schemes are unit-tested without the IREE runtime).
#[cfg(any(feature = "iree", test))]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
mod weight_names;

// Rust-native StableHLO emitter (#449 M3 Stage 2d, ported from the #451 spike).
// Pure Rust; present under `iree` (the engine emits its graphs from config.json at
// load) and under `test` (the byte-exact regression runs without the IREE
// runtime). A faithful port keeps some entry points the production path does not
// call (uniform-B batched emit, the hard-coded reference config), so dead_code is
// allowed module-wide.
#[cfg(any(feature = "iree", test))]
#[allow(dead_code)]
mod emitter;

// Reusable per-architecture validation harness (issue #496). Pure Rust; present
// under `iree` (so the harness is available to tooling) and under `test` (the
// byte-exact structural gate runs here). The engine never calls it, so dead_code
// is allowed under a non-test `iree` build, matching the sibling modules above.
#[cfg(any(feature = "iree", test))]
#[allow(dead_code)]
mod validation;

#[cfg(feature = "iree")]
pub use aux_smoke::{AuxiliaryAbiSmokeReport, run_auxiliary_abi_smoke};
#[cfg(feature = "iree")]
pub use batch::XlaBucketSet;
/// Test support only (issue #2790): production builds do not compile it.
#[cfg(all(
    feature = "iree",
    any(feature = "test-support", feature = "diagnostics")
))]
pub use batch::XlaPreparedPrefillLogits;
#[cfg(feature = "iree")]
pub use batch::{
    EngineEvent, FinishReason, XlaAdmissionError, XlaBatchEngine, XlaReferenceEngine,
    XlaTeacherForcedLogits,
};
#[cfg(feature = "diagnostics")]
pub use batch::{
    Gemma3nAllLayerDiagnosticRun, Gemma3nCanonicalDiagnosticRun, Gemma3nPrefixDecodeDiagnosticRun,
    LlavaReferenceDiagnosticEngine, LlavaReferenceDiagnosticRun, Qwen3VlDeepStackDiagnosticEngine,
    Qwen25VlLanguageDiagnosticEngine, YoutuVlReferenceDiagnosticEngine,
    run_gemma3n_all_layer_diagnostics, run_gemma3n_canonical_diagnostics,
    run_gemma3n_prefix_decode_diagnostic,
};
pub use context::{
    CONTEXT_BUCKETS_ENV, CONTEXT_CAPACITY_ENV, CONTEXT_CAPACITY_LADDER, ContextCapacityError,
    DEFAULT_CONTEXT_CAPACITY, DEFAULT_XLA_GENERATION_BUDGET, SERVER_TEXT_CONTEXT_CAPACITY,
    context_capacity_buckets_from_env, context_capacity_from_env, derive_context_buckets,
    resolve_context_capacity, validate_request_capacity,
};
#[cfg(feature = "iree")]
pub use delta_probe::{DeltaProbeInputs, DeltaProbeOutputs, DeltaProbeSpec, run_delta_probe};
#[cfg(feature = "diagnostics")]
pub use diagnostic_flags::{
    configure_diagnostic_local_task_threads, diagnostic_local_task_threads_are_configured,
};
#[cfg(feature = "diagnostics")]
pub use emitter::YOUTU_VL_DIAGNOSTIC_ABI_VERSION;
#[cfg(all(feature = "diagnostics", xla_iree_cuda))]
pub use emitter::{
    run_gemma3n_altup_correct_diagnostic_probe, run_gemma3n_altup_predict_diagnostic_probe,
    run_gemma3n_attention_diagnostic_probe, run_gemma3n_decode_attention_diagnostic_probe,
    run_gemma3n_dense_mlp_diagnostic_probe, run_gemma3n_initial_altup_diagnostic_probe,
    run_gemma3n_ple_diagnostic_probe, run_gemma3n_ple_injection_all_planes_diagnostic_probe,
    run_gemma3n_ple_injection_diagnostic_probe, run_gemma3n_post_attention_diagnostic_probe,
    run_gemma3n_qmv_diagnostic_probe, run_gemma3n_rms_diagnostic_probe,
    run_gemma3n_sdpa_vector_context_diagnostic_probe,
};
#[cfg(feature = "iree")]
pub use hyper_probe::run_hyper_probe;
/// Test support only (issue #2954): the single-sequence engine exposes the
/// prefill C entry with caller-supplied positions, so a device test can prove
/// the C boundary bounds values the public API never forwards.
#[cfg(feature = "test-support")]
pub use iree::IreeLlama;
/// Test support only (issue #2923): the ragged engine's raw bind/reset hooks
/// live behind `test-support`.
#[cfg(feature = "test-support")]
pub use iree::IreeRaggedLlama;
#[cfg(feature = "diagnostics")]
pub use iree::{DeepStackPrefillDiagnostics, PreparedPrefillDiagnostics};
/// Test support only (issue #2923): batch-KV allocation instrumentation.
#[cfg(feature = "test-support")]
pub use iree::{PoolProbe, batch_kv_allocation_counters, reset_batch_kv_allocation_counters};
/// Test support only (issue #3340): per-slot recurrent-state allocation
/// instrumentation.
#[cfg(feature = "test-support")]
pub use iree::{batch_state_allocation_counters, reset_batch_state_allocation_counters};
/// Test support only (issue #3028): decode-step scalar reuse instrumentation.
#[cfg(feature = "test-support")]
pub use iree::{decode_scalar_counters, reset_decode_scalar_counters};
#[cfg(feature = "iree")]
pub use ssm_model_check::{
    SsmDecodeSession, SsmModelCompileTimes, SsmModelPrefill, SsmModelSession, SsmModelState,
    compile_ssm_model_graphs,
};
#[cfg(feature = "iree")]
pub use ssm_probe::{
    SsmProbeInputs, SsmProbeOutputs, SsmProbeSpec, npy_f32_bytes, parse_npy_f32, run_ssm_probe,
};
/// Test support only (issue #3060): choose the single-sequence decode argument
/// ABI for engines loaded from this thread (`Some(true)` ABI-level scalars,
/// `Some(false)` the legacy buffer views, `None` the default scalar ABI). The
/// device gate compiles both variants and compares their token streams.
#[cfg(feature = "test-support")]
pub fn set_decode_scalar_abi_for_thread(enabled: Option<bool>) {
    emitter::set_decode_scalar_abi_for_thread(enabled);
}

/// Test support only (issue #4417): build prefills with `chunk` tokens per
/// chunk on this thread (`None` restores the default), so a fixture of a few
/// tokens crosses chunk edges.
#[cfg(feature = "test-support")]
pub fn set_prefill_chunk_for_thread(chunk: Option<usize>) {
    emitter::set_prefill_chunk_for_thread(chunk);
}

/// Test support only (issue #2961): resident-weight upload instrumentation.
#[cfg(feature = "test-support")]
pub use iree::{reset_weight_upload_counters, weight_upload_counters};
/// Test support only (issue #4574): a device open that fails late.
#[cfg(feature = "test-support")]
pub use local_task::open_device_failing_late;
pub use local_task::{
    LOCAL_TASK_WORKERS_ENV, is_local_task_device, local_task_workers_for, parse_local_task_workers,
};
#[cfg(all(
    feature = "iree",
    any(feature = "test-support", feature = "diagnostics")
))]
pub use local_task::{LocalTaskProbe, local_task_executor_probe};
#[cfg(feature = "diagnostics")]
pub use molmo_vision_runtime::{IreeMolmoVisionDiagnosticProjector, MolmoVisionDiagnostics};
#[cfg(feature = "iree")]
pub use molmo_vision_runtime::{IreeMolmoVisionProjector, MolmoVisionProjection};
#[cfg(any(feature = "iree", test))]
pub use molmo2::{
    Molmo2InputError, Molmo2SafePooling, add_projected_features as add_molmo2_projected_features,
};
#[cfg(feature = "diagnostics")]
pub use molmo2_vision_runtime::{
    IreeMolmo2VisionDiagnosticProjector, Molmo2VisionDiagnosticStage, Molmo2VisionDiagnostics,
};
#[cfg(feature = "iree")]
pub use molmo2_vision_runtime::{
    IreeMolmo2VisionProjector, Molmo2VisionInput, Molmo2VisionProjection,
};
#[cfg(feature = "iree")]
pub use phi4_audio::{
    PHI4MM_AUDIO_CHECKPOINT_REVISION, PHI4MM_AUDIO_FRAME_BUCKETS, Phi4AudioOutput,
    Phi4AudioProjectionMode, Phi4AudioRuntime, phi4_audio_bucket_for_frames,
};
#[cfg(feature = "iree")]
#[doc(hidden)]
pub use phi4_audio::{Phi4AudioCheckpoint, Phi4AudioDiagnosticRuntime, Phi4AudioDiagnostics};
pub use prepared_molmo::{
    MOLMO_V1_MERGE_MODE, MolmoEmbeddingDType, MolmoPreparedImage, MolmoSparseAddError,
    MolmoSparseAddPair, MolmoSparseAddPlan,
};
#[cfg(feature = "iree")]
pub use qwen2_vl_runtime::{
    IreeQwen2VlProjector, Qwen2VlVisionExecutionMetrics, Qwen2VlVisionProjection,
};
#[cfg(feature = "diagnostics")]
pub use qwen2_vl_runtime::{
    IreeQwen25VlDiagnosticProjector, Qwen25VlDiagnosticMutation, Qwen25VlVisionDiagnostics,
};
#[cfg(feature = "diagnostics")]
pub use qwen3_vl_runtime::Qwen3VlVisionDiagnostics;
#[cfg(feature = "iree")]
pub use qwen3_vl_runtime::{
    IreeQwen3VlProjector, Qwen3VlVisionExecutionMetrics, Qwen3VlVisionProjection,
};
#[cfg(feature = "diagnostics")]
pub use vision_runtime::{IreeVisionDiagnosticProjector, VisionDiagnosticProjection};
#[cfg(feature = "iree")]
pub use vision_runtime::{IreeVisionProjector, VisionExecutionMetrics, VisionProjection};
#[cfg(feature = "diagnostics")]
pub use youtu_vl_runtime::{
    IreeYoutuVlDiagnosticProjector, YoutuVlVisionDiagnosticProjection,
    YoutuVlVisionDiagnosticStageOutput,
};
#[cfg(feature = "iree")]
pub use youtu_vl_runtime::{
    IreeYoutuVlProjector, YoutuVlVisionExecutionMetrics, YoutuVlVisionProjection,
};
#[cfg(any(test, feature = "diagnostics"))]
#[must_use]
pub fn llava_diagnostic_device_memory_note(device: &str) -> &'static str {
    if device == "cuda" {
        "IREE CUDA reports N/A for dedicated memory on GB10 unified memory"
    } else {
        "the IREE C runtime integration exposes no portable device-allocation counter"
    }
}
#[cfg(feature = "diagnostics")]
/// Expose the MLX CPU affine dequantization semantics to diagnostics: the CPU
/// kernel rounds sequentially, `bf16(bf16(q * scale) + bias)`, and this
/// reproduces it exactly. Compare only against an MLX weight dequantized on
/// CPU; a GPU-executed `mx.dequantize` rounds once instead, so see
/// [`dequantize_affine_bf16_single_round_diagnostic`].
pub fn dequantize_gemma3n_affine_diagnostic(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: usize,
    in_packed: usize,
    bits: usize,
    group_size: usize,
) -> Result<Vec<f32>, String> {
    weights::dequantize_affine_bf16_sequential(
        packed, scales, biases, out, in_packed, bits, group_size,
    )
}

#[cfg(feature = "diagnostics")]
/// Expose the MLX GPU affine dequantization semantics to diagnostics: the GPU
/// `mx.dequantize` kernel computes `q * scale + bias` in f32 and rounds once to
/// BF16 (verified bit-exact on CUDA for the pinned Gemma3n E2B checkpoint and
/// synthetic wide-magnitude weights). A weight-carrier comparison against an
/// MLX weight dequantized on GPU must use this variant; the CPU-semantics
/// carrier fails by construction on about half of 4-bit values (issue #2808).
#[allow(clippy::too_many_arguments)]
pub fn dequantize_affine_bf16_single_round_diagnostic(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: usize,
    in_packed: usize,
    bits: usize,
    group_size: usize,
) -> Result<Vec<f32>, String> {
    weights::dequantize_affine_bf16_single_round(
        packed, scales, biases, out, in_packed, bits, group_size,
    )
}

/// Expose the exact host-side affine widening used by the Qwen3-VL IREE
/// checkpoint loader to diagnostics without making it part of the runtime API.
#[cfg(feature = "diagnostics")]
#[allow(clippy::too_many_arguments)]
pub fn dequantize_affine_f32_diagnostic(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: usize,
    in_packed: usize,
    bits: usize,
    group_size: usize,
    scales_bf16: bool,
) -> Result<Vec<f32>, String> {
    weights::dequantize_affine(
        packed,
        scales,
        biases,
        out,
        in_packed,
        bits,
        group_size,
        scales_bf16,
    )
}
#[cfg(feature = "diagnostics")]
pub use emitter::{Gemma3nDiagnosticLayout, Gemma3nDiagnosticSegment};
pub use gemma3n_audio_config::{
    GEMMA3N_AUDIO_FRAME_BUCKETS, GEMMA3N_AUDIO_GRAPH_ABI, GEMMA3N_AUDIO_MAX_CLIPS,
    GEMMA3N_AUDIO_MAX_FRAMES, GEMMA3N_AUDIO_MEL_BINS, GEMMA3N_AUDIO_MODALITY_FAMILY,
    GEMMA3N_AUDIO_SOFT_TOKENS, Gemma3nXlaAudioConfig,
};
pub use gemma3n_audio_rows::{Gemma3nAudioRowMapError, validate_gemma3n_audio_row_indices};
#[cfg(feature = "iree")]
pub use gemma3n_audio_runtime::{Gemma3nAudioGraphOutput, Gemma3nAudioIreeRuntime};
pub use gemma3n_audio_weights::{
    GEMMA3N_AUDIO_CHECKPOINT_TENSOR_COUNT, Gemma3nAudioCheckpointDType,
    Gemma3nAudioCheckpointError, Gemma3nAudioCheckpointTensorSpec, gemma3n_audio_checkpoint_specs,
    validate_gemma3n_audio_checkpoint,
};
pub use mlxcel_model_spec::config::parse_hf_config_json;
#[cfg(feature = "iree")]
pub use prepared::PreparedInputError;
pub use prepared_deepstack::{DeepStackFeatures, DeepStackInputError, DeepStackPreparedPrefill};
pub use prepared_gemma3::{
    GEMMA3_VLM_MASK_MODE, GEMMA3_VLM_MASKED_VALUE, GEMMA3_VLM_NEWLINE_WRAPPER_TOKEN_ID,
    GEMMA3_VLM_POST_SCALE_POLICY, GEMMA3_VLM_PREPARED_PREFILL_CONTRACT, Gemma3VlmPreparedError,
    prepare_gemma3_vlm_prefill,
};
pub use prepared_gemma3n::{Gemma3nDensePle, Gemma3nDensePleError, Gemma3nPreparedPrefill};
pub use prepared_gemma3n_audio::{
    Gemma3nAudioInput, Gemma3nAudioInputError, Gemma3nAudioPreparedPrefill,
    select_gemma3n_audio_frame_bucket,
};
#[cfg(feature = "iree")]
pub use sampler::SampleParams;

/// Error returned by the token-level primitives when the crate is built without
/// the `iree` feature (no IREE execution path compiled in).
pub const NOT_WIRED: &str = "the OpenXLA inference session was built without the `iree` feature; rebuild \
     mlxcel-xla with `--features iree` (and IREE_DIST pointing at an extracted iree \
     dist) to enable StableHLO / IREE execution of prefill / decode_step";

/// One `eos_token_id` field (a single int or a list) as token ids. Entries that
/// are not integers fitting an `i32` are skipped, like the eager loader's
/// `parse_eos_token_ids`.
fn eos_ids_of(value: Option<&serde_json::Value>) -> Vec<i32> {
    let to_id = |v: &serde_json::Value| v.as_i64().and_then(|n| i32::try_from(n).ok());
    match value {
        Some(n @ serde_json::Value::Number(_)) => to_id(n).into_iter().collect(),
        Some(serde_json::Value::Array(a)) => a.iter().filter_map(to_id).collect(),
        _ => Vec::new(),
    }
}

/// Resolve the EOS ids from the parsed `generation_config.json` and
/// `config.json` (either may be absent or malformed, passed as `None`).
///
/// Returns the order-preserving, de-duplicated union of `generation_config.json`
/// `eos_token_id`, `config.json` `eos_token_id`, and `config.json`
/// `text_config.eos_token_id` (vision-language checkpoints nest the language
/// model there). Union rather than first-wins, like the eager loader's
/// `read_eos_token_ids` (#2384): a generation config listing only one of the
/// model's stop ids must not hide the others. Empty when no source declares an
/// id. Checkpoints such as `qwen2.5-vl-3b-instruct-4bit` ship no
/// `generation_config.json`, so reading only that file let the XLA loop run past
/// EOS while the eager path stopped (#3292).
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
pub(crate) fn resolve_eos_ids(
    generation_config: Option<&serde_json::Value>,
    config: Option<&serde_json::Value>,
) -> Vec<i32> {
    let mut ids: Vec<i32> = Vec::new();
    for source in [
        generation_config.and_then(|v| v.get("eos_token_id")),
        config.and_then(|v| v.get("eos_token_id")),
        config.and_then(|v| v.get("text_config")?.get("eos_token_id")),
    ] {
        for id in eos_ids_of(source) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    ids
}

/// The EOS ids the model directory's `generation_config.json` and `config.json`
/// declare (see [`resolve_eos_ids`]). A missing or malformed file counts as
/// absent.
///
/// This is what a session stops on when its caller supplies nothing. The root
/// crate passes the eager loader's full stop set (which also resolves the
/// tokenizer's `eos_token`) through `set_eos_token_ids`, using these ids as the
/// declared set it merges into.
#[must_use]
pub fn config_eos_token_ids(model_path: &Path) -> Vec<i32> {
    let read_json = |name: &str| -> Option<serde_json::Value> {
        let s = std::fs::read_to_string(model_path.join(name)).ok()?;
        // Tolerant of HF's bare `Infinity` (Mamba2), which would otherwise
        // silently drop the config's EOS ids (issue #3339).
        parse_hf_config_json(&s).ok()
    };
    resolve_eos_ids(
        read_json("generation_config.json").as_ref(),
        read_json("config.json").as_ref(),
    )
}

/// Whether `config.json` text (`text`) describes a model whose OpenXLA graphs
/// thread recurrent state, i.e. `Config::has_recurrent_state()` (issue #3341).
///
/// The server keeps such a model out of every prefix-hash cache: a saved
/// token prefix cannot restore its recurrent state. A config the emitter does
/// not support is `Err`; the caller then falls back to its own family list.
#[cfg(any(feature = "iree", test))]
pub fn config_json_has_recurrent_state(text: &str) -> Result<bool, String> {
    // The answer does not depend on the checkpoint's tensor layout, so a config
    // that only `Config::from_json` can accept still gets one (issue #4252).
    emitter::Config::read_checked(text).map(|config| config.has_recurrent_state())
}

/// Read the model's EOS token ids (see [`config_eos_token_ids`]). Only
/// populated under `iree`, where the decode loop actually runs; otherwise empty
/// (execution errors out anyway).
#[cfg(feature = "iree")]
pub(crate) fn read_eos(model_path: &Path) -> Vec<i32> {
    config_eos_token_ids(model_path)
}

#[cfg(not(feature = "iree"))]
fn read_eos(_model_path: &Path) -> Vec<i32> {
    Vec::new()
}

/// Wall time of the two phases of a greedy run, split the way the OpenXLA
/// session executes them.
///
/// `prefill_ms` covers the KV seed the prompt prefix produces; `decode_ms`
/// covers the first decode step (which emits the first generated token) through
/// the last one. See [`XlaInferenceSession::generate_streaming_greedy_timed`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GreedyTiming {
    /// Wall time of the prompt-prefix prefill, in milliseconds.
    pub prefill_ms: f64,
    /// Wall time of the decode loop, in milliseconds, including the first
    /// generated token.
    pub decode_ms: f64,
}

/// The single-sequence OpenXLA inference session.
///
/// Owns its per-sequence KV state and runs generation token-in / token-out with
/// on-device sampling, the shape ADR 0004 reserves for a compiler-family backend.
/// Under the `iree` feature it holds the live IREE engine ([`iree::IreeLlama`])
/// and the running cache length; without it, it holds only the load inputs and
/// the token primitives report [`NOT_WIRED`].
pub struct XlaInferenceSession {
    model_path: PathBuf,
    num_layers: usize,
    context_capacity: usize,
    eos_token_ids: Vec<i32>,
    #[cfg(feature = "iree")]
    engine: iree::IreeLlama,
    #[cfg(feature = "iree")]
    device: String,
    #[cfg(feature = "iree")]
    cache_len: i32,
}

/// The default HAL device when `MLXCEL_XLA_DEVICE` is unset.
///
/// On Apple Silicon (macOS) the `xla-iree` runtime is built with the Metal
/// driver and Metal is the GPU, so default to `"metal"` (the dev/parity path,
/// faster than the CPU fallback). Elsewhere default to the portable multithreaded
/// CPU (`"local-task"`). CUDA is never auto-selected: it needs a cuda build and
/// device, so set `MLXCEL_XLA_DEVICE=cuda` explicitly. Override the default on any
/// platform with `MLXCEL_XLA_DEVICE`.
#[must_use]
pub fn default_device() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "metal"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "local-task"
    }
}

impl XlaInferenceSession {
    /// Prepare a session for a model directory.
    ///
    /// Under the `iree` feature this verifies the model architecture, compiles
    /// the bundled `prefill` / `decode_step` graphs, and uploads the weights as
    /// resident device buffers (on `MLXCEL_XLA_DEVICE`, default
    /// [`default_device`]: `"metal"` on Apple Silicon, `"local-task"` elsewhere).
    /// Without the feature it only records the inputs so the seam wiring stays
    /// exercisable.
    ///
    /// # Errors
    ///
    /// Returns an error if the session cannot be prepared: under `iree`, an
    /// unsupported model architecture, a missing IREE distribution, an
    /// `iree-compile` failure, or a weight-loading failure.
    pub fn load(model_path: &Path, num_layers: usize) -> Result<Self, String> {
        let context_capacity = context_capacity_from_env()?;
        Self::load_with_context_capacity(model_path, num_layers, context_capacity)
    }

    /// Prepare a session with an explicitly selected static context capacity.
    pub fn load_with_context_capacity(
        model_path: &Path,
        num_layers: usize,
        context_capacity: usize,
    ) -> Result<Self, String> {
        let context_capacity = context::validate_context_capacity_value(context_capacity)?;
        let eos_token_ids = read_eos(model_path);
        #[cfg(feature = "iree")]
        {
            let device =
                std::env::var("MLXCEL_XLA_DEVICE").unwrap_or_else(|_| default_device().to_string());
            let engine = iree::IreeLlama::load(model_path, &device, context_capacity)?;
            Ok(Self {
                model_path: model_path.to_path_buf(),
                num_layers,
                context_capacity,
                eos_token_ids,
                engine,
                device,
                cache_len: 0,
            })
        }
        #[cfg(not(feature = "iree"))]
        {
            Ok(Self {
                model_path: model_path.to_path_buf(),
                num_layers,
                context_capacity,
                eos_token_ids,
            })
        }
    }

    /// Layer count the session was loaded with.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// The model directory backing this session.
    #[must_use]
    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    /// Static sequence capacity compiled into this session's graph and KV cache.
    #[must_use]
    pub fn context_capacity(&self) -> usize {
        self.context_capacity
    }

    /// The model's EOS token ids, so the drive loop and the seam can stop on
    /// them. Read from the checkpoint at load ([`config_eos_token_ids`]) unless
    /// the caller replaced them with [`Self::set_eos_token_ids`].
    #[must_use]
    pub fn eos_token_ids(&self) -> &[i32] {
        &self.eos_token_ids
    }

    /// Replace the stop ids, so a caller that resolves EOS more completely than
    /// this crate can (the root crate also reads the tokenizer's `eos_token`)
    /// stops where the eager backend does.
    pub fn set_eos_token_ids(&mut self, ids: Vec<i32>) {
        self.eos_token_ids = ids;
    }

    /// Conditionally load the Gemma3n audio split artifacts against this exact
    /// verified #876 language bundle.
    #[cfg(feature = "iree")]
    pub fn load_gemma3n_audio(
        &self,
        frame_bucket: usize,
        clips: usize,
    ) -> Result<Gemma3nAudioIreeRuntime, String> {
        Gemma3nAudioIreeRuntime::load(
            &self.model_path,
            &self.device,
            self.context_capacity,
            frame_bucket,
            clips,
            self.engine.compatibility_fingerprint(),
        )
    }

    /// Self-contained greedy generation over the object-safe contract.
    ///
    /// Seeds KV with the prompt prefix, then advances one token per step until an
    /// EOS id or the token budget. This is the drive-path the control plane uses
    /// for a backend whose session owns its KV and samples on-device, so it does
    /// not thread an MLX model. Sampling is greedy (argmax inside `decode_step`).
    ///
    /// # Errors
    ///
    /// Propagates the `prefill` / `decode_step` error, or errors on an empty
    /// prompt.
    pub fn generate_greedy(
        &mut self,
        prompt_tokens: &[i32],
        max_new_tokens: usize,
        eos_token_ids: &[i32],
    ) -> Result<Vec<i32>, String> {
        self.generate_streaming_greedy(prompt_tokens, max_new_tokens, eos_token_ids, |_| true)
    }

    /// Self-contained greedy generation with a per-token callback.
    ///
    /// Invokes `on_token` with each newly generated token; returning `false`
    /// stops generation (the token that triggered the stop is still included).
    ///
    /// # Errors
    ///
    /// Propagates the `prefill` / `decode_step` error, or errors on an empty
    /// prompt.
    pub fn generate_streaming_greedy<F: FnMut(i32) -> bool>(
        &mut self,
        prompt_tokens: &[i32],
        max_new_tokens: usize,
        eos_token_ids: &[i32],
        on_token: F,
    ) -> Result<Vec<i32>, String> {
        self.generate_streaming_greedy_timed(prompt_tokens, max_new_tokens, eos_token_ids, on_token)
            .map(|(tokens, _)| tokens)
    }

    /// [`Self::generate_streaming_greedy`], also returning the wall time of
    /// each phase.
    ///
    /// The prefill window covers the KV seed (all prompt tokens but the last);
    /// the decode window starts at the first `decode_step` and therefore
    /// contains every generated token, including the first. That is the
    /// opposite split from the MLX `DirectEngine`, whose first token comes out
    /// of prefill; reporters must count all generated tokens over the decode
    /// window here, not `generated_tokens - 1`.
    ///
    /// # Errors
    ///
    /// Same conditions as [`Self::generate_streaming_greedy`].
    pub fn generate_streaming_greedy_timed<F: FnMut(i32) -> bool>(
        &mut self,
        prompt_tokens: &[i32],
        max_new_tokens: usize,
        eos_token_ids: &[i32],
        on_token: F,
    ) -> Result<(Vec<i32>, GreedyTiming), String> {
        self.begin_request();
        if prompt_tokens.is_empty() {
            return Err("XLA generation requires a non-empty prompt".to_string());
        }
        validate_request_capacity(prompt_tokens.len(), max_new_tokens, self.context_capacity)
            .map_err(|err| err.to_string())?;
        // Seed KV with all but the last prompt token; the last token is the first
        // input to decode_step, which returns the first generated token. This
        // keeps decode_step's "given the previously emitted token" contract exact
        // and avoids double-counting the last prompt token in the cache.
        let split = prompt_tokens.len() - 1;
        let prefill_started = std::time::Instant::now();
        self.prefill(&prompt_tokens[..split])?;
        let prefill_ms = prefill_started.elapsed().as_secs_f64() * 1000.0;
        if max_new_tokens == 0 {
            return Ok((
                Vec::new(),
                GreedyTiming {
                    prefill_ms,
                    decode_ms: 0.0,
                },
            ));
        }
        let decode_started = std::time::Instant::now();
        let tokens = self
            .decode_step(prompt_tokens[split])
            .and_then(|first| self.drive_greedy(first, max_new_tokens, eos_token_ids, on_token));
        let decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
        self.release_unused_memory();
        let tokens = tokens?;
        Ok((
            tokens,
            GreedyTiming {
                prefill_ms,
                decode_ms,
            },
        ))
    }

    /// Start a new request: drop the previous request's recurrent state before
    /// any validation can refuse this one, so a `decode_step` after a refused
    /// request cannot continue the earlier sequence (issue #3339). A no-op for a
    /// model without recurrent state.
    fn begin_request(&mut self) {
        #[cfg(feature = "iree")]
        self.engine.invalidate_sequence_state();
    }

    /// Advance greedy decode from `first` (a prefill's argmax) and collect the
    /// generated tokens.
    ///
    /// Applies the shared terminating-token contract: the EOS id that ends the
    /// sequence is a control token, so it is neither collected nor handed to
    /// `on_token`. This mirrors the eager `BatchScheduler`, which drops the EOS
    /// id before it reaches `generated_tokens` or the incremental detokenizer;
    /// without it the CLI renders `White<|im_end|>` where eager renders `White`,
    /// and reports one generated token too many (issue #963). A token that ends
    /// generation by reaching `max_new_tokens` is real output and is collected.
    ///
    /// Every collected token is handed to `on_token` exactly once, including the
    /// one that exhausts `max_new_tokens`, so a streaming consumer never loses the
    /// final piece. `on_token` returning `false` stops generation with that token
    /// still collected. The order of the two break conditions matters: testing the
    /// budget first would short-circuit past the callback for the last token.
    ///
    /// `max_new_tokens` is assumed non-zero; callers return early on zero before
    /// spending a prefill.
    fn drive_greedy<F: FnMut(i32) -> bool>(
        &mut self,
        first: i32,
        max_new_tokens: usize,
        eos_token_ids: &[i32],
        on_token: F,
    ) -> Result<Vec<i32>, String> {
        drive_greedy_loop(first, max_new_tokens, eos_token_ids, on_token, |token| {
            self.decode_step(token)
        })
    }

    /// Give the device memory a finished request left in the pool back
    /// (issue #4469).
    fn release_unused_memory(&mut self) {
        #[cfg(feature = "iree")]
        self.engine.release_unused_memory();
    }

    /// Seed KV from a complete token prompt and return the prefill argmax.
    ///
    /// This mirrors the batched slot-seed convention and is distinct from the
    /// prefix-prefill-plus-decode generation loop.
    pub fn prefill_first_token(&mut self, prompt_tokens: &[i32]) -> Result<i32, String> {
        self.begin_request();
        if prompt_tokens.is_empty() {
            return Err("prefill_first_token requires a non-empty prompt".to_string());
        }
        if prompt_tokens.len() > self.context_capacity {
            return Err(format!(
                "prefill length {} exceeds context_capacity={}",
                prompt_tokens.len(),
                self.context_capacity
            ));
        }
        #[cfg(feature = "iree")]
        {
            let first = self.engine.prefill_first(prompt_tokens)?;
            self.cache_len = i32::try_from(prompt_tokens.len())
                .map_err(|_| "prefill length does not fit i32".to_string())?;
            Ok(first)
        }
        #[cfg(not(feature = "iree"))]
        {
            Err(NOT_WIRED.to_string())
        }
    }

    /// Greedy generation seeded by an owned prepared-embeddings payload.
    pub fn generate_prepared_greedy(
        &mut self,
        prepared: &PreparedPrefill,
        max_new_tokens: usize,
        eos_token_ids: &[i32],
    ) -> Result<Vec<i32>, String> {
        self.generate_prepared_streaming_greedy(prepared, max_new_tokens, eos_token_ids, |_| true)
    }

    /// Seed a Gemma3n session through its distinct embeddings-plus-dense-PLE
    /// entry and return the first generated token.
    pub fn prefill_gemma3n_prepared(
        &mut self,
        request: &Gemma3nPreparedPrefill,
    ) -> Result<i32, String> {
        #[cfg(feature = "iree")]
        {
            let first = self.engine.prefill_gemma3n_prepared_first(request)?;
            self.cache_len = i32::try_from(request.prepared().sequence_len)
                .map_err(|_| "prepared sequence length does not fit i32".to_string())?;
            Ok(first)
        }
        #[cfg(not(feature = "iree"))]
        {
            let _ = request;
            Err(NOT_WIRED.to_string())
        }
    }

    /// Seed a session through the distinct sparse DeepStack embeddings entry.
    pub fn prefill_deepstack_prepared(
        &mut self,
        request: &DeepStackPreparedPrefill,
    ) -> Result<i32, String> {
        #[cfg(feature = "iree")]
        {
            let first = self.engine.prefill_deepstack_prepared_first(request)?;
            self.cache_len = i32::try_from(request.prepared().sequence_len)
                .map_err(|_| "prepared sequence length does not fit i32".to_string())?;
            Ok(first)
        }
        #[cfg(not(feature = "iree"))]
        {
            let _ = request;
            Err(NOT_WIRED.to_string())
        }
    }

    /// Greedy generation seeded by compact prefill-only DeepStack additions.
    pub fn generate_deepstack_prepared_greedy(
        &mut self,
        request: &DeepStackPreparedPrefill,
        max_new_tokens: usize,
        eos_token_ids: &[i32],
    ) -> Result<Vec<i32>, String> {
        self.begin_request();
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        validate_request_capacity(
            request.prepared().sequence_len,
            max_new_tokens,
            self.context_capacity,
        )
        .map_err(|error| error.to_string())?;
        let first = self.prefill_deepstack_prepared(request)?;
        let tokens = self.drive_greedy(first, max_new_tokens, eos_token_ids, |_| true);
        self.release_unused_memory();
        tokens
    }

    /// Greedy generation seeded by Gemma3n post-scale embeddings and dense PLE.
    pub fn generate_gemma3n_prepared_greedy(
        &mut self,
        request: &Gemma3nPreparedPrefill,
        max_new_tokens: usize,
        eos_token_ids: &[i32],
    ) -> Result<Vec<i32>, String> {
        self.begin_request();
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        validate_request_capacity(
            request.prepared().sequence_len,
            max_new_tokens,
            self.context_capacity,
        )
        .map_err(|error| error.to_string())?;
        let first = self.prefill_gemma3n_prepared(request)?;
        let tokens = self.drive_greedy(first, max_new_tokens, eos_token_ids, |_| true);
        self.release_unused_memory();
        tokens
    }

    /// Streaming greedy generation from prepared embeddings. The embeddings
    /// entry seeds all `sequence_len` positions and returns the first generated
    /// token, so decode starts at the expanded length without replaying a
    /// placeholder or logical token.
    pub fn generate_prepared_streaming_greedy<F: FnMut(i32) -> bool>(
        &mut self,
        prepared: &PreparedPrefill,
        max_new_tokens: usize,
        eos_token_ids: &[i32],
        on_token: F,
    ) -> Result<Vec<i32>, String> {
        self.begin_request();
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        validate_request_capacity(prepared.sequence_len, max_new_tokens, self.context_capacity)
            .map_err(|error| error.to_string())?;
        let first = self.prefill_prepared(prepared)?;
        let tokens = self.drive_greedy(first, max_new_tokens, eos_token_ids, on_token);
        self.release_unused_memory();
        tokens
    }
}

impl InferenceSession for XlaInferenceSession {
    fn capabilities(&self) -> SessionCapabilities {
        #[cfg(feature = "iree")]
        {
            SessionCapabilities::single_sequence().with_multimodal()
        }
        #[cfg(not(feature = "iree"))]
        {
            SessionCapabilities::single_sequence()
        }
    }

    #[cfg(feature = "iree")]
    fn prefill(&mut self, token_ids: &[i32]) -> Result<(), String> {
        self.begin_request();
        if token_ids.len() > self.context_capacity {
            return Err(format!(
                "prefill length {} exceeds context_capacity={}",
                token_ids.len(),
                self.context_capacity
            ));
        }
        self.engine.prefill_seed(token_ids)?;
        self.cache_len = token_ids.len() as i32;
        Ok(())
    }

    #[cfg(not(feature = "iree"))]
    fn prefill(&mut self, _token_ids: &[i32]) -> Result<(), String> {
        Err(NOT_WIRED.to_string())
    }

    #[cfg(feature = "iree")]
    fn prefill_prepared(&mut self, prepared: &PreparedPrefill) -> Result<i32, String> {
        let first = self.engine.prefill_prepared_first(prepared)?;
        self.cache_len = i32::try_from(prepared.sequence_len)
            .map_err(|_| "prepared sequence length does not fit i32".to_string())?;
        Ok(first)
    }

    #[cfg(not(feature = "iree"))]
    fn prefill_prepared(&mut self, _prepared: &PreparedPrefill) -> Result<i32, String> {
        Err(NOT_WIRED.to_string())
    }

    #[cfg(feature = "iree")]
    fn decode_step(&mut self, token: i32) -> Result<i32, String> {
        if self.cache_len < 0 || self.cache_len as usize >= self.context_capacity {
            return Err(format!(
                "decode position {} is outside context_capacity={}",
                self.cache_len, self.context_capacity
            ));
        }
        let next = self.engine.decode(token, self.cache_len)?;
        self.cache_len += 1;
        Ok(next)
    }

    #[cfg(not(feature = "iree"))]
    fn decode_step(&mut self, _token: i32) -> Result<i32, String> {
        Err(NOT_WIRED.to_string())
    }
}

/// The greedy drive loop shared by every single-sequence generator, with `decode`
/// standing in for `decode_step`.
///
/// Split out from [`XlaInferenceSession::drive_greedy`] so the terminating-token
/// contract of issue #963 is unit-testable without an IREE device.
fn drive_greedy_loop<F, D>(
    first: i32,
    max_new_tokens: usize,
    eos_token_ids: &[i32],
    mut on_token: F,
    mut decode: D,
) -> Result<Vec<i32>, String>
where
    F: FnMut(i32) -> bool,
    D: FnMut(i32) -> Result<i32, String>,
{
    let mut out = Vec::with_capacity(max_new_tokens);
    let mut current = first;
    while !eos_token_ids.contains(&current) {
        out.push(current);
        if !on_token(current) || out.len() >= max_new_tokens {
            break;
        }
        current = decode(current)?;
    }
    Ok(out)
}

// These scaffold tests cover the without-`iree` behavior (load records inputs;
// the token primitives report NOT_WIRED). Under `--features iree`, `load`
// constructs a real engine from a real model directory, so the fake-path fixture
// does not apply; that path is validated by the end-to-end CLI run on GB10.
#[cfg(all(test, not(feature = "iree")))]
mod tests {
    use super::*;
    use mlxcel_core::session::{
        OwnedTensor, PreparedAttentionBias, PreparedPositions, PreparedTensorDType,
    };

    fn session() -> XlaInferenceSession {
        XlaInferenceSession::load(Path::new("/tmp/xla-model"), 16).unwrap()
    }

    fn prepared() -> PreparedPrefill {
        PreparedPrefill::new(
            vec![1],
            OwnedTensor::new(vec![0; 4], PreparedTensorDType::Float32, vec![1, 1, 1]).unwrap(),
            PreparedPositions::Sequential {
                start: 0,
                length: 1,
            },
            PreparedAttentionBias {
                tensor: OwnedTensor::new(
                    vec![0; 4],
                    PreparedTensorDType::Float32,
                    vec![1, 1, 1, 1],
                )
                .unwrap(),
                causal: true,
            },
            Vec::new(),
        )
        .unwrap()
    }

    #[test]
    fn capabilities_are_single_sequence() {
        let c = session().capabilities();
        assert!(!c.batched_serving);
        assert!(!c.paged_kv);
        assert!(!c.speculative_decode);
        assert!(!c.multimodal);
    }

    #[test]
    fn load_records_inputs() {
        let s = session();
        assert_eq!(s.num_layers(), 16);
        assert_eq!(s.model_path(), Path::new("/tmp/xla-model"));
        assert_eq!(s.context_capacity(), DEFAULT_CONTEXT_CAPACITY);
    }

    #[test]
    fn explicit_context_capacity_is_recorded_and_validated() {
        let s =
            XlaInferenceSession::load_with_context_capacity(Path::new("/tmp/xla-model"), 16, 1024)
                .unwrap();
        assert_eq!(s.context_capacity(), 1024);
        assert!(
            XlaInferenceSession::load_with_context_capacity(Path::new("/tmp/xla-model"), 16, 0,)
                .is_err()
        );
    }

    #[test]
    fn token_primitives_report_not_wired() {
        let mut s = session();
        assert_eq!(s.prefill(&[1, 2, 3]).unwrap_err(), NOT_WIRED);
        assert_eq!(s.prefill_prepared(&prepared()).unwrap_err(), NOT_WIRED);
        assert_eq!(s.decode_step(1).unwrap_err(), NOT_WIRED);
    }

    #[test]
    fn greedy_surfaces_the_stub_error_not_a_panic() {
        let mut s = session();
        assert_eq!(
            s.generate_greedy(&[1, 2, 3], 8, &[2]).unwrap_err(),
            NOT_WIRED
        );
        assert_eq!(
            s.generate_prepared_greedy(&prepared(), 8, &[2])
                .unwrap_err(),
            NOT_WIRED
        );
    }

    #[test]
    fn greedy_rejects_context_overflow_before_the_unwired_backend() {
        let mut s =
            XlaInferenceSession::load_with_context_capacity(Path::new("/tmp/xla-model"), 16, 8)
                .unwrap();
        let err = s.generate_greedy(&[1, 2, 3, 4, 5], 4, &[2]).unwrap_err();
        assert!(err.contains("effective_prompt_len=5"));
        assert!(err.contains("max_new_tokens=4"));
        assert!(err.contains("context_capacity=8"));
    }

    #[test]
    fn empty_prompt_is_rejected() {
        let mut s = session();
        assert!(s.generate_greedy(&[], 8, &[2]).is_err());
    }

    #[test]
    fn default_device_is_metal_on_apple_silicon_else_cpu() {
        let d = default_device();
        #[cfg(target_os = "macos")]
        assert_eq!(d, "metal");
        #[cfg(not(target_os = "macos"))]
        assert_eq!(d, "local-task");
    }

    #[test]
    fn llava_diagnostics_share_the_production_embeddings_prefill() {
        let c = include_str!("../csrc/xla_iree.c");
        let diagnostic = c
            .split("int xla_llama_prefill_embeddings_slot_diagnostics(")
            .nth(1)
            .expect("diagnostic C ABI")
            .split("int xla_llama_prefill_embeddings_ple(")
            .next()
            .expect("bounded diagnostic C ABI");
        assert!(diagnostic.contains("xla_llama_prefill_embeddings_impl("));
        assert!(!diagnostic.contains("iree_runtime_call_invoke"));

        let rust = include_str!("iree.rs");
        let ffi = rust
            .split("fn xla_llama_prefill_embeddings_slot_diagnostics(")
            .next()
            .expect("diagnostic Rust FFI");
        assert!(
            ffi.lines()
                .rev()
                .take(2)
                .any(|line| line.contains("cfg(feature = \"diagnostics\")")),
            "the diagnostic ABI must remain feature-gated"
        );
    }

    #[test]
    fn llava_device_memory_note_does_not_label_cpu_as_cuda() {
        assert!(super::llava_diagnostic_device_memory_note("cuda").contains("GB10"));
        assert!(!super::llava_diagnostic_device_memory_note("local-sync").contains("CUDA"));
        assert!(!super::llava_diagnostic_device_memory_note("local-task").contains("GB10"));
    }
}

// The terminating-token contract (issue #963) is device-independent, so these run
// under both the plain and the `iree` build.
#[cfg(test)]
mod greedy_contract_tests {
    use super::drive_greedy_loop;

    /// Drive the loop over a scripted token stream, returning what was collected
    /// and, separately, what the streaming callback actually saw.
    fn drive(
        first: i32,
        max_new_tokens: usize,
        eos: &[i32],
        script: &[i32],
    ) -> (Vec<i32>, Vec<i32>) {
        let mut streamed = Vec::new();
        let mut next = script.iter().copied();
        let out = drive_greedy_loop(
            first,
            max_new_tokens,
            eos,
            |token| {
                streamed.push(token);
                true
            },
            |_| next.next().ok_or_else(|| "script exhausted".to_string()),
        )
        .expect("scripted drive");
        (out, streamed)
    }

    #[test]
    fn withholds_the_terminating_eos_and_never_streams_it() {
        // 7, 8, then EOS: the EOS id ends the sequence without being collected or
        // streamed, so the result is comparable with an eager MLX sequence.
        let (out, streamed) = drive(7, 8, &[42], &[8, 42]);
        assert_eq!(out, vec![7, 8]);
        assert_eq!(streamed, vec![7, 8]);
    }

    #[test]
    fn returns_nothing_when_the_prefill_token_is_eos() {
        let (out, streamed) = drive(42, 8, &[42], &[]);
        assert!(out.is_empty());
        assert!(streamed.is_empty());
    }

    #[test]
    fn streams_the_token_that_exhausts_the_budget() {
        // Regression guard: testing the budget before invoking the callback would
        // short-circuit past it and silently drop the last streamed piece.
        let (out, streamed) = drive(7, 3, &[42], &[8, 9]);
        assert_eq!(out, vec![7, 8, 9]);
        assert_eq!(streamed, vec![7, 8, 9], "the final token must still stream");
    }

    #[test]
    fn a_false_callback_stops_generation_keeping_that_token() {
        let mut seen = Vec::new();
        let mut next = [8, 9].iter().copied();
        let out = drive_greedy_loop(
            7,
            8,
            &[42],
            |token| {
                seen.push(token);
                token != 8
            },
            |_| next.next().ok_or_else(|| "script exhausted".to_string()),
        )
        .expect("scripted drive");
        assert_eq!(out, vec![7, 8]);
        assert_eq!(seen, vec![7, 8]);
    }
}

// EOS resolution (issue #3292) is pure JSON logic, so it runs without `iree`.
#[cfg(test)]
mod eos_resolution_tests {
    use super::{config_eos_token_ids, resolve_eos_ids};
    use serde_json::{Value, json};

    fn resolve(generation: Option<Value>, config: Option<Value>) -> Vec<i32> {
        resolve_eos_ids(generation.as_ref(), config.as_ref())
    }

    #[test]
    fn generation_config_ids_come_first_then_config_json_ids() {
        let got = resolve(
            Some(json!({"eos_token_id": [1, 2]})),
            Some(json!({"eos_token_id": 9, "text_config": {"eos_token_id": 8}})),
        );
        assert_eq!(got, vec![1, 2, 9, 8]);
    }

    #[test]
    fn generation_config_without_eos_falls_back_to_config_json() {
        let got = resolve(
            Some(json!({"do_sample": false})),
            Some(json!({"eos_token_id": 151645})),
        );
        assert_eq!(got, vec![151645]);
    }

    #[test]
    fn config_json_alone_accepts_int_and_list() {
        assert_eq!(resolve(None, Some(json!({"eos_token_id": 7}))), vec![7]);
        assert_eq!(
            resolve(None, Some(json!({"eos_token_id": [7, 8]}))),
            vec![7, 8]
        );
    }

    #[test]
    fn text_config_is_used_when_top_level_has_none() {
        let got = resolve(None, Some(json!({"text_config": {"eos_token_id": [3, 4]}})));
        assert_eq!(got, vec![3, 4]);
    }

    #[test]
    fn repeated_ids_across_sources_are_kept_once() {
        let got = resolve(
            Some(json!({"eos_token_id": [5, 6]})),
            Some(json!({"eos_token_id": [6, 5], "text_config": {"eos_token_id": 5}})),
        );
        assert_eq!(got, vec![5, 6]);
    }

    #[test]
    fn neither_file_configures_no_eos() {
        assert!(resolve(None, None).is_empty());
        assert!(resolve(Some(json!({})), Some(json!({"text_config": {}}))).is_empty());
    }

    #[test]
    fn out_of_range_and_non_integer_entries_are_skipped() {
        let got = resolve(
            None,
            Some(json!({"eos_token_id": [1, "x", 4294967296i64, 2]})),
        );
        assert_eq!(got, vec![1, 2]);
    }

    #[test]
    fn model_directory_reader_treats_missing_or_malformed_files_as_absent() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert!(config_eos_token_ids(dir.path()).is_empty());
        std::fs::write(dir.path().join("generation_config.json"), "{ not json")
            .expect("write generation config");
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"eos_token_id": 151645, "text_config": {"eos_token_id": 151643}}"#,
        )
        .expect("write config");
        assert_eq!(config_eos_token_ids(dir.path()), vec![151645, 151643]);
    }
}
