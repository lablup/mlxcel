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

//! mlxcel - High-performance LLM inference on Apple Silicon
//!
//! This crate provides efficient inference for Large Language Models using
//! direct MLX C++ bindings via mlxcel-core.

pub mod audio;
pub mod backend;
pub mod cli;
pub mod decision;
pub mod diffusion;
pub mod distributed;
pub mod downloader;
pub mod embeddings;
pub mod execution;
pub mod http_tls;
pub mod imagegen;
pub mod lang_bias;
pub mod lora;
pub mod models;
pub mod multimodal;
pub mod musicgen;
pub mod precision_quality;
pub mod precision_startup;
pub mod reasoning_display;
pub mod rerank;
pub mod server;
pub(crate) mod sha256_hex;
#[cfg(feature = "surgery")]
pub mod surgery;
pub mod token_classification;
pub mod tokenizer;
pub mod vision;

mod loaded_model;
mod loaded_model_capabilities;
mod loading;
mod model_metadata;

// Fail-fast wrapper shared by every core inference worker thread (issue #375).
// `pub(crate)` so both `server::model_provider::model_worker` and
// `distributed::pipeline::remote_service` can name it.
pub(crate) mod worker_failfast;

// Crate-wide helpers for `#[cfg(test)]` paths. Provides the single shared
// `ENV_LOCK` that every env-mutating test in this crate must acquire; see `test_support::env_lock` for the rationale. `pub(crate)` so
// that test modules at any depth (e.g. `crate::server::cli_input::tests`)
// can name it as `crate::test_support::env_lock`.
#[cfg(test)]
pub(crate) mod test_support;

#[cfg(test)]
#[path = "model_metadata_tests.rs"]
mod model_metadata_tests;

#[cfg(test)]
#[allow(deprecated)]
#[path = "lang_analyzer_tests.rs"]
mod lang_analyzer_tests;

#[cfg(test)]
#[path = "sampling_observability_tests.rs"]
mod sampling_observability_tests;

// Re-export mlxcel-core generate module
pub use execution::kv_cache_advisor;
pub use execution::memory_estimate;
pub use execution::quant_advisor;
pub use execution::runtime::{
    GpuArchMismatch, RuntimeDevice, RuntimeSetup, initialize_runtime, initialize_runtime_checked,
};
pub use execution::sampling;
pub use mlxcel_core::generate;
pub use mlxcel_core::generate::{GenerationStats, LanguageModel, SamplingConfig};
pub use mlxcel_core::speculative::prompt_lookup::{
    DraftPolicy, PromptLookupConfig, prompt_lookup_unsupported_reason, supports_prompt_lookup,
};
pub use mlxcel_core::speculative::prompt_lookup_drafter::PromptLookupDrafter;
#[cfg(feature = "xla-iree")]
pub use multimodal::host_preprocessor::Gemma3IreeHostPreprocessor;
#[cfg(feature = "xla-diagnostics")]
pub use multimodal::host_preprocessor::LlavaHostReferenceCapture;
pub use multimodal::host_preprocessor::{
    CONTEXT_CAPACITY_ENV, FakeHostMultimodalPreprocessor, HostMultimodalPreprocessor,
    HostPreprocessorError, LlavaHostPreprocessor, XlaVisionBackend,
    ensure_xla_image_context_capacity, load_xla_image_preprocessor, xla_image_context_floor,
    xla_image_surviving_bucket_warning,
};
#[cfg(feature = "xla-iree")]
pub use multimodal::host_preprocessor::{LlavaIreeHostPreprocessor, YoutuVlIreeHostPreprocessor};
#[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
pub use multimodal::host_preprocessor::{
    Qwen2VlIreeHostPreprocessor, Qwen3VlIreeHostPreprocessor, Qwen3VlIreeVisionCapture,
    QwenVlProcessorCapture,
};
#[cfg(feature = "xla-backend")]
pub use multimodal::xla_image_prefill::{
    PreparedImagePrefill, prepare_image_prefill, xla_request_positions,
};
pub use multimodal::{
    falcon_ocr_prompt, internvl_prompt, kimi_vl_prompt, locateanything_prompt, minicpmo_prompt,
    moondream2_prompt, moondream3_prompt, phi3v_prompt, phi4_siglip_prompt, phi4mm_prompt,
    pixtral_prompt, qwen_vl, smolvlm_prompt, video, vlm_prompt, vlm_runtime, youtu_vl_prompt,
};

// Re-export the compute-backend seam (issue #338, reframed to a session engine
// in issue #448 / ADR 0004). Control-plane callers in both the library and the
// `mlxcel` / `mlxcel-server` binaries reach model loading through
// `select_backend()` so the forward-execution engine is chosen at one boundary.
// The CLI generation path obtains a single-sequence `Session` from the backend;
// the server batched path keeps using `load_model`. Under default features both
// fold to the single MLX variant with no runtime dispatch.
pub use backend::{Backend, ComputeBackend, MlxBackend, Session, select_backend};
pub use mlxcel_core::session::{
    InferenceSession, MlxInferenceSession, OwnedTensor, PreparedAdapterMode, PreparedAttentionBias,
    PreparedModality, PreparedPositions, PreparedPrefill, PreparedPrefillError,
    PreparedTensorDType, SessionCapabilities,
};
pub use server::ImageInputLimits;
// Diagnostic variant name for a `LoadedModel`, shared with the
// `speculative_bench` binary so an unsupported speculative target reports the
// same label the server burst path reports (#1613). The defining module is
// `pub(crate)`, so the re-export here is what makes the function reachable
// from a separate binary crate.
pub use server::batch::speculative_burst::model_variant_label;

/// Return the image admission limits shared by CLI and server requests.
#[must_use]
pub fn current_image_input_limits() -> ImageInputLimits {
    server::current_image_input_limits()
}

/// Decode already-bounded image payloads with the same limits as the server.
pub fn decode_image_payloads_with_limits(
    images: &[Vec<u8>],
    limits: ImageInputLimits,
) -> anyhow::Result<Vec<image::DynamicImage>> {
    server::model_provider::model_worker::decode_request_images_with_limits(images, limits)
}

// Re-export split modules
pub use loaded_model::LoadedModel;
pub use loaded_model_capabilities::VlmRuntimeRef;
#[cfg(feature = "xla-reference-diagnostics")]
pub use loading::run_gemma3_eager_mlx_iree_prepared_boundary;
#[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
pub use loading::{
    Molmo2XlaVisionReference, Molmo2XlaVisionReferenceProjection, Molmo2XlaVisionReferenceStage,
    load_molmo2_xla_vision_reference,
};
pub use loading::{
    context_window_from_config, load_model, load_model_with_adapter, load_model_with_adapter_specs,
    load_model_with_tensor_parallel, load_qwen3_omni_speech, read_eos_token_ids,
    read_generation_config_defaults, read_model_context_window, read_vocab_size,
};

/// Pin f32 GEMMs to full precision for this test process (issues #1065,
/// #1088, #1259).
///
/// `MLX_ENABLE_TF32` defaults to 1 in `mlx/utils.h`, and MLX then runs an
/// f32 GEMM at TF32-class precision on CUDA Ampere and later (cuBLAS
/// `CUBLAS_COMPUTE_32F_FAST_TF32`) and on Apple GPU generation 17 (NAX).
/// The suite's algorithm-equivalence tests (chunked vs sequential, prefill
/// vs the single-token chain, absorbed vs decompressed) assert full-f32
/// agreement and break under that default on both backends; see the
/// mirror of this pin in `mlxcel-core`'s `lib.rs` and its sentinel test
/// `tf32_pin_tests`. Shipped numerics
/// stay on MLX defaults and are covered by the runtime exactness probes
/// instead. This runs before `main`, before MLX latches the value into its
/// process-wide static; an explicit operator setting wins.
#[cfg(test)]
#[ctor::ctor(unsafe)]
fn pin_full_precision_f32_matmuls_for_tests() {
    if std::env::var_os("MLX_ENABLE_TF32").is_none() {
        // SAFETY: ctor runs before main, on one thread, before anything
        // else can read the environment.
        unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
    }
}

/// Pin quantized-matmul activations to the full input dtype for this test
/// process (#3877).
///
/// With `MLX_ENABLE_INT8_QMM=1`, or unset with 4-bit weights (upstream
/// ml-explore/mlx#4802; the unset case is mlxcel's), on a NAX GPU (generation 17
/// and later on macOS 26.2+) an affine 4-, 6- or 8-bit `quantized_matmul`
/// with at least 32 rows, group size 64 or more and a large enough output
/// first quantizes each activation group to signed 8 bits, adding an error as
/// large as 8-bit weights. The suite's dequantized-product tests assert the
/// output-dtype rounding instead and break on a NAX host with the path on, so the suite does not depend on
/// the default; see the mirror of this pin in
/// `mlxcel-core`'s `lib.rs` and its sentinel test `int8_qmm_pin_tests`.
/// Shipped numerics are not pinned and are covered by the runtime
/// exactness probes instead. This runs before `main`, before MLX latches the
/// value into its process-wide static; an explicit operator setting wins.
#[cfg(test)]
#[ctor::ctor(unsafe)]
fn pin_full_precision_quantized_matmul_activations_for_tests() {
    if std::env::var_os("MLX_ENABLE_INT8_QMM").is_none() {
        // SAFETY: ctor runs before main, on one thread, before anything
        // else can read the environment.
        unsafe { std::env::set_var("MLX_ENABLE_INT8_QMM", "0") };
    }
}
