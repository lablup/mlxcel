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

//! Shared multimodal prompt and runtime helpers.
//!
//! This layer sits between model-specific vision implementations and the CLI /
//! server entry points. The goal is to keep prompt rewriting, image-token block
//! expansion, and prepared-embedding plumbing reusable across frontends.
//!
//! Modules:
//! - `batched_dispatch`: shared per-row batched dispatch helper used by every
//!   vision wrapper that needs `forward_batched_with_ids` to route
//!   each row through `forward_with_sequence_id`.
//! - `gemma3_vlm_prompt`: Gemma 3 image-block newline merging
//! - `gemma4_vl`: Gemma 4 mixed-length batching helpers
//! - `host_preprocessor`: owned host-first prefill production for compiler backends
//! - `image_orientation`: pictures turned upright by their EXIF orientation at decode
//! - `phi4mm_prompt`: Phi4MM numbered image/audio placeholder normalization
//! - `phi4_siglip_prompt`: Phi4-SigLIP `<image>` placeholder handling
//! - `minicpmo_prompt`: MiniCPM-o image placeholder expansion and bounds
//! - `minicpmv46_prompt`: MiniCPM-V 4.6 image placeholder expansion
//! - `moondream2_prompt`: Moondream2 query/caption template shaping
//! - `moondream3_prompt`: Moondream3 query/caption template shaping
//! - `qwen_vl`: Qwen-VL token insertion rules
//! - `phi3v_prompt`: Phi3V image-tag normalization
//! - `vlm_prompt`: generic image-token block expansion
//! - `vlm_runtime`: image preprocessing and embedding preparation shared by CLI/server
//! - `video`: generic VLM video frame extraction and FPS sampling

pub mod batched_dispatch;
pub mod deepseek_v41_prompt;
pub mod deepseek_vl2_prompt;
pub mod deepseekocr_prompt;
pub mod falcon_ocr_prompt;
pub mod fastvlm_prompt;
pub mod gemma3_vlm_prompt;
pub mod gemma4_vl;
pub mod glm5_next_prompt;
pub mod got_ocr_prompt;
pub(crate) mod granite_docling_prompt;
pub mod granite_vision_prompt;
pub mod host_preprocessor;
pub mod image_orientation;
pub mod inkling_audio;
pub mod internvl_prompt;
pub mod kimi_k3_prompt;
pub mod kimi_vl_prompt;
pub mod lfm2_vl_prompt;
pub mod lfm3_vl_prompt;
pub(crate) mod llava_onevision;
pub mod llmjp_vl_prompt;
pub mod locateanything_prompt;
pub(crate) mod minicpm_ocr_prompt;
pub mod minicpmo_prompt;
pub mod minicpmv46_prompt;
pub mod moondream2_prompt;
pub mod moondream3_prompt;
pub mod muse_glimmer_prompt;
pub(crate) mod muse_glimmer_runtime;
pub(crate) mod muse_glimmer_video_runtime;
pub mod phi3v_prompt;
pub mod phi4_siglip_prompt;
pub mod phi4mm_prompt;
#[cfg(feature = "xla-iree")]
#[doc(hidden)]
pub mod phi4mm_xla_audio;
pub mod pixtral_prompt;
pub mod plamo2_vl_prompt;
pub mod qwen_vl;
pub mod smolvlm_prompt;
pub mod step3p7_prompt;
pub mod video;
pub mod vlm_prompt;
pub mod vlm_runtime;
#[cfg(feature = "xla-backend")]
pub mod xla_image_prefill;
#[cfg(feature = "xla-backend")]
pub(crate) mod xla_vision_capacity;
pub mod youtu_vl_prompt;

#[cfg(test)]
#[path = "llmjp_vl_prompt_parity_tests.rs"]
mod llmjp_vl_prompt_parity_tests;

#[cfg(test)]
#[path = "moondream3_prompt_tests.rs"]
mod moondream3_prompt_tests;

#[cfg(test)]
#[path = "granite_vision_prompt_parity_tests.rs"]
mod granite_vision_prompt_parity_tests;
