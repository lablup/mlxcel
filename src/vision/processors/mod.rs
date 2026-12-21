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

//! Image processors for vision models
//!
//! Provides the ImageProcessor trait and processor implementations.

pub mod anyres;
pub mod deepseek_v41;
pub mod deepseek_vl2;
pub mod deepseekocr;
pub mod dots_ocr;
pub mod ernie4_5_vl;
pub mod falcon_ocr;
pub mod fastvlm;
pub mod florence2;
pub mod gemma4;
pub mod gemma4_unified;
pub mod glm5_next;
pub mod got_ocr;
pub mod granite_docling;
pub mod granite_embedding_vision;
pub mod hunyuan_vl;
pub mod idefics2;
pub mod inkling;
pub mod inkling2;
pub mod internvl;
pub mod jina_vlm;
pub mod kimi_k3;
pub mod kimi_vl;
pub mod lfm2_vl;
pub mod lfm3_omni;
pub mod lfm3_vl;
pub mod locateanything;
pub(crate) mod minicpm_ocr;
pub mod minicpmo;
pub(crate) mod minicpmv_slicing;
pub mod minimax_m3;
pub mod mllama;
pub mod molmo;
pub mod molmo2;
pub mod molmo_point;
pub mod moondream3;
pub mod muse_glimmer;
pub mod muse_glimmer_video;
pub mod nemotron_h_nano_omni;
pub mod oxr;
pub mod paddleocr_vl;
pub mod phi3_v;
pub mod phi4_siglip;
pub mod phi4mm;
pub mod pixtral;
pub mod plamo2_vl;
pub mod qwen2_vl;
pub mod siglip;
pub mod smolvlm;
pub mod step3p7;
pub mod youtu_vl;

use mlxcel_core::{MlxArray, UniquePtr};

/// Trait for image preprocessors
pub trait ImageProcessor {
    /// Preprocess images to tensor format ready for vision encoder
    fn preprocess(&self, images: &[image::DynamicImage]) -> UniquePtr<MlxArray>;
}
