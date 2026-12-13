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

//! Vision encoder implementations
//!
//! Provides the VisionEncoder trait and encoder implementations.

pub mod deepseek_v41;
pub mod deepseek_vl2;
pub mod deepseekocr_clip;
pub mod deepseekocr_qwen2;
pub mod deepseekocr_sam;
pub mod dinov2;
mod dinov2_config;
mod dinov2_layers;
mod dinov2_weights;
pub mod dots_ocr;
pub mod ernie4_5_vl;
pub mod fastvlm;
pub mod florence2_davit;
pub mod florence2_davit_attention;
pub mod florence2_davit_blocks;
pub mod gemma3n;
pub mod gemma4;
pub mod gemma4_unified;
pub mod glm4v;
pub mod glm5_next;
pub mod glm_ocr;
pub mod hunyuan_vl;
pub mod inkling2_vit;
pub mod inkling_hmlp;
pub mod internvl;
pub mod jina_vlm;
pub mod kimi_vl;
pub mod lfm2_vl;
pub mod lfm3_vl;
pub mod llama4;
pub mod mage_vl;
pub mod mage_vl_rope;
pub mod mimovl;
pub mod minicpmo;
pub mod minicpmv4_6;
pub mod minimax_m3_vl;
pub mod mllama;
pub mod molmo;
pub mod molmo2;
pub mod molmo_point;
pub mod moondream3;
pub mod moonvit3d;
pub mod muse_glimmer;
pub mod muse_glimmer_fusion;
pub mod muse_glimmer_layers;
pub mod muse_glimmer_layout;
pub mod muse_glimmer_pos;
pub mod nemotron_h_nano_omni;
pub mod oxr_siglip2_navit;
pub mod paddleocr_vl;
pub mod phi4_siglip;
pub mod pixtral;
pub mod qwen2_5_vl;
pub mod qwen2_vl;
pub mod qwen3_vl;
pub(crate) mod resample_matrix;
pub mod siglip;
pub mod step3p7;
pub mod youtu_vl;

use mlxcel_core::{MlxArray, UniquePtr};

/// Output from a vision encoder
pub struct VisionEncoderOutput {
    pub hidden_states: UniquePtr<MlxArray>, // [batch, num_patches, hidden_dim]
}

/// Trait for vision encoders
pub trait VisionEncoder {
    fn forward(&self, pixel_values: &MlxArray) -> VisionEncoderOutput;

    /// Run the exact encoder path while retaining ordered hidden states for a
    /// reference-oracle first-divergence report.
    #[cfg(any(feature = "xla-diagnostics", feature = "xla-reference-diagnostics"))]
    fn forward_with_hidden_state_diagnostics(
        &self,
        pixel_values: &MlxArray,
    ) -> (
        VisionEncoderOutput,
        Vec<UniquePtr<MlxArray>>,
        Vec<UniquePtr<MlxArray>>,
    ) {
        (self.forward(pixel_values), Vec::new(), Vec::new())
    }
}
