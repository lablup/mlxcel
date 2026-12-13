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

//! Capability-facing helpers for `LoadedModel`.
//!
//! `src/loaded_model.rs` keeps explicit model storage and `LanguageModel`
//! forwarding. This module owns the narrower multimodal surfaces consumed by
//! CLI/server control-plane code so those callers do not need to know concrete
//! model variant names.

use crate::loaded_model::LoadedModel;
use crate::{qwen_vl, vision, vlm_prompt};

/// Capability-oriented references used by CLI/server multimodal preparation.
///
/// The control plane should ask for the narrowest VLM runtime capability it
/// needs instead of depending on concrete `LoadedModel` variants. Add new
/// variants here only when a family truly needs distinct preparation logic.
pub enum VlmRuntimeRef<'a> {
    Qwen(&'a dyn qwen_vl::QwenVlRuntime),
    MiniCPMO(&'a vision::MiniCPMOVLModel),
    MiniCPMV46(&'a vision::MiniCPMV46VLModel),
    Moondream3(&'a vision::Moondream3VLModel),
    Moondream2(&'a vision::Moondream2VLModel),
    Gemma3n(&'a vision::Gemma3nVLModel),
    Gemma4(&'a vision::Gemma4VLModel),
    Gemma4Unified(&'a vision::Gemma4UnifiedModel),
    Phi4MM(&'a vision::Phi4MMVLModel),
    Phi4SigLip(&'a vision::Phi4SigLipVLModel),
    Phi3V(&'a vision::Phi3VLModel),
    Molmo(&'a vision::MolmoVLModel),
    Molmo2(&'a vision::Molmo2VLModel),
    MolmoPoint(&'a vision::MolmoPointVLModel),
    /// Nemotron H Nano Omni vision runtime (vision-only scope).
    NemotronHNanoOmni(&'a vision::NemotronHNanoOmniVlModel),
    /// PaddleOCR-VL runtime (NaViT vision + ERNIE-4.5 MRoPE text).
    PaddleOcr(&'a vision::PaddleOcrVlModel),
    /// Step-3.7 runtime (perception_encoder ViT + Step-3.5 MoE text).
    Step3p7(&'a vision::Step3p7VlModel),
    DotsOcr(&'a vision::DotsOcrVlModel),
    Oxr(&'a vision::OxrVlModel),
    /// Falcon-OCR runtime (early-fusion patch projector, no vision tower).
    FalconOcr(&'a vision::FalconOcrVlModel),
    /// Jina VLM runtime (SigLIP-class ViT + Molmo-style connector + Qwen2 text).
    JinaVlm(&'a vision::JinaVlmModel),
    /// Youtu-VL runtime.
    YoutuVL(&'a vision::YoutuVLModel),
    /// InternVL (internvl_chat) runtime.
    InternVL(&'a vision::InternVLChatVLM),
    /// LLM-jp-VL (llmjpvl) runtime (SigLIP2 tiles + pixel-shuffle mlp1 +
    /// a Llama or Qwen3 decoder).
    LlmJpVl(&'a vision::LlmJpVlModel),
    /// GOT-OCR 2.0 (GOT) runtime (SAM ViT-B + linear projector + Qwen2-0.5B).
    GotOcr(&'a vision::GotOcrVlModel),
    /// Nemotron 3.5 Parse (C-RADIOv4 visual prefix and causal GQA decoder).
    NemotronParseV35(&'a vision::NemotronParseV35VlModel),
    /// Mage-VL (mage_vl) runtime (Mage-ViT + 2x2 merger + plain Qwen3).
    MageVl(&'a vision::MageVlModel),
    /// Kimi-VL / Kimi-VL 2.5 (MoonViT) runtime.
    KimiVL(&'a vision::KimiVLModel),
    /// Kimi K3 (MoonViT3D) runtime.
    KimiK3(&'a vision::KimiK3VLModel),
    /// LocateAnything (MoonViT + Qwen2 grounding) runtime.
    LocateAnything(&'a vision::LocateAnythingVLM),
    /// Llama 3.2 Vision (mllama) cross-attention runtime.
    Mllama(&'a vision::MllamaVLModel),
    /// SmolVLM / SmolVLM2 (smolvlm) runtime.
    SmolVLM(&'a vision::SmolVLMModel),
    /// Idefics2 (idefics2) runtime.
    Idefics2(&'a vision::Idefics2Model),
    /// LFM2-VL (lfm2_vl) runtime.
    Lfm2Vl(&'a vision::Lfm2VlModel),
    /// LFM3-VL (lfm3_vl) runtime.
    Lfm3Vl(&'a vision::Lfm3VlModel),
    /// LFM3-Omni (lfm3_omni) runtime: LFM3-VL vision plus LFM3-Audio speech.
    Lfm3Omni(&'a crate::models::Lfm3OmniModel),
    /// PLaMo 2.1 VL (plamo2vl) runtime (SigLIP tiles + MLP adapter + PLaMo 2).
    Plamo2Vl(&'a vision::Plamo2VlModel),
    LlavaOnevision(&'a vision::LlavaOnevisionVLModel),
    GraniteVision(&'a vision::GraniteVisionVLModel),
    Granite4Vision(&'a vision::Granite4VisionVLModel),
    GraniteDocling(&'a vision::GraniteDoclingVlModel),
    DeepSeekOcr(&'a vision::deepseekocr::DeepSeekOcrVlModel),
    DeepSeekOcr2(&'a vision::deepseekocr_2::DeepSeekOcr2VlModel),
    UnlimitedOcr(&'a vision::unlimited_ocr::UnlimitedOcrVlModel),
    DeepSeekVL2(&'a vision::deepseek_vl2::DeepSeekVl2VlModel),
    /// DeepSeek-V4.1 VLM (ViT + space-to-depth Aligner + engram-masked decoder).
    DeepSeekV41VLM(&'a vision::deepseek_v41_vl::DeepSeekV41VlModel),
    /// GLM-5 Next (image and native video) runtime.
    Glm5Next(&'a vision::Glm5NextVLModel),
    FastVLM(&'a vision::VisionModule),
    Ernie45MoeVl(&'a vision::ernie4_5_moe_vl::Ernie45MoeVlModel),
    Qwen3OmniMoe(&'a vision::qwen3_omni_moe::Qwen3OmniMoeModel),
    HunyuanVl(&'a vision::hunyuan_vl::HunyuanVlModel),
    /// MiniMax-M3-VL runtime (CLIP ViT + MiniMax-M3 hybrid dense/MoE text).
    MiniMaxM3Vl(&'a vision::MiniMaxM3VlModel),
    /// Muse Glimmer runtime with dedicated placeholder expansion and ordered
    /// multi-image feature scatter.
    MuseGlimmer(&'a vision::MuseGlimmerVlmModel),
    /// Inkling HMLP image runtime with per-image dynamic tile counts.
    Inkling(&'a vision::InklingVlModel),
    /// Inkling 2 tile runtime: each image expands to `rows * cols` tokens.
    Inkling2(&'a vision::Inkling2VlModel),
    /// Pixtral / Mistral3 dynamic aspect-ratio runtime. Shares the generic
    /// `VisionModule` storage but preserves each image's aspect ratio and emits
    /// `[IMG] / [IMG_BREAK] / [IMG_END]` row structure (see `pixtral_layout`).
    Pixtral(&'a vision::VisionModule),
    Standard(&'a vision::VisionModule),
}

pub(crate) fn standard_image_token_block_info(
    vm: &vision::VisionModule,
) -> vlm_prompt::ImageTokenBlockInfo {
    vlm_prompt::ImageTokenBlockInfo {
        use_boi_eoi: vm.boi_token_id != 0,
        image_token_id: vm.image_token_id,
        mm_tokens_per_image: vm.mm_tokens_per_image,
        boi_token_id: vm.boi_token_id,
        eoi_token_id: vm.eoi_token_id,
        has_bos: vm.has_bos,
        separator_token_id: vm.separator_token_id,
        suffix_tokens: vm.suffix_tokens.clone(),
        block_prefix_tokens: vm.block_prefix_tokens.clone(),
        block_suffix_tokens: vm.block_suffix_tokens.clone(),
    }
}

fn gemma3n_image_token_block_info(
    model: &vision::Gemma3nVLModel,
) -> vlm_prompt::ImageTokenBlockInfo {
    vlm_prompt::ImageTokenBlockInfo {
        use_boi_eoi: true,
        image_token_id: model.image_token_id,
        mm_tokens_per_image: 256,
        boi_token_id: model.boi_token_id,
        eoi_token_id: model.eoi_token_id,
        has_bos: true,
        separator_token_id: None,
        suffix_tokens: Vec::new(),
        block_prefix_tokens: Vec::new(),
        block_suffix_tokens: Vec::new(),
    }
}

fn qwen_runtime(runtime: VlmRuntimeRef<'_>) -> Option<&dyn qwen_vl::QwenVlRuntime> {
    match runtime {
        VlmRuntimeRef::Qwen(runtime) => Some(runtime),
        _ => None,
    }
}

pub(crate) fn vision_module_from_runtime(
    runtime: VlmRuntimeRef<'_>,
) -> Option<&vision::VisionModule> {
    match runtime {
        VlmRuntimeRef::Standard(vision) | VlmRuntimeRef::Pixtral(vision) => Some(vision),
        _ => None,
    }
}

pub(crate) fn image_token_block_info_from_runtime(
    runtime: VlmRuntimeRef<'_>,
) -> Option<vlm_prompt::ImageTokenBlockInfo> {
    match runtime {
        VlmRuntimeRef::Gemma3n(model) => Some(gemma3n_image_token_block_info(model)),
        VlmRuntimeRef::Standard(vision) => Some(standard_image_token_block_info(vision)),
        _ => None,
    }
}

impl LoadedModel {
    /// Validate a family's literal image markers before falling back to text.
    ///
    /// Used by: `vlm_runtime.rs` and `model_worker.rs` before text-only prefill.
    pub(crate) fn validate_image_placeholders(
        &self,
        prompt: &str,
        count: usize,
    ) -> anyhow::Result<()> {
        if matches!(self, Self::OxrVL(_)) {
            crate::vision::oxr_vl::check_placeholders(prompt, count)?;
        }
        Ok(())
    }

    /// Validate a hard architecture limit against the expanded multimodal
    /// sequence, before handing it to the autoregressive engine.
    pub fn validate_generation_length(
        &self,
        prompt: usize,
        generated: usize,
    ) -> anyhow::Result<()> {
        if let Self::NemotronParseV35VLM(model) = self {
            let total = prompt.saturating_add(generated);
            anyhow::ensure!(
                total <= model.context_limit(),
                "Nemotron 3.5 Parse prefix plus text length {total} exceeds {}",
                model.context_limit()
            );
        }
        // The budget is not checked: generation stops at the limit, so only a
        // prompt that leaves no room for a token is refused.
        if let Some(limit) = self.position_limit() {
            anyhow::ensure!(
                prompt < limit,
                "the prompt has {prompt} tokens, but this model runs at most {limit} tokens of \
                 prompt and output together"
            );
        }
        Ok(())
    }

    /// The token positions a model with a fixed position table covers, prompt
    /// and output together. Configured context sizes cannot raise it.
    ///
    /// Used by: [`Self::validate_generation_length`], [`Self::bounded_context`]
    /// and the CLI's token budget.
    #[must_use]
    pub fn position_limit(&self) -> Option<usize> {
        match self {
            Self::AceMusicLM(model) => model.position_limit(),
            _ => None,
        }
    }

    /// The configured KV bound tightened to [`Self::position_limit`].
    ///
    /// Used by: the server worker and the batch scheduler.
    #[must_use]
    pub(crate) fn bounded_context(&self, configured: Option<usize>) -> Option<usize> {
        match (configured, self.position_limit()) {
            (Some(configured), Some(limit)) => Some(configured.min(limit)),
            (configured, limit) => configured.or(limit),
        }
    }

    /// Check if this model is a vision-language model.
    pub fn is_vlm(&self) -> bool {
        self.vlm_runtime().is_some()
    }

    /// Whether image or video input can reach a vision tower. `false` for a
    /// non-VLM and for a Qwen-VL family or Mage-VL model loaded from a
    /// vision-stripped checkpoint (#1367).
    #[must_use]
    pub fn has_vision_tower(&self) -> bool {
        match self.vlm_runtime() {
            Some(VlmRuntimeRef::Qwen(qwen)) => qwen.text_only_source().is_none(),
            Some(VlmRuntimeRef::MageVl(mage)) => mage.vision.is_some(),
            Some(_) => true,
            None => false,
        }
    }

    /// Whether the loaded runtime has a public `input_audio` preparation path.
    #[must_use]
    pub fn supports_audio_input(&self) -> bool {
        match self {
            Self::InklingVLM(model) => model.supports_audio(),
            Self::Phi4MMVLM(_)
            | Self::Gemma3nVLM(_)
            | Self::Gemma4VLM(_)
            | Self::Gemma4Unified(_)
            | Self::NemotronHNanoOmniVLM(_)
            | Self::Qwen3OmniMoe(_)
            | Self::Lfm3Audio(_)
            | Self::Lfm3Omni(_) => true,
            _ => false,
        }
    }

    /// Whether the loaded runtime accepts `video` and `audio` in the *same*
    /// prompt (issue #1349).
    ///
    /// Narrower than `supports_audio_input() && video support`: a family can
    /// consume each modality on its own and still have no merge path that
    /// scatters both into one token stream. Gemma 4 Unified reaches
    /// `merge_multimodal` with video frames and audio frames together, and
    /// LFM3-Omni scatters a separately supplied clip alongside the video frames
    /// into the shared prompt stream; every other family keeps the
    /// `Combined video and audio inputs are not supported` refusal.
    #[must_use]
    pub fn supports_video_with_audio(&self) -> bool {
        matches!(self, Self::Gemma4Unified(_) | Self::Lfm3Omni(_))
    }

    /// Get the vision module if this is a standard `VisionModule`-backed VLM.
    pub fn vision_module(&self) -> Option<&vision::VisionModule> {
        vision_module_from_runtime(self.vlm_runtime()?)
    }

    /// Return the multimodal runtime capability needed by prompt/image prep.
    ///
    /// Keep this as the single VLM switchboard so new variants do not require
    /// ad hoc getter methods throughout CLI or server code.
    pub fn vlm_runtime(&self) -> Option<VlmRuntimeRef<'_>> {
        match self {
            Self::Qwen2VL(model) => Some(VlmRuntimeRef::Qwen(model)),
            Self::Qwen25VL(model) => Some(VlmRuntimeRef::Qwen(model)),
            Self::Qwen3VL(model) => Some(VlmRuntimeRef::Qwen(model)),
            Self::Qwen3VLMoe(model) => Some(VlmRuntimeRef::Qwen(model)),
            Self::CohereCompassVLM(model) => Some(VlmRuntimeRef::Qwen(model)),
            Self::Qwen3OmniMoe(model) => Some(VlmRuntimeRef::Qwen3OmniMoe(model)),
            Self::Glm4v(model) => Some(VlmRuntimeRef::Qwen(model)),
            Self::Glm4vMoe(model) => Some(VlmRuntimeRef::Qwen(model)),
            Self::GlmOcr(model) => Some(VlmRuntimeRef::Qwen(model)),
            Self::Qwen35VLM(model) | Self::Qwen35MoeVLM(model) => Some(VlmRuntimeRef::Qwen(model)),
            Self::SenseNovaLoopVLM(model) => Some(VlmRuntimeRef::Qwen(model)),
            Self::Qwen4ExpVLM(model) => Some(VlmRuntimeRef::Qwen(model)),
            // MiMo-V2 speaks the Qwen2.5-VL image/video protocol.
            Self::MiMoV2VLM(model) => Some(VlmRuntimeRef::Qwen(model)),
            Self::PaddleOcrVL(model) => Some(VlmRuntimeRef::PaddleOcr(model)),
            Self::Step3p7VL(model) => Some(VlmRuntimeRef::Step3p7(model)),
            Self::DotsOcrVL(model) => Some(VlmRuntimeRef::DotsOcr(model)),
            Self::OxrVL(model) => Some(VlmRuntimeRef::Oxr(model)),
            Self::FalconOcrVL(model) => Some(VlmRuntimeRef::FalconOcr(model)),
            Self::JinaVLM(model) => Some(VlmRuntimeRef::JinaVlm(model)),
            Self::MiniCPMOVLM(model) => Some(VlmRuntimeRef::MiniCPMO(model)),
            Self::MiniCPMV46VLM(model) => Some(VlmRuntimeRef::MiniCPMV46(model)),
            Self::Moondream3VLM(model) => Some(VlmRuntimeRef::Moondream3(model)),
            Self::Moondream2VLM(model) => Some(VlmRuntimeRef::Moondream2(model)),
            Self::Gemma3nVLM(model) => Some(VlmRuntimeRef::Gemma3n(model)),
            Self::Gemma4VLM(model) => Some(VlmRuntimeRef::Gemma4(model)),
            Self::Gemma4Unified(model) => Some(VlmRuntimeRef::Gemma4Unified(model)),
            Self::Phi4MMVLM(model) => Some(VlmRuntimeRef::Phi4MM(model)),
            Self::Phi4SigLipVLM(model) => Some(VlmRuntimeRef::Phi4SigLip(model)),
            Self::Phi3VLM(model) => Some(VlmRuntimeRef::Phi3V(model)),
            Self::MolmoVLM(model) => Some(VlmRuntimeRef::Molmo(model)),
            Self::Molmo2VLM(model) => Some(VlmRuntimeRef::Molmo2(model)),
            Self::MolmoPointVLM(model) => Some(VlmRuntimeRef::MolmoPoint(model)),
            Self::NemotronHNanoOmniVLM(model) => Some(VlmRuntimeRef::NemotronHNanoOmni(model)),
            Self::YoutuVL(model) => Some(VlmRuntimeRef::YoutuVL(model)),
            Self::InternVLChatVLM(model) => Some(VlmRuntimeRef::InternVL(model)),
            Self::LlmJpVL(model) => Some(VlmRuntimeRef::LlmJpVl(model)),
            Self::GotOcrVLM(model) => Some(VlmRuntimeRef::GotOcr(model)),
            Self::NemotronParseV35VLM(model) => Some(VlmRuntimeRef::NemotronParseV35(model)),
            Self::MageVLM(model) => Some(VlmRuntimeRef::MageVl(model)),
            Self::KimiVL(model) => Some(VlmRuntimeRef::KimiVL(model)),
            Self::KimiK3VLM(model) => Some(VlmRuntimeRef::KimiK3(model)),
            Self::LocateAnythingVLM(model) => Some(VlmRuntimeRef::LocateAnything(model)),
            Self::MllamaVLM(model) => Some(VlmRuntimeRef::Mllama(model)),
            Self::SmolVLM(model) => Some(VlmRuntimeRef::SmolVLM(model)),
            Self::Idefics2(model) => Some(VlmRuntimeRef::Idefics2(model)),
            Self::Lfm2VL(model) => Some(VlmRuntimeRef::Lfm2Vl(model)),
            Self::Lfm3VL(model) => Some(VlmRuntimeRef::Lfm3Vl(model)),
            Self::Lfm3Omni(model) => Some(VlmRuntimeRef::Lfm3Omni(model)),
            Self::Plamo2VLM(model) => Some(VlmRuntimeRef::Plamo2Vl(model)),
            Self::Gemma3VLM(vlm) => Some(VlmRuntimeRef::Standard(&vlm.vision)),
            Self::Llama4VLM(vlm) => Some(VlmRuntimeRef::Standard(&vlm.vision)),
            Self::LlavaVLM(vlm) => Some(if vlm.vision.pixtral_layout.is_some() {
                // Pixtral / Mistral3 carry a row-structured dynamic layout;
                // route them to the aspect-ratio-preserving runtime path.
                VlmRuntimeRef::Pixtral(&vlm.vision)
            } else {
                VlmRuntimeRef::Standard(&vlm.vision)
            }),
            Self::LlavaOnevisionVLM(model) => Some(VlmRuntimeRef::LlavaOnevision(model)),
            Self::GraniteVisionVLM(model) => Some(VlmRuntimeRef::GraniteVision(model)),
            Self::Granite4VisionVLM(model) => Some(VlmRuntimeRef::Granite4Vision(model)),
            Self::GraniteDoclingVLM(model) => Some(VlmRuntimeRef::GraniteDocling(model)),
            Self::DeepSeekOcrVLM(model) => Some(VlmRuntimeRef::DeepSeekOcr(model)),
            Self::DeepSeekOcr2VLM(model) => Some(VlmRuntimeRef::DeepSeekOcr2(model)),
            Self::UnlimitedOcrVLM(model) => Some(VlmRuntimeRef::UnlimitedOcr(model)),
            Self::DeepSeekVL2(model) => Some(VlmRuntimeRef::DeepSeekVL2(model)),
            Self::DeepSeekV41VLM(model) => Some(VlmRuntimeRef::DeepSeekV41VLM(model)),
            Self::Glm5NextVLM(model) => Some(VlmRuntimeRef::Glm5Next(model)),
            Self::FastVLM(vlm) => Some(VlmRuntimeRef::FastVLM(&vlm.vision)),
            Self::Ernie45MoeVLM(model) => Some(VlmRuntimeRef::Ernie45MoeVl(model)),
            Self::HunyuanVLM(model) => Some(VlmRuntimeRef::HunyuanVl(model)),
            Self::MiniMaxM3VL(model) => Some(VlmRuntimeRef::MiniMaxM3Vl(model)),
            Self::MuseGlimmerVLM(model) => Some(VlmRuntimeRef::MuseGlimmer(model)),
            Self::InklingVLM(model) => Some(VlmRuntimeRef::Inkling(model)),
            Self::Inkling2VLM(model) if model.supports_images() => {
                Some(VlmRuntimeRef::Inkling2(model))
            }
            _ => None,
        }
    }

    pub fn qwen_vl_prompt_info(&self) -> Option<qwen_vl::QwenVlmPromptInfo<'_>> {
        Some(qwen_runtime(self.vlm_runtime()?)?.prompt_info())
    }

    pub fn qwen_vl_input_embeddings(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        pixel_values: &mlxcel_core::MlxArray,
        grid_thw: &[(i32, i32, i32)],
    ) -> Option<vision::merge::InputEmbeddings> {
        Some(qwen_runtime(self.vlm_runtime()?)?.input_embeddings(input_ids, pixel_values, grid_thw))
    }

    /// Bind any pending MRoPE state (the position ids and rope delta just set
    /// by a media preparation pass) to a specific server sequence id so the
    /// fallback slot can no longer leak across requests.
    ///
    /// Covers the Qwen VL family (including GLM-4V, GLM-4V-MoE and Cohere
    /// Compass), MiniCPM-V 4.7, Qwen3-Omni, PaddleOCR-VL, ERNIE-4.5-MoE-VL and Hunyuan-VL
    /// (#2634); a no-op for every other model. The caller passes the id the
    /// scheduler already allocated for this request; the VLM runtime then
    /// transfers the fallback slot's MRoPE state into its per-`SequenceId`
    /// map, registering an empty entry for a text-only request.
    pub fn bind_qwen_vl_mrope_state_to_sequence(&self, seq_id: mlxcel_core::cache::SequenceId) {
        match self.vlm_runtime() {
            Some(VlmRuntimeRef::Qwen(qwen)) => qwen.bind_mrope_state_to_sequence(seq_id),
            // Qwen3-Omni drives the Qwen3-VL-MoE text model through its own
            // runtime variant; its MRoPE and DeepStack state binds the same
            // way (#2567).
            Some(VlmRuntimeRef::Qwen3OmniMoe(omni)) => {
                omni.text_model.bind_mrope_state_to_sequence(seq_id);
            }
            Some(VlmRuntimeRef::MiniCPMV46(model)) if model.uses_canvas() => {
                model.text_model.bind_mrope_state_to_sequence(seq_id)
            }
            Some(VlmRuntimeRef::PaddleOcr(paddle)) => paddle.bind_mrope_state_to_sequence(seq_id),
            Some(VlmRuntimeRef::Ernie45MoeVl(ernie)) => ernie.bind_mrope_state_to_sequence(seq_id),
            Some(VlmRuntimeRef::HunyuanVl(hunyuan)) => {
                hunyuan.bind_mrope_state_to_sequence(seq_id);
            }
            _ => {}
        }
    }

    /// Bind the pending Falcon-OCR prefill state (temporal positions, spatial
    /// coordinates and the rope delta just written by `input_embeddings`) to a
    /// specific server sequence id.
    ///
    /// Falcon-OCR's rope delta is negative and image-size dependent, so an
    /// unbound fallback slot would let one request's image geometry drive
    /// another request's decode positions. No-op for every other model.
    pub fn bind_falcon_ocr_state_to_sequence(&self, seq_id: mlxcel_core::cache::SequenceId) {
        if let Some(VlmRuntimeRef::FalconOcr(falcon)) = self.vlm_runtime() {
            falcon.bind_state_to_sequence(seq_id);
        }
    }

    /// Take the per-sequence MRoPE entry under `seq_id` out of the
    /// underlying Qwen VL text model. Used by the server preemption
    /// path so the entry survives the eviction (which releases the old
    /// sequence id) and can be reinstalled under the freshly allocated
    /// id (follow-up).
    ///
    /// Covers the same runtimes as
    /// [`Self::bind_qwen_vl_mrope_state_to_sequence`]. Returns an empty
    /// snapshot for every other model or when no entry exists for `seq_id`.
    pub fn take_qwen_vl_mrope_entry(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
    ) -> qwen_vl::QwenVlMRopeSnapshot {
        match self.vlm_runtime() {
            Some(VlmRuntimeRef::Qwen(qwen)) => qwen.take_mrope_entry_for_sequence(seq_id),
            Some(VlmRuntimeRef::Qwen3OmniMoe(omni)) => {
                qwen_vl::QwenVlMRopeSnapshot::with_deepstack(
                    omni.text_model.take_mrope_entry(seq_id),
                    omni.text_model.take_deepstack_entry(seq_id),
                )
            }
            Some(VlmRuntimeRef::MiniCPMV46(model)) if model.uses_canvas() => {
                qwen_vl::QwenVlMRopeSnapshot::mrope_only(model.text_model.take_mrope_entry(seq_id))
            }
            Some(VlmRuntimeRef::PaddleOcr(paddle)) => {
                qwen_vl::QwenVlMRopeSnapshot::mrope_only(paddle.text_model.take_mrope_entry(seq_id))
            }
            Some(VlmRuntimeRef::Ernie45MoeVl(ernie)) => {
                qwen_vl::QwenVlMRopeSnapshot::mrope_only(ernie.text_model.take_mrope_entry(seq_id))
            }
            Some(VlmRuntimeRef::HunyuanVl(hunyuan)) => qwen_vl::QwenVlMRopeSnapshot::mrope_only(
                hunyuan.text_model.take_mrope_entry(seq_id),
            ),
            _ => qwen_vl::QwenVlMRopeSnapshot::mrope_only(None),
        }
    }

    /// Re-install a previously taken MRoPE entry under `seq_id`. Covers the
    /// same runtimes as [`Self::bind_qwen_vl_mrope_state_to_sequence`];
    /// no-op for every other model or when the snapshot is empty.
    pub fn install_qwen_vl_mrope_entry(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        snapshot: qwen_vl::QwenVlMRopeSnapshot,
    ) {
        if snapshot.is_empty() {
            return;
        }
        match self.vlm_runtime() {
            Some(VlmRuntimeRef::Qwen(qwen)) => {
                qwen.install_mrope_entry_for_sequence(seq_id, snapshot);
            }
            Some(VlmRuntimeRef::Qwen3OmniMoe(omni)) => {
                let (mrope, deepstack) = snapshot.into_parts();
                if let Some(entry) = mrope {
                    omni.text_model.install_mrope_entry(seq_id, entry);
                }
                if let Some(entry) = deepstack {
                    omni.text_model.install_deepstack_entry(seq_id, entry);
                }
            }
            // These families carry no DeepStack state; only the MRoPE half
            // of the snapshot is ever populated for them.
            Some(VlmRuntimeRef::MiniCPMV46(model)) if model.uses_canvas() => {
                if let (Some(entry), _) = snapshot.into_parts() {
                    model.text_model.install_mrope_entry(seq_id, entry);
                }
            }
            Some(VlmRuntimeRef::PaddleOcr(paddle)) => {
                if let (Some(entry), _) = snapshot.into_parts() {
                    paddle.text_model.install_mrope_entry(seq_id, entry);
                }
            }
            Some(VlmRuntimeRef::Ernie45MoeVl(ernie)) => {
                if let (Some(entry), _) = snapshot.into_parts() {
                    ernie.text_model.install_mrope_entry(seq_id, entry);
                }
            }
            Some(VlmRuntimeRef::HunyuanVl(hunyuan)) => {
                if let (Some(entry), _) = snapshot.into_parts() {
                    hunyuan.text_model.install_mrope_entry(seq_id, entry);
                }
            }
            _ => {}
        }
    }

    /// Bind any pending Gemma 4 VLM `per_layer_inputs` tensor (just
    /// projected by `get_input_embeddings_with_audio_and_cache`) to a
    /// specific server sequence id so a burst of Gemma 4 VLM requests
    /// in a single drain tick cannot have one row's prefill consume
    /// another row's tensor.
    ///
    /// This is a no-op for non-Gemma-4 models. The caller passes the
    /// id the scheduler already allocated for the request; the VLM
    /// runtime transfers the fallback slot's tensor into its
    /// per-`SequenceId` map. When the fallback is empty (E1B variant
    /// or text-only request after a Gemma 4 VLM model load), the
    /// binding leaves the map without an entry — the prefill consumer
    /// then surfaces `None` for `per_layer_inputs`, matching the
    /// no-VLM-prefill semantics.
    pub fn bind_gemma4_per_layer_inputs_to_sequence(&self, seq_id: mlxcel_core::cache::SequenceId) {
        match self.vlm_runtime() {
            Some(VlmRuntimeRef::Gemma4(gemma4)) => {
                gemma4.bind_per_layer_inputs_to_sequence(seq_id);
            }
            Some(VlmRuntimeRef::Gemma4Unified(unified)) => {
                unified.bind_per_layer_inputs_to_sequence(seq_id);
            }
            _ => {}
        }
    }

    /// Take the per-sequence Gemma 4 `per_layer_inputs` tensor out of
    /// the underlying VL model. Used by the scheduler's preemption
    /// path so the tensor survives the eviction (which releases the
    /// old sequence id) and can be reinstalled under the freshly
    /// allocated id — `prepare_request_vlm_embeddings` does not run
    /// again on re-prefill, so without the take/install round trip
    /// the re-prefill would observe `per_layer_inputs == None` and
    /// produce wrong logits for E2B/E4B variants.
    ///
    /// Returns `None` for non-Gemma-4 models, the E1B variant, or
    /// when no entry exists for `seq_id`.
    pub fn take_gemma4_per_layer_inputs_entry(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
    ) -> Option<mlxcel_core::UniquePtr<mlxcel_core::MlxArray>> {
        match self.vlm_runtime() {
            Some(VlmRuntimeRef::Gemma4(gemma4)) => {
                gemma4.take_per_layer_inputs_for_sequence(seq_id)
            }
            Some(VlmRuntimeRef::Gemma4Unified(unified)) => {
                unified.take_per_layer_inputs_for_sequence(seq_id)
            }
            _ => None,
        }
    }

    /// Re-install a previously taken Gemma 4 `per_layer_inputs`
    /// tensor under `seq_id`. No-op for non-Gemma-4 models or when
    /// the snapshot is `None`.
    pub fn install_gemma4_per_layer_inputs_entry(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        snapshot: Option<mlxcel_core::UniquePtr<mlxcel_core::MlxArray>>,
    ) {
        if snapshot.is_none() {
            return;
        }
        match self.vlm_runtime() {
            Some(VlmRuntimeRef::Gemma4(gemma4)) => {
                gemma4.install_per_layer_inputs_for_sequence(seq_id, snapshot);
            }
            Some(VlmRuntimeRef::Gemma4Unified(unified)) => {
                unified.install_per_layer_inputs_for_sequence(seq_id, snapshot);
            }
            _ => {}
        }
    }

    /// Bind the Llama 3.2 Vision image state just prepared by
    /// `prepare_request_vlm_embeddings` (the projected cross-attention
    /// states and the per-layer K/V slots they fill) to the request's
    /// sequence id, so a burst of Mllama requests in one drain tick and a
    /// text-only request after an image request each attend to their own
    /// image, or to none (#2567). No-op for every other model, and for a
    /// text-only Mllama request (empty fallback): the sequence is then bound
    /// text-only and its cross-attention layers are the identity.
    pub fn bind_mllama_image_state_to_sequence(&self, seq_id: mlxcel_core::cache::SequenceId) {
        if let Some(VlmRuntimeRef::Mllama(mllama)) = self.vlm_runtime() {
            mllama.bind_cross_attention_states_to_sequence(seq_id);
        }
    }

    /// Take `seq_id`'s Mllama image state out of the model for the
    /// scheduler's preemption path: the vision tower does not run again on
    /// re-prefill, so the entry has to survive the eviction and be
    /// reinstalled under the freshly allocated id. `None` for other models
    /// and for a text-only request.
    pub fn take_mllama_image_state_entry(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
    ) -> Option<vision::mllama_image_state::MllamaImageState> {
        if let Some(VlmRuntimeRef::Mllama(mllama)) = self.vlm_runtime() {
            return mllama.take_image_state_for_sequence(seq_id);
        }
        None
    }

    /// Re-install a previously taken Mllama image state under `seq_id`. A
    /// `None` snapshot (text-only request) binds the new id text-only. No-op
    /// for other models.
    pub fn install_mllama_image_state_entry(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        snapshot: Option<vision::mllama_image_state::MllamaImageState>,
    ) {
        if let Some(VlmRuntimeRef::Mllama(mllama)) = self.vlm_runtime() {
            mllama.restore_image_state_for_sequence(seq_id, snapshot);
        }
    }

    /// Whether preparing this model's media rewrites the prompt token stream,
    /// so a count-only request (issue #1788) has to run the preparation to
    /// learn the prompt length.
    ///
    /// Llama 3.2 Vision keeps image features out of the token stream: its
    /// preparation only stashes cross-attention states in the model, so a
    /// count must not run it.
    pub fn media_preparation_expands_prompt(&self) -> bool {
        !matches!(self.vlm_runtime(), Some(VlmRuntimeRef::Mllama(_)))
    }

    /// Release media embeddings that were prepared but will never be
    /// prefilled (a count-only request, issue #1788).
    ///
    /// Phi4MM registers each prepared embedding by address to pick its
    /// adapter mode at prefill; without this the registration would outlive
    /// the array. Every other family needs nothing beyond the drop.
    pub fn discard_prepared_vlm_embeddings(
        &self,
        embeddings: Option<vision::merge::InputEmbeddings>,
    ) {
        if let (Some(VlmRuntimeRef::Phi4MM(phi4mm)), Some(prepared)) =
            (self.vlm_runtime(), embeddings.as_ref())
            && let Some(array) = prepared.inputs_embeds.as_ref()
        {
            phi4mm.forget_prepared_embeddings(array);
        }
    }

    /// Drain the freshly written Gemma 3n VLM `per_layer_inputs` fallback
    /// slot into the per-`SequenceId` map under `seq_id` (issue #85).
    ///
    /// This is a no-op for non-Gemma-3n models. The caller passes the id
    /// the scheduler already allocated for the request; the VLM runtime
    /// transfers the fallback slot's tensor into its per-`SequenceId`
    /// map. When the fallback is empty (text-only request after a
    /// Gemma 3n VLM model load), the binding leaves the map without an
    /// entry; the prefill consumer then surfaces `None` for
    /// `per_layer_inputs`, matching the no-VLM-prefill semantics.
    pub fn bind_gemma3n_per_layer_inputs_to_sequence(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
    ) {
        if let Some(VlmRuntimeRef::Gemma3n(gemma3n)) = self.vlm_runtime() {
            gemma3n.bind_per_layer_inputs_to_sequence(seq_id);
        }
    }

    /// Drop every per-family media fallback slot that
    /// `prepare_request_vlm_embeddings` writes before a sequence id exists,
    /// without binding it to any sequence (issue #2625).
    ///
    /// The scheduler binds these slots right after preparation
    /// (`bind_*_to_sequence`). When admission aborts in between (the early
    /// VLM-prefix-cache preparation succeeded but cache allocation failed, or
    /// preparation itself failed part way), nothing binds them, and the next
    /// request's bind would adopt the failed request's MRoPE deltas, DeepStack
    /// features, `per_layer_inputs`, cross-attention image state, or
    /// Falcon-OCR rope delta. A text-only request never overwrites them, so
    /// it would decode against another request's image.
    ///
    /// Covers every runtime whose slot admission binds per sequence: the Qwen
    /// VL family (MRoPE and DeepStack), Qwen3-Omni, PaddleOCR-VL,
    /// ERNIE-4.5-MoE-VL and Hunyuan-VL (MRoPE, #2634), Gemma 4 (both
    /// runtimes), Gemma 3n, Llama 3.2 Vision and Falcon-OCR. For those the
    /// bind drains the slot on every admission, so it is empty while requests
    /// run and the clear can only drop the aborted request's state. No-op for
    /// every other model. Per-sequence entries are untouched; they are
    /// released with their sequences.
    pub fn clear_vlm_fallback_state(&self) {
        match self.vlm_runtime() {
            Some(VlmRuntimeRef::Qwen(qwen)) => qwen.clear_pending_media_state(),
            Some(VlmRuntimeRef::Qwen3OmniMoe(omni)) => {
                omni.text_model.clear_mrope_state();
                omni.text_model.clear_deepstack_state();
            }
            Some(VlmRuntimeRef::MiniCPMV46(model)) if model.uses_canvas() => {
                model.text_model.clear_mrope_state()
            }
            Some(VlmRuntimeRef::PaddleOcr(paddle)) => paddle.text_model.clear_mrope_state(),
            Some(VlmRuntimeRef::Ernie45MoeVl(ernie)) => ernie.text_model.clear_mrope_state(),
            Some(VlmRuntimeRef::HunyuanVl(hunyuan)) => hunyuan.text_model.clear_mrope_state(),
            Some(VlmRuntimeRef::Gemma4(gemma4)) => gemma4.clear_per_layer_inputs_fallback(),
            Some(VlmRuntimeRef::Gemma4Unified(unified)) => {
                unified.clear_per_layer_inputs_fallback();
            }
            Some(VlmRuntimeRef::Gemma3n(gemma3n)) => gemma3n.clear_per_layer_inputs_fallback(),
            Some(VlmRuntimeRef::Mllama(mllama)) => mllama.clear_cross_attention_states(),
            Some(VlmRuntimeRef::FalconOcr(falcon)) => falcon.clear_pending_state(),
            _ => {}
        }
    }

    /// Take the per-sequence Gemma 3n `per_layer_inputs` tensor out of
    /// the underlying VL model. Used by the scheduler's preemption path
    /// so the tensor survives the eviction (which releases the old
    /// sequence id) and can be reinstalled under the freshly allocated
    /// id — `prepare_request_vlm_embeddings` does not run again on
    /// re-prefill, so without the take/install round trip the re-prefill
    /// would observe `per_layer_inputs == None` and panic in
    /// `Gemma3nVLModel::forward_with_embeddings_and_sequence_id`.
    ///
    /// Returns `None` for non-Gemma-3n models or when no entry exists
    /// for `seq_id`.
    pub fn take_gemma3n_per_layer_inputs_entry(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
    ) -> Option<mlxcel_core::UniquePtr<mlxcel_core::MlxArray>> {
        if let Some(VlmRuntimeRef::Gemma3n(gemma3n)) = self.vlm_runtime() {
            return gemma3n.take_per_layer_inputs_for_sequence(seq_id);
        }
        None
    }

    /// Re-install a previously taken Gemma 3n `per_layer_inputs` tensor
    /// under `seq_id`. No-op for non-Gemma-3n models or when the
    /// snapshot is `None`.
    pub fn install_gemma3n_per_layer_inputs_entry(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        snapshot: Option<mlxcel_core::UniquePtr<mlxcel_core::MlxArray>>,
    ) {
        if snapshot.is_none() {
            return;
        }
        if let Some(VlmRuntimeRef::Gemma3n(gemma3n)) = self.vlm_runtime() {
            gemma3n.install_per_layer_inputs_for_sequence(seq_id, snapshot);
        }
    }

    pub fn image_token_block_info(&self) -> Option<vlm_prompt::ImageTokenBlockInfo> {
        image_token_block_info_from_runtime(self.vlm_runtime()?)
    }
}

#[cfg(test)]
#[path = "loaded_model_tests.rs"]
mod tests;
