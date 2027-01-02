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

//! Centralized model descriptors and loading-policy metadata.
//!
//! This module is the single control-plane registry for model kind, directory
//! load family, weight load family, and adapter support. Loader code should
//! consume these descriptors instead of maintaining parallel support matches in
//! multiple modules.

use anyhow::Result;

use crate::models::ModelType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModelKind {
    Text,
    Vlm,
    /// Encoder or bidirectional / last-token embedder served through
    /// `/v1/embeddings`; never a text generator and never adapter-loadable.
    Embedding,
    /// Cross-encoder scored through `/v1/rerank`; it emits a relevance logit
    /// rather than tokens or a vector, so it is neither a text generator nor
    /// adapter-loadable.
    Reranker,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DirectoryRouteFamily {
    /// `Mistral3` wrapper with nested `text_config` that picks the final route.
    Mistral3Dynamic,
    /// Vision-language families routed through `src/loading/vlm*.rs`.
    Vlm,
    /// Text families with directory loaders outside the standard registry.
    Nonstandard,
    /// Standard config-backed text families.
    ConfigBacked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StaticModelDescriptor {
    pub(crate) model_type: ModelType,
    pub(crate) kind: ModelKind,
    pub(crate) directory_family: DirectoryRouteFamily,
    pub(crate) adapter_weight_route: Option<WeightLoadRoute>,
    pub(crate) adapter_unsupported_message: Option<&'static str>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ModelCapabilities {
    pub(crate) kind: ModelKind,
    pub(crate) adapter_unsupported_message: Option<&'static str>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DirectoryLoadRoute {
    /// `Mistral3` wrapper with `ministral3` text tower in `text_config`.
    Mistral3TextWrapper,
    /// `Mistral3` wrapper with `mistral4` (MLA) text tower in `text_config`.
    Mistral3Mistral4Wrapper,
    /// `Mistral3` wrapper whose inner text tower should fall back to `Llama`.
    Mistral3LlamaFallback,
    /// Vision-language model families routed through `src/loading/vlm*.rs`.
    Vlm,
    /// Text families with directory loaders that do not fit the standard registry.
    Nonstandard,
    /// Standard config-backed text families.
    ConfigBacked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WeightLoadRoute {
    /// `Llama` plus the `Mistral3` text-wrapper fallback path.
    LlamaFamily,
    /// Architectures that require owned weights or custom sanitization.
    Special,
    /// Standard config-backed text families.
    ConfigBacked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ModelLoadPolicy {
    pub(crate) descriptor: StaticModelDescriptor,
    pub(crate) capabilities: ModelCapabilities,
    pub(crate) directory_route: DirectoryLoadRoute,
    pub(crate) weight_route: Option<WeightLoadRoute>,
}

macro_rules! for_each_model_registration {
    ($macro:ident) => {
        $macro! {
            Llama => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Llama3Model::load, args: models::llama3::ModelArgs, weight_builder: models::Llama3Model::from_weights, wrap: LoadedModel::Llama } };
            IQuestCoder => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Llama3Model::load, args: models::llama3::ModelArgs, weight_builder: models::Llama3Model::from_weights, wrap: LoadedModel::Llama } };
            IQuestLoopCoder => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::IQuestLoopCoderModel::load, args: models::iquestloopcoder::ModelArgs, weight_builder: models::IQuestLoopCoderModel::from_weights, wrap: |m| LoadedModel::IQuestLoopCoder(models::IQuestLoopCoderWrapper::new(m)) } };
            Llama4 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Llama4CxxModel::load, args: models::llama4::TextArgs, weight_builder: models::Llama4CxxModel::from_weights, wrap: |m| LoadedModel::Llama4(models::Llama4Wrapper::new(m)) } };
            Llama4VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Llama4 VLM cannot be loaded with LoRA adapters yet") };
            MllamaVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Llama 3.2 Vision (mllama) does not support adapter loading; use load_model() instead") };
            Qwen2 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Qwen2Model::load, args: models::llama3::ModelArgs, weight_builder: models::Qwen2Model::from_weights, wrap: LoadedModel::Qwen2 } };
            Qwen3 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Qwen3Model::load, args: models::qwen3::ModelArgs, weight_builder: models::Qwen3Model::from_weights, wrap: LoadedModel::Qwen3 } };
            Qwen3Moe => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Qwen3MoeModel::load, args: models::qwen3_moe::ModelArgs, weight_builder: models::Qwen3MoeModel::from_weights, wrap: LoadedModel::Qwen3Moe } };
            Qwen3Next => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Qwen3NextModel::load, args: models::qwen3_next::Qwen3NextConfig, weight_builder: models::Qwen3NextModel::from_weights, wrap: LoadedModel::Qwen3Next } };
            Qwen35 => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            Qwen35VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Qwen3.5 VLM does not support adapter loading") };
            Qwen35Moe => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            Qwen35MoeVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Qwen3.5 VLM does not support adapter loading") };
            SenseNovaLoopVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("SenseNova Loop (sensenova_loop) does not support adapter loading") };
            AceMusicLM => { kind: Text, directory: Nonstandard, weight: None, adapter: Some("The ACE-Music language model does not support adapter loading") };
            Qwen4ExpVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Qwen3.8-Flash-Next (qwen4_exp) does not support adapter loading") };
            Gemma => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::GemmaModel::load, args: models::gemma::ModelArgs, weight_builder: models::GemmaModel::from_weights, wrap: LoadedModel::Gemma } };
            Gear => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::GearModel::load, args: models::gear::ModelArgs, weight_builder: models::GearModel::from_weights, wrap: LoadedModel::Gear } };
            Gemma2 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Gemma2Model::load, args: models::gemma2::ModelArgs, weight_builder: models::Gemma2Model::from_weights, wrap: LoadedModel::Gemma2 } };
            Gemma3 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Gemma3Model::load, args: models::gemma3::ModelArgs, weight_builder: models::Gemma3Model::from_weights, wrap: |m| LoadedModel::Gemma3(models::Gemma3Wrapper::new(m)) } };
            Gemma4 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Gemma4Model::load, args: models::gemma4::ModelArgs, weight_builder: models::Gemma4Model::from_weights, wrap: |m| LoadedModel::Gemma4(models::Gemma4Wrapper::new(m)) } };
            DiffusionGemma => { kind: Text, directory: Nonstandard, weight: None, adapter: Some("DiffusionGemma cannot be loaded with LoRA adapters yet") };
            Llada2Moe => { kind: Text, directory: Nonstandard, weight: None, adapter: Some("LLaDA-2 MoE cannot be loaded with LoRA adapters yet") };
            NemotronLabsDiffusion => { kind: Text, directory: Nonstandard, weight: None, adapter: Some("Nemotron-Labs-Diffusion cannot be loaded with LoRA adapters yet") };
            Gemma3VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Gemma3 VLM cannot be loaded with LoRA adapters yet") };
            Gemma4VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Gemma4 VLM cannot be loaded with LoRA adapters yet") };
            Gemma4Unified => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Gemma4 Unified cannot be loaded with LoRA adapters yet") };
            LlavaVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("LLaVA VLM cannot be loaded with LoRA adapters yet") };
            LlavaOnevisionVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("LLaVA-OneVision cannot be loaded with LoRA adapters yet") };
            GraniteVisionVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Granite Vision VLM cannot be loaded with LoRA adapters yet") };
            Granite4VisionVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Granite 4 Vision VLM cannot be loaded with LoRA adapters yet") };
            GraniteDoclingVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Granite for Docling VLM cannot be loaded with LoRA adapters yet") };
            DeepSeekOcrVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("DeepSeek-OCR VLM cannot be loaded with LoRA adapters yet") };
            DeepSeekOcr2VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("DeepSeek-OCR 2 VLM cannot be loaded with LoRA adapters yet") };
            UnlimitedOcrVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Unlimited-OCR VLM cannot be loaded with LoRA adapters yet") };
            DeepSeekVL2 => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("DeepSeek-VL2 cannot be loaded with LoRA adapters yet") };
            LlavaBunnyVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("LLaVA VLM cannot be loaded with LoRA adapters yet") };
            FastVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("FastVLM cannot be loaded with LoRA adapters yet") };
            Ernie45MoeVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("ERNIE-4.5 MoE VL cannot be loaded with LoRA adapters yet") };
            HunyuanVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Hunyuan-VL cannot be loaded with LoRA adapters yet") };
            AyaVisionVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Aya Vision VLM cannot be loaded with LoRA adapters yet") };
            PaliGemmaVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("PaliGemma VLM cannot be loaded with LoRA adapters yet") };
            PixtralVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Pixtral/Mistral3 VLM cannot be loaded with LoRA adapters yet") };
            Mistral3VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Pixtral/Mistral3 VLM cannot be loaded with LoRA adapters yet") };
            Qwen2VL => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Qwen2-VL cannot be loaded with LoRA adapters yet") };
            Qwen25VL => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Qwen VL models cannot be loaded with LoRA adapters yet") };
            Qwen3VL => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Qwen VL models cannot be loaded with LoRA adapters yet") };
            Qwen3VLMoe => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Qwen VL models cannot be loaded with LoRA adapters yet") };
            Qwen3OmniMoe => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Qwen VL models cannot be loaded with LoRA adapters yet") };
            CohereCompassVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Cohere Compass / North-Micro-Vision cannot be loaded with LoRA adapters yet") };
            PaddleOcrVL => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("PaddleOCR-VL cannot be loaded with LoRA adapters yet") };
            DotsOcrVL => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("dots.ocr cannot be loaded with LoRA adapters yet") };
            OxrVL => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("OXR cannot be loaded with LoRA adapters yet") };
            FalconOcrVL => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Falcon-OCR cannot be loaded with LoRA adapters yet") };
            JinaVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Jina VLM cannot be loaded with LoRA adapters yet") };
            Glm4v => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("GLM-4V cannot be loaded with LoRA adapters yet") };
            Glm4vMoe => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("GLM-4V MoE cannot be loaded with LoRA adapters yet") };
            Glm5NextVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("GLM-5 Next cannot be loaded with LoRA adapters yet") };
            GlmOcr => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("GLM-OCR cannot be loaded with LoRA adapters yet") };
            YoutuLLM => { kind: Text, directory: Nonstandard, weight: None, adapter: Some("Youtu-LLM does not support adapter loading; use load_model() instead") };
            YoutuVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Youtu-VL VLM does not support adapter loading; use load_model() instead") };
            InternVLChatVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("InternVL VLM does not support adapter loading; use load_model() instead") };
            InternVLHfVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("InternVL VLM does not support adapter loading; use load_model() instead") };
            LlmJpVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("LLM-jp-VL does not support adapter loading; use load_model() instead") };
            MageVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Mage-VL does not support adapter loading; use load_model() instead") };
            GotOcrVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("GOT-OCR 2.0 does not support adapter loading; use load_model() instead") };
            LocateAnythingVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("LocateAnything VLM does not support adapter loading; use load_model() instead") };
            KimiVL => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Kimi-VL VLM does not support adapter loading; use load_model() instead") };
            KimiK25 => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Kimi-VL 2.5 VLM does not support adapter loading; use load_model() instead") };
            SmolVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("SmolVLM VLM does not support adapter loading; use load_model() instead") };
            Idefics2 => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Idefics2 VLM does not support adapter loading; use load_model() instead") };
            Lfm2VL => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("LFM2-VL VLM does not support adapter loading; use load_model() instead") };
            Plamo2VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("PLaMo 2.1 VL does not support adapter loading; use load_model() instead") };
            MiniCPMOVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("MiniCPM-o VLM does not support adapter loading; use load_model() instead") };
            MiniCPMV46VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("MiniCPM-V 4.6 VLM does not support adapter loading; use load_model() instead") };
            MiniCPMV47VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("MiniCPM-V 4.7 VLM does not support adapter loading; use load_model() instead") };
            MiniCPMOcrVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("MiniCPM-OCR VLM does not support adapter loading; use load_model() instead") };
            Moondream3VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Moondream3 VLM does not support adapter loading; use load_model() instead") };
            Moondream2VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Moondream2 VLM does not support adapter loading; use load_model() instead") };
            Florence2VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Florence-2 does not support adapter loading; use load_model() instead") };
            NemotronParseVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Nemotron-Parse does not support adapter loading; use load_model() instead") };
            NemotronParseV35VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Nemotron 3.5 Parse does not support adapter loading; use load_model() instead") };
            NemotronVoiceChat => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Nemotron VoiceChat does not support adapter loading; use load_model() instead") };
            GptOss => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::GptOssModel::load, args: models::gpt_oss::ModelArgs, weight_builder: models::GptOssModel::from_weights, wrap: |m| LoadedModel::GptOss(models::GptOssWrapper::new(m)) } };
            Qwen2Moe => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Qwen2MoeModel::load, args: models::qwen2_moe::ModelArgs, weight_builder: models::Qwen2MoeModel::from_weights, wrap: LoadedModel::Qwen2Moe } };
            Gemma3n => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            Gemma3nVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Gemma3n VLM cannot be loaded with LoRA adapters yet") };
            Phi => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::PhiModel::load, args: models::phi::ModelArgs, weight_builder: models::PhiModel::from_weights, wrap: LoadedModel::Phi } };
            Phixtral => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::PhixtralModel::load, args: models::phixtral::ModelArgs, weight_builder: models::PhixtralModel::from_weights, wrap: LoadedModel::Phixtral } };
            Phi3 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Phi3Model::load, args: models::phi3::ModelArgs, weight_builder: models::Phi3Model::from_weights, wrap: LoadedModel::Phi3 } };
            Phi4MMVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Phi4MM VLM does not support adapter loading; use load_model() instead") };
            Phi4SigLipVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Phi4-SigLIP VLM does not support adapter loading; use load_model() instead") };
            Phi3VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Phi3V VLM does not support adapter loading; use load_model() instead") };
            MolmoVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Molmo VLM does not support adapter loading; use load_model() instead") };
            Molmo2VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Molmo2 VLM does not support adapter loading; use load_model() instead") };
            MolmoPointVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Molmo-Point VLM does not support adapter loading; use load_model() instead") };
            Phi3Small => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Phi3SmallModel::load, args: models::phi3small::ModelArgs, weight_builder: models::Phi3SmallModel::from_weights, wrap: LoadedModel::Phi3Small } };
            PhiMoe => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::PhiMoeModel::load, args: models::phimoe::ModelArgs, weight_builder: models::PhiMoeModel::from_weights, wrap: LoadedModel::PhiMoe } };
            MiniMax => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::MiniMaxModel::load, args: models::minimax::ModelArgs, weight_builder: models::MiniMaxModel::from_weights, wrap: LoadedModel::MiniMax } };
            MiniMaxM3 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::MiniMaxM3Model::load, args: models::minimax_m3::ModelArgs, weight_builder: models::MiniMaxM3Model::from_weights, wrap: LoadedModel::MiniMaxM3 } };
            MiniMaxM3VL => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("MiniMax-M3-VL cannot be loaded with LoRA adapters yet") };
            MuseGlimmer => { kind: Text, directory: Nonstandard, weight: None, adapter: Some("Muse Glimmer cannot be loaded with LoRA adapters yet") };
            MuseGlimmerVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Muse Glimmer VLM cannot be loaded with LoRA adapters yet") };
            Mixtral => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::MixtralModel::load, args: models::mixtral::ModelArgs, weight_builder: models::MixtralModel::build_with_experts, wrap: LoadedModel::Mixtral } };
            Dbrx => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::DbrxModel::load, args: models::dbrx::ModelArgs, weight_builder: models::DbrxModel::build_with_experts, wrap: LoadedModel::Dbrx } };
            OLMoE => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::OlmoeModel::load, args: models::olmoe::ModelArgs, weight_builder: models::OlmoeModel::build_with_experts, wrap: LoadedModel::OLMoE } };
            DeepSeek => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::DeepSeekModel::load, args: models::deepseek::ModelArgs, weight_builder: models::DeepSeekModel::from_weights, wrap: LoadedModel::DeepSeek } };
            DeepSeekV2 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::DeepSeekV2Model::load, args: models::deepseek_v2::ModelArgs, weight_builder: models::DeepSeekV2Model::from_weights, wrap: LoadedModel::DeepSeekV2 } };
            DeepSeekV3 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::DeepSeekV3Model::load, args: models::deepseek_v3::DeepSeekV3Config, weight_builder: models::DeepSeekV3Model::from_weights, wrap: LoadedModel::DeepSeekV3 } };
            DeepSeekV32 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::DeepSeekV32Model::load, args: models::deepseek_v32::ModelArgs, weight_builder: models::DeepSeekV32Model::from_weights, wrap: LoadedModel::DeepSeekV32 } };
            HyV4 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::HyV4Model::load, args: models::hy_v4::HyV4Config, weight_builder: models::HyV4Model::from_weights, wrap: LoadedModel::HyV4 } };
            DeepSeekV4 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::DeepSeekV4Model::load, args: models::deepseek_v4::ModelArgs, weight_builder: models::DeepSeekV4Model::from_weights, wrap: LoadedModel::DeepSeekV4 } };
            DeepSeekV41 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::DeepSeekV41Model::load, args: models::deepseek_v41::ModelArgs, weight_builder: models::DeepSeekV41Model::from_weights, wrap: LoadedModel::DeepSeekV41 } };
            DeepSeekV41VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("DeepSeek-V4.1 VLM cannot be loaded with LoRA adapters yet") };
            Xing40 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Xing40Model::load, args: models::xing4_0::Xing40Config, weight_builder: models::Xing40Model::from_weights, wrap: LoadedModel::Xing40 } };
            Dots1 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Dots1Model::load, args: models::dots1::ModelArgs, weight_builder: models::Dots1Model::from_weights, wrap: LoadedModel::Dots1 } };
            Cohere => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::CohereModel::load, args: models::cohere::ModelArgs, weight_builder: models::CohereModel::from_weights, wrap: LoadedModel::Cohere } };
            Cohere2 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Cohere2Model::load, args: models::cohere2::Cohere2Config, weight_builder: models::Cohere2Model::from_weights, wrap: LoadedModel::Cohere2 } };
            Cohere2Moe => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Cohere2MoeModel::load, args: models::cohere2_moe::Cohere2MoeConfig, weight_builder: models::Cohere2MoeModel::from_weights, wrap: LoadedModel::Cohere2Moe } };
            InternLM2 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::InternLM2Model::load, args: models::internlm2::ModelArgs, weight_builder: models::InternLM2Model::from_weights, wrap: LoadedModel::InternLM2 } };
            InternLM3 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::InternLM3Model::load, args: models::internlm3::ModelArgs, weight_builder: models::InternLM3Model::from_weights, wrap: LoadedModel::InternLM3 } };
            Baichuan => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::BaichuanModel::load, args: models::baichuan::BaichuanConfig, weight_builder: models::BaichuanModel::from_weights, wrap: LoadedModel::Baichuan } };
            Glm => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::GlmModel::load, args: models::glm::ModelArgs, weight_builder: models::GlmModel::from_weights, wrap: LoadedModel::Glm } };
            Glm4 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Glm4Model::load, args: models::glm4::ModelArgs, weight_builder: models::Glm4Model::from_weights, wrap: LoadedModel::Glm4 } };
            Glm4Moe => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Glm4MoeModel::load, args: models::glm4_moe::ModelArgs, weight_builder: models::Glm4MoeModel::from_weights, wrap: LoadedModel::Glm4Moe } };
            Glm4MoeLite => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Glm4MoeLiteModel::load, args: models::glm4_moe_lite::ModelArgs, weight_builder: models::Glm4MoeLiteModel::from_weights, wrap: LoadedModel::Glm4MoeLite } };
            GlmMoeDsa => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::GlmMoeDsaModel::load, args: models::glm_moe_dsa::ModelArgs, weight_builder: models::GlmMoeDsaModel::from_weights, wrap: LoadedModel::GlmMoeDsa } };
            Ernie45 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Ernie45Model::load, args: models::ernie4_5::ModelArgs, weight_builder: models::Ernie45Model::from_weights, wrap: LoadedModel::Ernie45 } };
            Ernie45Moe => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Ernie45MoeModel::load, args: models::ernie4_5_moe::ModelArgs, weight_builder: models::Ernie45MoeModel::from_checkpoint_weights, wrap: LoadedModel::Ernie45Moe } };
            HunyuanMoe => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::HunyuanMoeModel::load, args: models::hunyuan_moe::ModelArgs, weight_builder: models::HunyuanMoeModel::from_weights, wrap: LoadedModel::HunyuanMoe } };
            HunyuanV1Dense => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::HunyuanV1DenseModel::load, args: models::hunyuan_v1_dense::ModelArgs, weight_builder: models::HunyuanV1DenseModel::from_weights, wrap: LoadedModel::HunyuanV1Dense } };
            MiMo => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::MiMoModel::load, args: models::mimo::ModelArgs, weight_builder: models::MiMoModel::from_weights, wrap: LoadedModel::MiMo } };
            MiMoV2Flash => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::MiMoV2FlashModel::load, args: models::mimo_v2_flash::ModelArgs, weight_builder: models::MiMoV2FlashModel::from_weights, wrap: LoadedModel::MiMoV2Flash } };
            MiMoV2VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("MiMo-V2 VLM does not support adapter loading; use load_model() instead") };
            BailingMoe => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::BailingMoeModel::load, args: models::bailing_moe::ModelArgs, weight_builder: models::BailingMoeModel::from_weights, wrap: LoadedModel::BailingMoe } };
            BailingMoeLinear => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::BailingMoeLinearModel::load, args: models::bailing_moe_linear::ModelArgs, weight_builder: models::BailingMoeLinearModel::from_weights, wrap: LoadedModel::BailingMoeLinear } };
            BailingHybrid => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::BailingHybridModel::load, args: models::bailing_hybrid::ModelArgs, weight_builder: models::BailingHybridModel::from_weights, wrap: LoadedModel::BailingHybrid } };
            BailingMoeV3 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::BailingMoeV3Model::load, args: models::bailing_moe_v3::ModelArgs, weight_builder: models::BailingMoeV3Model::from_weights, wrap: LoadedModel::BailingMoeV3 } };
            Omoikane => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::OmoikaneModel::load, args: models::omoikane::ModelArgs, weight_builder: models::OmoikaneModel::from_weights, wrap: LoadedModel::Omoikane } };
            Klear => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::KlearModel::load, args: models::klear::ModelArgs, weight_builder: models::KlearModel::from_weights, wrap: LoadedModel::Klear } };
            Plamo3 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Plamo3Model::load, args: models::plamo3::ModelArgs, weight_builder: models::Plamo3Model::from_weights, wrap: LoadedModel::Plamo3 } };
            Kolibri1 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Kolibri1Model::load, args: models::kolibri1::ModelArgs, weight_builder: models::Kolibri1Model::from_weights, wrap: LoadedModel::Kolibri1 } };
            Spark25 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Spark25Model::load, args: models::spark2_5::ModelArgs, weight_builder: models::Spark25Model::from_weights, wrap: LoadedModel::Spark25 } };
            Afmoe => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::AfmoeModel::load, args: models::afmoe::ModelArgs, weight_builder: models::AfmoeModel::from_weights, wrap: LoadedModel::Afmoe } };
            Arcee => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::ArceeModel::load, args: models::arcee::ArceeConfig, weight_builder: models::ArceeModel::from_weights, wrap: LoadedModel::Arcee } };
            Apertus => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::ApertusModel::load, args: models::apertus::ModelArgs, weight_builder: models::ApertusModel::from_weights, wrap: LoadedModel::Apertus } };
            SeedOss => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::SeedOssModel::load, args: models::seed_oss::ModelArgs, weight_builder: models::SeedOssModel::from_weights, wrap: LoadedModel::SeedOss } };
            Granite => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::GraniteModel::load, args: models::granite::ModelArgs, weight_builder: models::GraniteModel::from_weights, wrap: LoadedModel::Granite } };
            GraniteMoe => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::GraniteMoeModel::load, args: models::granitemoe::ModelArgs, weight_builder: models::GraniteMoeModel::from_weights, wrap: LoadedModel::GraniteMoe } };
            BitNet => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::BitNetModel::load, args: models::bitnet::BitNetConfig, weight_builder: models::BitNetModel::from_weights, wrap: LoadedModel::BitNet } };
            ExaOne => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::ExaOneModel::load, args: models::exaone::ExaOneConfig, weight_builder: models::ExaOneModel::from_weights, wrap: LoadedModel::ExaOne } };
            ExaOne4 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::ExaOne4Model::load, args: models::exaone4::ModelArgs, weight_builder: models::ExaOne4Model::from_weights, wrap: |m| LoadedModel::ExaOne4(models::ExaOne4Wrapper::new(m)) } };
            ExaOneMoe => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::ExaoneMoeModel::load, args: models::exaone_moe::ModelArgs, weight_builder: models::ExaoneMoeModel::from_weights, wrap: LoadedModel::ExaOneMoe } };
            SolarOpen => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::SolarOpenModel::load, args: models::solar_open::ModelArgs, weight_builder: models::SolarOpenModel::from_weights, wrap: LoadedModel::SolarOpen } };
            Olmo => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::OlmoModel::load, args: models::olmo::ModelArgs, weight_builder: models::OlmoModel::from_weights, wrap: LoadedModel::Olmo } };
            Olmo2 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::OLMo2Model::load, args: models::olmo2::ModelArgs, weight_builder: models::OLMo2Model::from_weights, wrap: LoadedModel::Olmo2 } };
            Olmo3 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::OLMo3Model::load, args: models::olmo3::OLMo3Config, weight_builder: models::OLMo3Model::from_weights, wrap: LoadedModel::Olmo3 } };
            OlmoHybrid => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::OlmoHybridModel::load, args: models::olmo_hybrid::OlmoHybridConfig, weight_builder: models::OlmoHybridModel::from_weights, wrap: LoadedModel::OlmoHybrid } };
            OpenElm => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::OpenElmModel::load, args: models::openelm::ModelArgs, weight_builder: models::OpenElmModel::from_weights, wrap: LoadedModel::OpenElm } };
            Gpt2 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Gpt2Model::load, args: models::gpt2::ModelArgs, weight_builder: models::Gpt2Model::from_weights, wrap: LoadedModel::Gpt2 } };
            GptBigCode => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::GptBigCodeModel::load, args: models::gpt_bigcode::ModelArgs, weight_builder: models::GptBigCodeModel::from_weights, wrap: LoadedModel::GptBigCode } };
            NanoChat => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::NanoChatModel::load, args: models::nanochat::ModelArgs, weight_builder: models::NanoChatModel::from_weights, wrap: LoadedModel::NanoChat } };
            Talkie => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::TalkieModel::load, args: models::talkie::ModelArgs, weight_builder: models::TalkieModel::from_weights, wrap: LoadedModel::Talkie } };
            Nanbeige => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::NanbeigeModel::load, args: models::nanbeige::ModelArgs, weight_builder: models::NanbeigeModel::from_weights, wrap: LoadedModel::Nanbeige } };
            GptJ => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::GptJModel::load, args: models::gptj::GptJConfig, weight_builder: models::GptJModel::from_weights, wrap: LoadedModel::GptJ } };
            GptNeoX => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::GptNeoxModel::load, args: models::gpt_neox::ModelArgs, weight_builder: models::GptNeoxModel::from_weights, wrap: LoadedModel::GptNeoX } };
            Lille130m => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Lille130mModel::load, args: models::lille_130m::ModelArgs, weight_builder: models::Lille130mModel::from_weights, wrap: LoadedModel::Lille130m } };
            Helium => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::HeliumModel::load, args: models::helium::ModelArgs, weight_builder: models::HeliumModel::from_weights, wrap: LoadedModel::Helium } };
            K2Horizon => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::k2_horizon::load, args: models::k2_horizon::K2HorizonConfig, weight_builder: models::k2_horizon::from_weights, wrap: LoadedModel::Llama } };
            TeleChat3 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::TeleChat3Model::load, args: models::telechat3::ModelArgs, weight_builder: models::TeleChat3Model::from_weights, wrap: LoadedModel::TeleChat3 } };
            StarCoder2 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::StarCoder2Model::load, args: models::starcoder2::StarCoder2Config, weight_builder: models::StarCoder2Model::from_weights, wrap: LoadedModel::StarCoder2 } };
            Mellum => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::MellumModel::load, args: models::mellum::ModelArgs, weight_builder: models::MellumModel::from_weights, wrap: |m| LoadedModel::Mellum(models::MellumWrapper::new(m)) } };
            Flint => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::flint::load, args: models::flint::ModelArgs, weight_builder: models::flint::from_weights, wrap: |m| LoadedModel::Flint(models::LagunaWrapper::new(m)) } };
            Laguna => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::LagunaModel::load, args: models::laguna::ModelArgs, weight_builder: models::LagunaModel::from_weights, wrap: |m| LoadedModel::Laguna(models::LagunaWrapper::new(m)) } };
            Limite => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::LimiteModel::load, args: models::limite::ModelArgs, weight_builder: models::LimiteModel::from_weights, wrap: |m| LoadedModel::Limite(models::LimiteWrapper::new(m)) } };
            Ricursive => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::RicursiveModel::load, args: models::ricursive::ModelArgs, weight_builder: models::RicursiveModel::from_weights, wrap: |m| LoadedModel::Ricursive(models::RicursiveWrapper::new(m)) } };
            MiniCPM => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::MiniCPMModel::load, args: models::minicpm::ModelArgs, weight_builder: models::MiniCPMModel::from_weights, wrap: LoadedModel::MiniCPM } };
            MiniCPM3 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::MiniCPM3Model::load, args: models::minicpm3::ModelArgs, weight_builder: models::MiniCPM3Model::from_weights, wrap: LoadedModel::MiniCPM3 } };
            MiniCPM5Moe => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::MiniCPM5MoeModel::load, args: models::minicpm5_moe::ModelArgs, weight_builder: models::MiniCPM5MoeModel::from_weights, wrap: LoadedModel::MiniCPM5Moe } };
            StableLM => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::StableLMModel::load, args: models::stablelm::ModelArgs, weight_builder: models::StableLMModel::from_weights, wrap: LoadedModel::StableLM } };
            SmolLM3 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::SmolLM3Model::load, args: models::smollm3::ModelArgs, weight_builder: models::SmolLM3Model::from_weights, wrap: LoadedModel::SmolLM3 } };
            Ministral3 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Ministral3Model::load, args: models::ministral3::ModelArgs, weight_builder: models::Ministral3Model::from_weights, wrap: |m| LoadedModel::Ministral3(models::Ministral3Wrapper::new(m)) } };
            Mistral3 => { kind: Text, directory: Mistral3Dynamic, weight: Some(WeightLoadRoute::LlamaFamily), adapter: None };
            Mistral4 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Mistral4Model::load, args: models::mistral4::Mistral4Config, weight_builder: models::Mistral4Model::from_weights, wrap: LoadedModel::Mistral4 } };
            Nemotron => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::NemotronModel::load, args: models::nemotron::ModelArgs, weight_builder: models::NemotronModel::from_weights, wrap: LoadedModel::Nemotron } };
            Mamba => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            Mamba2 => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            Jamba => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            FalconH1 => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            Lfm2 => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            Lfm3 => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            Lfm3VL => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("LFM3-VL VLM does not support adapter loading; use load_model() instead") };
            Lfm3Audio => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            Lfm3Omni => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("LFM3-Omni does not support adapter loading; use load_model() instead") };
            Lfm2Moe => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            Inkling => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            InklingVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Inkling VLM cannot be loaded with LoRA adapters yet") };
            Inkling2VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Inkling 2 cannot be loaded with LoRA adapters yet") };
            Plamo2 => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            GraniteMoeHybrid => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            NemotronH => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            NemotronHNanoOmniVLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Nemotron H Nano Omni VLM does not support adapter loading; use load_model() instead") };
            NemotronNAS => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            KimiLinear => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            KimiK3 => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            Raon1Mini => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Raon1MiniModel::load, args: models::raon1_mini::Raon1MiniConfig, weight_builder: models::Raon1MiniModel::from_checkpoint_weights, wrap: LoadedModel::Raon1Mini } };
            Raon1Nano => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Raon1MiniModel::load, args: models::raon1_mini::Raon1MiniConfig, weight_builder: models::Raon1MiniModel::from_checkpoint_weights, wrap: LoadedModel::Raon1Nano } };
            Mistral5 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::mistral5::Mistral5Model::load, args: models::mistral5::Mistral5Config, weight_builder: models::mistral5::Mistral5Model::from_weights, wrap: LoadedModel::Mistral5 } };
            KimiK3VLM => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Kimi K3 VLM does not support adapter loading; use load_model() instead") };
            LongcatFlash => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            LongcatFlashNgram => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            LongcatFlashSparse => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            Step3p5 => { kind: Text, directory: ConfigBacked, weight: Some(WeightLoadRoute::ConfigBacked), adapter: None, config_backed: { dir_loader: models::Step3p5Model::load, args: models::step3p5::Step3p5Config, weight_builder: models::Step3p5Model::from_weights, wrap: LoadedModel::Step3p5 } };
            Step3p7 => { kind: Vlm, directory: Vlm, weight: None, adapter: Some("Step-3.7 cannot be loaded with LoRA adapters yet") };
            Rwkv7 => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            RecurrentGemma => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            Z1t => { kind: Text, directory: Nonstandard, weight: Some(WeightLoadRoute::Special), adapter: None };
            Whisper => { kind: Text, directory: Nonstandard, weight: None, adapter: Some("Whisper ASR checkpoints are served through the /v1/audio/* endpoints, not text generation or adapter loading") };
            Kokoro => { kind: Text, directory: Nonstandard, weight: None, adapter: Some("Kokoro TTS checkpoints are served through the /v1/audio/speech endpoint, not text generation or adapter loading") };
            // Embedding families (epic #1348). Each family sub-issue supplies its
            // constructor in `crate::embeddings::loader`; the registration here
            // keeps every loader and adapter path pointing at /v1/embeddings.
            Bert => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("BERT is an embedding model served through /v1/embeddings; adapters are not supported") };
            XlmRoberta => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("XLM-RoBERTa is an embedding model served through /v1/embeddings; adapters are not supported") };
            ModernBert => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("ModernBERT is an embedding model served through /v1/embeddings; adapters are not supported") };
            SiglipText => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("SigLIP text is an embedding model served through /v1/embeddings; adapters are not supported") };
            Gemma3Embedding => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("EmbeddingGemma is an embedding model served through /v1/embeddings; adapters are not supported") };
    EmbeddingGemma2 => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("EmbeddingGemma 2 is an embedding model served through /v1/embeddings; adapters are not supported") };
            Qwen3Embedding => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("Qwen3-Embedding is an embedding model served through /v1/embeddings; adapters are not supported") };
            MistralContrastive => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("Mistral Multimodal Embed is an embedding model served through /v1/embeddings; adapters are not supported") };
            GraniteEmbeddingVision => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("Granite Embedding Vision R2 is an embedding model served through /v1/embeddings; adapters are not supported") };
            Qwen3VLEmbedding => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("Qwen3-VL-Embedding is an embedding model served through /v1/embeddings; adapters are not supported") };
            Lfm2Embedding => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("LFM2 bidirectional embedding is an embedding model served through /v1/embeddings; adapters are not supported") };
            Ministral3Embedding => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("Ministral3 bidirectional embedding is an embedding model served through /v1/embeddings; adapters are not supported") };
            LlamaBidirec => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("Llama bidirectional embedding is an embedding model served through /v1/embeddings; adapters are not supported") };
            LlamaNemotronVLEmbedding => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("Llama-Nemotron-VL embedding is an embedding model served through /v1/embeddings; adapters are not supported") };
            ColIdefics3 => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("ColIdefics3 is an embedding model served through /v1/embeddings; adapters are not supported") };
            ColQwen25 => { kind: Embedding, directory: Nonstandard, weight: None, adapter: Some("ColQwen2.5 is an embedding model served through /v1/embeddings; adapters are not supported") };
            // Rerankers (#1356). The generative rerankers reuse the Qwen3 and
            // Qwen3-VL registrations because their checkpoints are ordinary
            // causal exports; only the one-label cross-encoder is detectable
            // from `config.json` alone and therefore gets its own variant.
            SequenceClassifier => { kind: Reranker, directory: Nonstandard, weight: None, adapter: Some("A sequence-classification cross-encoder is a reranker served through /v1/rerank; adapters are not supported") };
        }
    };
}

macro_rules! descriptor_match {
    ($( $variant:ident => { kind: $kind:ident, directory: $directory:ident, weight: $weight:expr, adapter: $adapter:expr $(, config_backed: { dir_loader: $dir_loader:path, args: $args_ty:ty, weight_builder: $weight_builder:path, wrap: $wrap:expr })? }; )*) => {
        pub(crate) fn static_model_descriptor(model_type: ModelType) -> StaticModelDescriptor {
            match model_type {
                $(
                    ModelType::$variant => StaticModelDescriptor {
                        model_type,
                        kind: ModelKind::$kind,
                        directory_family: DirectoryRouteFamily::$directory,
                        adapter_weight_route: $weight,
                        adapter_unsupported_message: $adapter,
                    },
                )*
            }
        }
    };
}

for_each_model_registration!(descriptor_match);
pub(crate) use for_each_model_registration;

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn has_config_backed_registration(model_type: ModelType) -> bool {
    is_config_backed_model_type(model_type)
}

pub(crate) fn is_ministral3_config(config: &serde_json::Value) -> bool {
    config
        .get("text_config")
        .and_then(|tc| tc.get("model_type"))
        .and_then(|mt| mt.as_str())
        .map(|mt| mt == "ministral3")
        .unwrap_or(false)
}

pub(crate) fn is_mistral4_config(config: &serde_json::Value) -> bool {
    config
        .get("text_config")
        .and_then(|tc| tc.get("model_type"))
        .and_then(|mt| mt.as_str())
        .map(|mt| mt == "mistral4")
        .unwrap_or(false)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn is_vlm_model_type(model_type: ModelType) -> bool {
    static_model_descriptor(model_type).kind == ModelKind::Vlm
}

/// `true` for every family served through `/v1/embeddings` rather than the
/// text-generation loader.
pub(crate) fn is_embedding_model_type(model_type: ModelType) -> bool {
    static_model_descriptor(model_type).kind == ModelKind::Embedding
}

/// `true` for every family served through `/v1/rerank` rather than the
/// text-generation loader.
pub(crate) fn is_reranker_model_type(model_type: ModelType) -> bool {
    static_model_descriptor(model_type).kind == ModelKind::Reranker
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn is_config_backed_model_type(model_type: ModelType) -> bool {
    static_model_descriptor(model_type).directory_family == DirectoryRouteFamily::ConfigBacked
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn is_nonstandard_model_type(model_type: ModelType) -> bool {
    static_model_descriptor(model_type).directory_family == DirectoryRouteFamily::Nonstandard
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn adapter_loading_unsupported_message(model_type: ModelType) -> Option<&'static str> {
    static_model_descriptor(model_type).adapter_unsupported_message
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn is_special_weight_model_type(model_type: ModelType) -> bool {
    static_model_descriptor(model_type).adapter_weight_route == Some(WeightLoadRoute::Special)
}

pub(crate) fn model_capabilities(model_type: ModelType) -> ModelCapabilities {
    let descriptor = static_model_descriptor(model_type);
    ModelCapabilities {
        kind: descriptor.kind,
        adapter_unsupported_message: descriptor.adapter_unsupported_message,
    }
}

pub(crate) fn directory_load_route(
    model_type: ModelType,
    config: Option<&serde_json::Value>,
) -> Result<DirectoryLoadRoute> {
    let descriptor = static_model_descriptor(model_type);
    Ok(match descriptor.directory_family {
        DirectoryRouteFamily::Mistral3Dynamic => {
            if config.is_some_and(is_ministral3_config) {
                DirectoryLoadRoute::Mistral3TextWrapper
            } else if config.is_some_and(is_mistral4_config) {
                DirectoryLoadRoute::Mistral3Mistral4Wrapper
            } else {
                DirectoryLoadRoute::Mistral3LlamaFallback
            }
        }
        DirectoryRouteFamily::Vlm => DirectoryLoadRoute::Vlm,
        DirectoryRouteFamily::Nonstandard => DirectoryLoadRoute::Nonstandard,
        DirectoryRouteFamily::ConfigBacked => DirectoryLoadRoute::ConfigBacked,
    })
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn weight_load_route(model_type: ModelType) -> Result<WeightLoadRoute> {
    static_model_descriptor(model_type)
        .adapter_weight_route
        .ok_or_else(|| anyhow::anyhow!("Missing weight loader for model type: {:?}", model_type))
}

pub(crate) fn model_load_policy(
    model_type: ModelType,
    config: Option<&serde_json::Value>,
) -> Result<ModelLoadPolicy> {
    let descriptor = static_model_descriptor(model_type);
    let capabilities = model_capabilities(model_type);
    let directory_route = directory_load_route(model_type, config)?;
    let weight_route = if capabilities.adapter_unsupported_message.is_some() {
        None
    } else {
        descriptor.adapter_weight_route
    };

    Ok(ModelLoadPolicy {
        descriptor,
        capabilities,
        directory_route,
        weight_route,
    })
}
