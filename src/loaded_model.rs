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

//! Unified loaded-model storage and capability dispatch.
//!
//! `LoadedModel` is the control-plane bridge between model loading and runtime
//! execution. New model variants are stored here once, then exposed through a
//! small set of dispatch/capability helpers instead of ad hoc matches in CLI,
//! server, or multimodal code.
//!
//! Responsibilities:
//! - store every loaded text/VLM family in one enum
//! - forward `LanguageModel` methods through centralized macros
//! - expose capability-oriented helpers used by multimodal paths
//!
//! Rationale:
//! - keep model-family wiring explicit and exhaustively matchable
//! - expose stable control-plane capabilities without erasing family identity
//! - centralize the retest surface for new model variants
//!
//! When adding a new variant, update the dispatch macros below before adding
//! any one-off match blocks elsewhere.

use crate::{models, vision};
use mlxcel_core::UniquePtr;
use mlxcel_core::generate::LanguageModel;

/// Model wrapper that holds any model implementing LanguageModel
///
/// For sliding window models (Gemma3, ExaOne4, Ministral3), we use wrapper types
/// that manage their internal cache state since they require mixed cache types.
pub enum LoadedModel {
    Llama(models::Llama3Model),
    PipelineLlama(crate::distributed::pipeline::PipelineServerModel),
    TensorParallelLlama(crate::distributed::TensorParallelLlamaModel),
    TensorParallelQwen3(crate::distributed::TensorParallelQwen3Model),
    TensorParallelQwen3Moe(crate::distributed::TensorParallelQwen3MoeModel),
    TensorParallelQwen35(crate::distributed::TensorParallelQwen35Model),
    TensorParallelGemma3(crate::distributed::TensorParallelGemma3Model),
    TensorParallelGemma4(crate::distributed::TensorParallelGemma4Model),
    TensorParallelErnie45(crate::distributed::TensorParallelErnie45Model),
    TensorParallelHunyuanV1Dense(crate::distributed::TensorParallelHunyuanV1DenseModel),
    Llama4(models::Llama4Wrapper),
    Qwen2(models::Qwen2Model),
    Qwen3(models::Qwen3Model),
    Qwen3Moe(models::Qwen3MoeModel),
    Qwen3Next(models::Qwen3NextModel),
    Qwen35(models::Qwen35Model),
    Qwen35VLM(vision::Qwen35VLModel),
    Qwen35Moe(models::Qwen35Model),
    Qwen35MoeVLM(vision::Qwen35VLModel),
    Qwen4ExpVLM(vision::Qwen4ExpVLModel),
    /// SenseNova-Loop (`sensenova_loop`, #3217): the Qwen 3.5 VLM wrapper
    /// over a looped, mHC-routed text decoder. A variant of its own so every
    /// MTP / DFlash / tensor-parallel arm keyed on `Qwen35VLM` leaves it out.
    SenseNovaLoopVLM(vision::Qwen35VLModel),
    /// ACE-Music's language model (#3938): the Qwen 3.5 text decoder with a
    /// looped plan installed. Its own variant so the speculative arms matched
    /// on `Qwen35` never take it.
    AceMusicLM(models::Qwen35Model),
    Qwen2Moe(models::Qwen2MoeModel),
    Gemma(models::GemmaModel),
    Gemma2(models::Gemma2Model),
    // Sliding window models use wrappers that implement LanguageModel
    Gemma3(models::Gemma3Wrapper),
    Gemma4(models::Gemma4Wrapper),
    /// DiffusionGemma block-diffusion text model (issue #217). The CLI
    /// routes this family to the diffusion engine before the autoregressive
    /// loop; the server rejects it (phase 3).
    DiffusionGemma(models::DiffusionGemmaModel),
    /// LLaDA-2 MoE masked-diffusion text model (issue #546). Like
    /// DiffusionGemma it is a model-owned batch-1 block generator; the CLI and
    /// server route it to the shared diffusion worker loop.
    Llada2Moe(models::Llada2MoeModel),
    /// Nemotron-Labs-Diffusion (`nemotron_labs_diffusion`). Decodes
    /// autoregressively through its Ministral 3 decoder (the dispatch below
    /// forwards to it); `mlxcel generate --generation-mode diffusion` runs
    /// the model-owned block-diffusion loop instead.
    NemotronLabsDiffusion(models::NemotronLabsDiffusionModel),
    // Vision-language models
    Gemma3VLM(vision::VisionLanguageModel),
    Gemma4VLM(vision::Gemma4VLModel),
    Gemma4Unified(vision::Gemma4UnifiedModel),
    Llama4VLM(vision::VisionLanguageModel),
    /// Llama 3.2 Vision (`mllama`): tiled ViT + gated cross-attention.
    MllamaVLM(vision::MllamaVLModel),
    LlavaVLM(vision::VisionLanguageModel),
    FastVLM(vision::VisionLanguageModel),
    Ernie45MoeVLM(vision::ernie4_5_moe_vl::Ernie45MoeVlModel),
    HunyuanVLM(vision::hunyuan_vl::HunyuanVlModel),
    MiniMaxM3VL(vision::MiniMaxM3VlModel),
    MuseGlimmer(models::MuseGlimmerTextWrapper),
    MuseGlimmerVLM(vision::MuseGlimmerVlmModel),
    InklingVLM(vision::InklingVlModel),
    Inkling2VLM(vision::Inkling2VlModel),
    LlavaOnevisionVLM(vision::LlavaOnevisionVLModel),
    GraniteVisionVLM(vision::GraniteVisionVLModel),
    Granite4VisionVLM(vision::Granite4VisionVLModel),
    GraniteDoclingVLM(vision::GraniteDoclingVlModel),
    DeepSeekOcrVLM(vision::deepseekocr::DeepSeekOcrVlModel),
    DeepSeekOcr2VLM(vision::deepseekocr_2::DeepSeekOcr2VlModel),
    UnlimitedOcrVLM(vision::unlimited_ocr::UnlimitedOcrVlModel),
    DeepSeekVL2(vision::deepseek_vl2::DeepSeekVl2VlModel),
    Qwen2VL(vision::Qwen2VLModel),
    Qwen25VL(vision::Qwen25VLModel),
    Qwen3VL(vision::Qwen3VLModel),
    Qwen3VLMoe(vision::Qwen3VLMoeModel),
    CohereCompassVLM(vision::CohereCompassModel),
    Qwen3OmniMoe(vision::qwen3_omni_moe::Qwen3OmniMoeModel),
    PaddleOcrVL(vision::PaddleOcrVlModel),
    Step3p7VL(vision::Step3p7VlModel),
    DotsOcrVL(vision::DotsOcrVlModel),
    OxrVL(vision::OxrVlModel),
    FalconOcrVL(vision::FalconOcrVlModel),
    JinaVLM(vision::JinaVlmModel),
    Glm4v(vision::Glm4vModel),
    Glm4vMoe(vision::Glm4vMoeModel),
    GlmOcr(vision::GlmOcrModel),
    /// Text-only Youtu-LLM: the same MLA decoder `YoutuVL` runs as its text
    /// tower, loaded on its own from a checkpoint with no vision weights.
    YoutuLLM(models::youtu_vl_lm::YoutuLanguageModel),
    YoutuVL(vision::YoutuVLModel),
    InternVLChatVLM(vision::InternVLChatVLM),
    /// LLM-jp-VL (`llmjpvl`): SigLIP2 tower + pixel-shuffle `mlp1` + a Llama
    /// (llm-jp-4-vl-9B) or Qwen3 (Jagle-VL-2.2B) decoder.
    LlmJpVL(vision::LlmJpVlModel),
    /// GOT-OCR 2.0 (`GOT`): SAM ViT-B tower + linear projector + Qwen2-0.5B.
    GotOcrVLM(vision::GotOcrVlModel),
    /// Nemotron 3.5 Parse (C-RADIOv4 visual prefix and causal GQA decoder).
    NemotronParseV35VLM(vision::NemotronParseV35VlModel),
    /// Mage-VL (`mage_vl`): Mage-ViT tower + 2x2 patch merger + Qwen3 decoder.
    MageVLM(vision::MageVlModel),
    KimiVL(vision::KimiVLModel),
    LocateAnythingVLM(vision::LocateAnythingVLM),
    SmolVLM(vision::SmolVLMModel),
    Idefics2(vision::Idefics2Model),
    Lfm2VL(vision::Lfm2VlModel),
    Lfm3VL(vision::Lfm3VlModel),
    MiniCPMOVLM(vision::MiniCPMOVLModel),
    MiniCPMV46VLM(vision::MiniCPMV46VLModel),
    Moondream3VLM(vision::Moondream3VLModel),
    Moondream2VLM(vision::Moondream2VLModel),
    /// Florence-2 (issues #856, #1073): DaViT tower + BART encoder-decoder
    /// text stack. Seq2seq, so the CLI routes it to the Florence-2 task
    /// pipeline before the autoregressive loop and the server routes it to
    /// its dedicated seq2seq worker before the batched/paged scheduler; the
    /// `LanguageModel` delegation below exists for trait completeness.
    Florence2VLM(models::Florence2VlmModel),
    /// Nemotron-Parse (issue #1369): C-RADIO ViT-H + neck encoder and a
    /// pre-norm mBART decoder. Seq2seq, routed exactly like Florence-2: the
    /// CLI early-exits to its page driver and the server serves it on its
    /// dedicated single-stream worker.
    NemotronParseVLM(models::NemotronParseVlmModel),
    /// Nemotron VoiceChat (issue #1374): full-duplex speech model. The CLI
    /// routes it to its offline timeline loop before the autoregressive
    /// loop; the `LanguageModel` delegation exists for trait completeness.
    NemotronVoiceChat(models::NemotronVoiceChatModel),
    Gemma3n(models::Gemma3nModel),
    Gemma3nVLM(vision::Gemma3nVLModel),
    Phi(models::PhiModel),
    Phixtral(models::PhixtralModel),
    Phi3(models::Phi3Model),
    Phi4MMVLM(vision::Phi4MMVLModel),
    Phi4SigLipVLM(vision::Phi4SigLipVLModel),
    Phi3VLM(vision::Phi3VLModel),
    MolmoVLM(vision::MolmoVLModel),
    Molmo2VLM(vision::Molmo2VLModel),
    MolmoPointVLM(vision::MolmoPointVLModel),
    Phi3Small(models::Phi3SmallModel),
    PhiMoe(models::PhiMoeModel),
    GptOss(models::GptOssWrapper),
    MiniMax(models::MiniMaxModel),
    MiniMaxM3(models::MiniMaxM3Model),
    Mixtral(models::MixtralModel),
    Dbrx(models::DbrxModel),
    OLMoE(models::OlmoeModel),
    DeepSeek(models::DeepSeekModel),
    DeepSeekV2(models::DeepSeekV2Model),
    DeepSeekV3(models::DeepSeekV3Model),
    DeepSeekV32(models::DeepSeekV32Model),
    HyV4(models::HyV4Model),
    DeepSeekV4(models::DeepSeekV4Model),
    DeepSeekV41(models::DeepSeekV41Model),
    /// DeepSeek-V4.1 with the ViT tower and space-to-depth Aligner.
    DeepSeekV41VLM(vision::DeepSeekV41VlModel),
    Glm5NextVLM(vision::Glm5NextVLModel),
    Xing40(models::Xing40Model),
    Dots1(models::Dots1Model),
    Cohere(models::CohereModel),
    Cohere2(models::Cohere2Model),
    Cohere2Moe(models::Cohere2MoeModel),
    InternLM2(models::InternLM2Model),
    InternLM3(models::InternLM3Model),
    Baichuan(models::BaichuanModel),
    Glm(models::GlmModel),
    Glm4(models::Glm4Model),
    Glm4Moe(models::Glm4MoeModel),
    Glm4MoeLite(models::Glm4MoeLiteModel),
    GlmMoeDsa(models::GlmMoeDsaModel),
    Ernie45(models::Ernie45Model),
    Ernie45Moe(models::Ernie45MoeModel),
    HunyuanMoe(models::HunyuanMoeModel),
    HunyuanV1Dense(models::HunyuanV1DenseModel),
    MiMo(models::MiMoModel),
    MiMoV2Flash(models::MiMoV2FlashModel),
    /// Xiaomi MiMo-V2 / V2.6 (Flash decoder + `mimovl` vision tower).
    MiMoV2VLM(vision::MimoV2VlModel),
    BailingMoe(models::BailingMoeModel),
    BailingMoeLinear(models::BailingMoeLinearModel),
    BailingHybrid(models::BailingHybridModel),
    /// Ling-3.0 (`bailing_hybrid` + `BailingMoeV3ForCausalLM`, issue #2385).
    BailingMoeV3(models::BailingMoeV3Model),
    Omoikane(models::OmoikaneModel),
    Afmoe(models::AfmoeModel),
    /// Arcee AFM dense (`arcee`, issue #1719).
    Arcee(models::ArceeModel),
    Klear(models::KlearModel),
    Kolibri1(models::Kolibri1Model),
    Spark25(models::Spark25Model),
    Apertus(models::ApertusModel),
    SeedOss(models::SeedOssModel),
    Granite(models::GraniteModel),
    GraniteMoe(models::GraniteMoeModel),
    BitNet(models::BitNetModel),
    ExaOne(models::ExaOneModel),
    // Sliding window model uses wrapper
    ExaOne4(models::ExaOne4Wrapper),
    ExaOneMoe(models::ExaoneMoeModel),
    SolarOpen(models::SolarOpenModel),
    Olmo(models::OlmoModel),
    Olmo2(models::OLMo2Model),
    Olmo3(models::OLMo3Model),
    OlmoHybrid(models::OlmoHybridModel),
    OpenElm(models::OpenElmModel),
    Gpt2(models::Gpt2Model),
    GptBigCode(models::GptBigCodeModel),
    GptJ(models::GptJModel),
    GptNeoX(models::GptNeoxModel),
    NanoChat(models::NanoChatModel),
    Talkie(models::TalkieModel),
    Nanbeige(models::NanbeigeModel),
    Helium(models::HeliumModel),
    Lille130m(models::Lille130mModel),
    TeleChat3(models::TeleChat3Model),
    StarCoder2(models::StarCoder2Model),
    // Mixed full/sliding caches use a wrapper
    Mellum(models::MellumWrapper),
    // Two cache sets per layer (dense pass 1 + rotating pass 2), owned by
    // the wrapper's per-sequence model-owned state.
    IQuestLoopCoder(models::IQuestLoopCoderWrapper),
    Flint(models::LagunaWrapper),
    Laguna(models::LagunaWrapper),
    // Sliding/global caches owned per sequence by the wrapper.
    Limite(models::LimiteWrapper),
    Ricursive(models::RicursiveWrapper),
    MiniCPM(models::MiniCPMModel),
    MiniCPM3(models::MiniCPM3Model),
    MiniCPM5Moe(models::MiniCPM5MoeModel),
    StableLM(models::StableLMModel),
    SmolLM3(models::SmolLM3Model),
    // Sliding window model uses wrapper
    Ministral3(models::Ministral3Wrapper),
    Mistral4(models::Mistral4Model),
    Nemotron(models::NemotronModel),
    Mamba(models::MambaModel),
    Mamba2(models::Mamba2Model),
    Jamba(models::JambaModel),
    FalconH1(models::FalconH1Model),
    Lfm2(models::Lfm2Model),
    Lfm3(models::Lfm3Model),
    Lfm3Audio(models::Lfm3AudioModel),
    Lfm3Omni(models::Lfm3OmniModel),
    Lfm2Moe(models::Lfm2Model),
    Gear(models::GearModel),
    Inkling(models::InklingModel),
    Plamo2(models::Plamo2Model),
    Plamo2VLM(vision::Plamo2VlModel),
    Plamo3(models::Plamo3Model),
    GraniteMoeHybrid(models::GraniteMoeHybridModel),
    NemotronH(models::NemotronHModel),
    /// Nemotron H Nano Omni — vision-capable variant (vision-only).
    NemotronHNanoOmniVLM(vision::NemotronHNanoOmniVlModel),
    NemotronNAS(models::NemotronNASModel),
    Step3p5(models::Step3p5Model),
    KimiLinear(models::KimiLinearModel),
    KimiK3(models::KimiK3Model),
    Raon1Mini(models::Raon1MiniModel),
    /// Raon-1 nano runs on the Raon-1 mini model with its config's nano
    /// parts (dense SiLU MLP, per-layer embeddings, tied head; #3438).
    Raon1Nano(models::Raon1MiniModel),
    Mistral5(models::mistral5::Mistral5Model),
    /// Kimi K3 with its MoonViT3D tower (#1342).
    KimiK3VLM(vision::KimiK3VLModel),
    LongcatFlash(models::LongcatFlashNgramModel),
    LongcatFlashNgram(models::LongcatFlashNgramModel),
    LongcatFlashSparse(models::LongcatFlashSparseModel),
    Rwkv7(models::Rwkv7),
    RecurrentGemma(models::GriffinModel),
    Z1t(models::Z1t),
}

// Keep the full variant list in one place so LanguageModel delegation stays
// consistent as new models are added.
macro_rules! delegate_language_model {
    ($self:expr, $method:ident ( $($arg:expr),* $(,)? )) => {
        match $self {
            LoadedModel::Llama(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::PipelineLlama(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::TensorParallelLlama(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::TensorParallelQwen3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::TensorParallelQwen3Moe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::TensorParallelQwen35(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::TensorParallelGemma3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::TensorParallelGemma4(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::TensorParallelErnie45(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::TensorParallelHunyuanV1Dense(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Llama4(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen2(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen3Moe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen3Next(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen35(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen35VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen35Moe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen35MoeVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen4ExpVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::SenseNovaLoopVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::AceMusicLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen2Moe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Gemma(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Gemma2(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Gemma3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Gemma4(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::DiffusionGemma(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Llada2Moe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::NemotronLabsDiffusion(inner) => LanguageModel::$method(inner.language_model(), $($arg),*),
            LoadedModel::Gemma3VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Gemma4VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Gemma4Unified(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Llama4VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MllamaVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::LlavaVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::FastVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Ernie45MoeVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::HunyuanVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MiniMaxM3VL(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MuseGlimmer(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MuseGlimmerVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::InklingVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Inkling2VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::LlavaOnevisionVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::GraniteVisionVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Granite4VisionVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::GraniteDoclingVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::DeepSeekOcrVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::DeepSeekOcr2VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::UnlimitedOcrVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::DeepSeekVL2(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen2VL(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen25VL(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen3VL(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen3VLMoe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::CohereCompassVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Qwen3OmniMoe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::PaddleOcrVL(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Step3p7VL(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::DotsOcrVL(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::OxrVL(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::FalconOcrVL(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::JinaVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Glm4v(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Glm4vMoe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::GlmOcr(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::YoutuLLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::YoutuVL(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::InternVLChatVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::LlmJpVL(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::GotOcrVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::NemotronParseV35VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MageVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::KimiVL(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::LocateAnythingVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::SmolVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Idefics2(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Lfm2VL(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Lfm3VL(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MiniCPMOVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MiniCPMV46VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Moondream3VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Moondream2VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Florence2VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::NemotronParseVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::NemotronVoiceChat(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Gemma3n(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Gemma3nVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Phi(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Phixtral(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Phi3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Phi4MMVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Phi4SigLipVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Phi3VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MolmoVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Molmo2VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MolmoPointVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Phi3Small(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::PhiMoe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::GptOss(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MiniMax(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MiniMaxM3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Mixtral(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Dbrx(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::OLMoE(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::DeepSeek(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::DeepSeekV2(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::DeepSeekV3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::DeepSeekV32(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::HyV4(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::DeepSeekV4(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::DeepSeekV41(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::DeepSeekV41VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Glm5NextVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Xing40(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Dots1(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Cohere(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Cohere2(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Cohere2Moe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::InternLM2(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::InternLM3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Baichuan(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Glm(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Glm4(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Glm4Moe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Glm4MoeLite(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::GlmMoeDsa(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Ernie45(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Ernie45Moe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::HunyuanMoe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::HunyuanV1Dense(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MiMo(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MiMoV2Flash(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MiMoV2VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::BailingMoe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::BailingMoeLinear(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::BailingHybrid(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::BailingMoeV3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Omoikane(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Afmoe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Arcee(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Klear(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Kolibri1(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Spark25(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Apertus(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::IQuestLoopCoder(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::SeedOss(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Granite(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::GraniteMoe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::BitNet(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::ExaOne(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::ExaOne4(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::ExaOneMoe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::SolarOpen(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Olmo(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Olmo2(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Olmo3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::OlmoHybrid(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::OpenElm(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Gpt2(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::GptBigCode(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::GptJ(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::GptNeoX(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::NanoChat(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Talkie(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Nanbeige(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Helium(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Lille130m(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::TeleChat3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::StarCoder2(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Mellum(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Flint(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Laguna(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Limite(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Ricursive(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MiniCPM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MiniCPM3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::MiniCPM5Moe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::StableLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::SmolLM3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Ministral3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Mistral4(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Nemotron(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Mamba(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Mamba2(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Jamba(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::FalconH1(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Lfm2(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Gear(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Lfm3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Lfm3Audio(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Lfm3Omni(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Lfm2Moe(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Inkling(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Plamo2(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Plamo2VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Plamo3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::GraniteMoeHybrid(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::NemotronH(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::NemotronHNanoOmniVLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::NemotronNAS(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Step3p5(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::KimiLinear(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::KimiK3(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Raon1Mini(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Raon1Nano(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Mistral5(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::KimiK3VLM(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::LongcatFlash(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::LongcatFlashNgram(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::LongcatFlashSparse(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Rwkv7(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::RecurrentGemma(inner) => LanguageModel::$method(inner, $($arg),*),
            LoadedModel::Z1t(inner) => LanguageModel::$method(inner, $($arg),*),
        }
    };
}

impl LanguageModel for LoadedModel {
    fn batched_decode_kind(&self) -> mlxcel_core::generate::BatchedDecodeKind {
        delegate_language_model!(self, batched_decode_kind())
    }

    fn num_layers(&self) -> usize {
        delegate_language_model!(self, num_layers())
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        delegate_language_model!(self, eos_token_ids())
    }

    fn output_suppressed_token_ids(&self) -> Vec<i32> {
        delegate_language_model!(self, output_suppressed_token_ids())
    }

    fn supports_chunked_prefill(&self) -> bool {
        delegate_language_model!(self, supports_chunked_prefill())
    }

    fn make_caches(&self) -> Vec<mlxcel_core::layers::KVCache> {
        // Use fully qualified syntax to ensure we call the trait method, not inherent methods
        delegate_language_model!(self, make_caches())
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<mlxcel_core::cache::KVCacheMode>) {
        delegate_language_model!(self, set_kv_cache_layer_modes(modes))
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<mlxcel_core::cache::KVCacheMode>> {
        delegate_language_model!(self, kv_cache_layer_modes())
    }

    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<mlxcel_core::cache::KVCacheMode>>> {
        delegate_language_model!(self, kv_cache_storage_modes())
    }

    fn forward(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        caches: &mut [mlxcel_core::layers::KVCache],
        mask: Option<&mlxcel_core::MlxArray>,
    ) -> UniquePtr<mlxcel_core::MlxArray> {
        delegate_language_model!(self, forward(input_ids, caches, mask))
    }

    fn forward_last_logits(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        caches: &mut [mlxcel_core::layers::KVCache],
        mask: Option<&mlxcel_core::MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<mlxcel_core::MlxArray> {
        delegate_language_model!(self, forward_last_logits(input_ids, caches, mask, last_pos))
    }

    fn last_row_logits(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        input_embeddings: Option<&mlxcel_core::MlxArray>,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [mlxcel_core::layers::KVCache],
        mask: Option<&mlxcel_core::MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<mlxcel_core::MlxArray>> {
        delegate_language_model!(
            self,
            last_row_logits(input_ids, input_embeddings, seq_id, caches, mask, last_pos)
        )
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [mlxcel_core::layers::KVCache],
        mask: Option<&mlxcel_core::MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<mlxcel_core::MlxArray> {
        delegate_language_model!(
            self,
            forward_last_logits_with_sequence_id(input_ids, seq_id, caches, mask, last_pos)
        )
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        input_embeddings: Option<&mlxcel_core::MlxArray>,
        caches: &mut [mlxcel_core::layers::KVCache],
        mask: Option<&mlxcel_core::MlxArray>,
    ) -> UniquePtr<mlxcel_core::MlxArray> {
        delegate_language_model!(
            self,
            forward_with_embeddings(input_ids, input_embeddings, caches, mask)
        )
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        input_embeddings: Option<&mlxcel_core::MlxArray>,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [mlxcel_core::layers::KVCache],
        mask: Option<&mlxcel_core::MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<mlxcel_core::MlxArray> {
        delegate_language_model!(
            self,
            forward_last_logits_with_embeddings_and_sequence_id(
                input_ids,
                input_embeddings,
                seq_id,
                caches,
                mask,
                last_pos
            )
        )
    }

    fn embed_tokens(
        &self,
        input_ids: &mlxcel_core::MlxArray,
    ) -> Option<UniquePtr<mlxcel_core::MlxArray>> {
        delegate_language_model!(self, embed_tokens(input_ids))
    }

    fn embed_tokens_module(&self) -> Option<mlxcel_core::layers::UnifiedEmbedding> {
        delegate_language_model!(self, embed_tokens_module())
    }

    fn lm_head_module(&self) -> Option<mlxcel_core::layers::UnifiedLinear> {
        delegate_language_model!(self, lm_head_module())
    }

    fn inkling2_dspark_binding(
        &self,
    ) -> Option<mlxcel_core::drafter::inkling2_dspark::Inkling2DsparkBinding> {
        delegate_language_model!(self, inkling2_dspark_binding())
    }

    // #4379: these four have trait defaults, so a dropped delegation compiles
    // and silently reports the default. `speculative_bench` binds the drafter
    // against this enum as `&dyn LanguageModel`, which reads them here.
    fn residual_stream_count(&self) -> Option<usize> {
        delegate_language_model!(self, residual_stream_count())
    }

    fn feeds_dflash2_layer_outputs(&self) -> bool {
        delegate_language_model!(self, feeds_dflash2_layer_outputs())
    }

    fn final_norm_module(&self) -> Option<mlxcel_core::layers::RMSNorm> {
        delegate_language_model!(self, final_norm_module())
    }

    fn deepseek_v41_dspark_binding(
        &self,
    ) -> Option<mlxcel_core::drafter::DeepseekV41DsparkBinding> {
        delegate_language_model!(self, deepseek_v41_dspark_binding())
    }

    fn after_prefill(&self) {
        delegate_language_model!(self, after_prefill())
    }

    fn reset_runtime_state(&self) {
        delegate_language_model!(self, reset_runtime_state())
    }

    fn trim_state(
        &self,
        seq: Option<mlxcel_core::cache::SequenceId>,
        excess: i32,
    ) -> Result<(), String> {
        delegate_language_model!(self, trim_state(seq, excess))
    }

    // #2159: the scheduler pipelines a model-owned family only through these
    // two hooks; a dropped delegation silently turns the pipeline off (or, for
    // the rewind, fails every teardown), the #1755 lesson.
    fn supports_decode_lookahead_rewind(&self) -> bool {
        delegate_language_model!(self, supports_decode_lookahead_rewind())
    }

    // #2880: prompt lookup admits a model-owned family on this capability; a
    // dropped delegation would read the trait default (the lookahead flag,
    // `false` for qwen4_exp) and silently decline every prompt-lookup request.
    fn supports_speculative_verify_rewind(&self) -> bool {
        delegate_language_model!(self, supports_speculative_verify_rewind())
    }

    // #2567: the engine's lookahead gate and the scheduler's prompt-cache and
    // handoff gates all read this; a dropped delegation would pipeline and
    // donate Baichuan-M1's conv state as if its KV cache were the whole state.
    fn kv_cache_captures_sequence_state(&self) -> bool {
        delegate_language_model!(self, kv_cache_captures_sequence_state())
    }

    fn rewind_decode_appends(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        n: i32,
    ) -> Result<(), String> {
        delegate_language_model!(self, rewind_decode_appends(seq_id, n))
    }

    fn release_sequence_state(&self, caches: &mut [mlxcel_core::layers::KVCache]) {
        delegate_language_model!(self, release_sequence_state(caches))
    }

    fn prepare_sequence_state(&self, seq_id: mlxcel_core::cache::SequenceId) {
        delegate_language_model!(self, prepare_sequence_state(seq_id))
    }

    fn try_prepare_sequence_state(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
    ) -> Result<(), String> {
        delegate_language_model!(self, try_prepare_sequence_state(seq_id))
    }

    fn set_sequence_reasoning_effort(
        &self,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        level: Option<&str>,
    ) -> Result<(), String> {
        delegate_language_model!(self, set_sequence_reasoning_effort(seq_id, level))
    }

    fn sequence_reasoning_effort(&self, seq_id: mlxcel_core::cache::SequenceId) -> Option<String> {
        delegate_language_model!(self, sequence_reasoning_effort(seq_id))
    }

    // The fallible forwards must reach the inner model's overrides (the
    // remote pipeline model's, #2727); a trait default here would wrap this
    // wrapper's infallible forward and never see them.
    fn try_forward_with_sequence_id(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [mlxcel_core::layers::KVCache],
        mask: Option<&mlxcel_core::MlxArray>,
    ) -> Result<UniquePtr<mlxcel_core::MlxArray>, String> {
        delegate_language_model!(
            self,
            try_forward_with_sequence_id(input_ids, seq_id, caches, mask)
        )
    }

    fn try_forward_last_logits_with_sequence_id(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [mlxcel_core::layers::KVCache],
        mask: Option<&mlxcel_core::MlxArray>,
        last_pos: usize,
    ) -> Result<UniquePtr<mlxcel_core::MlxArray>, String> {
        delegate_language_model!(
            self,
            try_forward_last_logits_with_sequence_id(input_ids, seq_id, caches, mask, last_pos)
        )
    }

    fn try_forward_batched_with_ids(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        seq_ids: Option<&[mlxcel_core::cache::SequenceId]>,
        batch_caches: &mut [&mut [mlxcel_core::layers::KVCache]],
        mask: Option<&mlxcel_core::MlxArray>,
    ) -> Result<UniquePtr<mlxcel_core::MlxArray>, String> {
        delegate_language_model!(
            self,
            try_forward_batched_with_ids(input_ids, seq_ids, batch_caches, mask)
        )
    }

    fn forward_batched_last_rows(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        seq_ids: Option<&[mlxcel_core::cache::SequenceId]>,
        batch_caches: &mut [&mut [mlxcel_core::layers::KVCache]],
        mask: Option<&mlxcel_core::MlxArray>,
        positions: &[usize],
    ) -> Option<Result<UniquePtr<mlxcel_core::MlxArray>, String>> {
        delegate_language_model!(
            self,
            forward_batched_last_rows(input_ids, seq_ids, batch_caches, mask, positions)
        )
    }

    fn release_sequence_state_by_id(&self, seq_id: mlxcel_core::cache::SequenceId) {
        delegate_language_model!(self, release_sequence_state_by_id(seq_id))
    }

    fn supports_snapshot_reuse(&self) -> bool {
        delegate_language_model!(self, supports_snapshot_reuse())
    }

    fn rope_table_regime(&self, total_prompt_len: usize) -> Option<u8> {
        delegate_language_model!(self, rope_table_regime(total_prompt_len))
    }

    fn extend_prompt_embeddings(
        &self,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        prompt: &mlxcel_core::MlxArray,
        generated: &[i32],
    ) -> Option<UniquePtr<mlxcel_core::MlxArray>> {
        delegate_language_model!(self, extend_prompt_embeddings(seq_id, prompt, generated))
    }

    fn rope_table_threshold(&self) -> Option<usize> {
        delegate_language_model!(self, rope_table_threshold())
    }

    fn snapshot_sequence_state(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        token_len: usize,
    ) -> Option<mlxcel_core::generate::ModelStateSnapshot> {
        delegate_language_model!(self, snapshot_sequence_state(seq_id, token_len))
    }

    fn restore_sequence_state(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
    ) -> Result<(), String> {
        delegate_language_model!(self, restore_sequence_state(seq_id, snapshot))
    }

    fn snapshot_truncatable_to(
        &self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        target_len: usize,
    ) -> bool {
        delegate_language_model!(self, snapshot_truncatable_to(snapshot, target_len))
    }

    fn restore_sequence_state_truncated(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        target_len: usize,
    ) -> Result<(), String> {
        delegate_language_model!(
            self,
            restore_sequence_state_truncated(seq_id, snapshot, target_len)
        )
    }

    fn state_checkpoint_from_snapshot(
        &self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
    ) -> Option<mlxcel_core::generate::ModelStateSnapshot> {
        delegate_language_model!(self, state_checkpoint_from_snapshot(snapshot))
    }

    fn restore_sequence_state_from_checkpoint(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        checkpoint: &mlxcel_core::generate::ModelStateSnapshot,
        donor: &mlxcel_core::generate::ModelStateSnapshot,
    ) -> Result<(), String> {
        delegate_language_model!(
            self,
            restore_sequence_state_from_checkpoint(seq_id, checkpoint, donor)
        )
    }

    fn sequence_state_layout(&self) -> mlxcel_core::cache::SequenceStateLayout {
        delegate_language_model!(self, sequence_state_layout())
    }

    fn layer_state_kinds(&self) -> Option<Vec<mlxcel_core::cache::LayerStateKind>> {
        delegate_language_model!(self, layer_state_kinds())
    }

    fn supports_paged_sliding_state(&self) -> bool {
        delegate_language_model!(self, supports_paged_sliding_state())
    }

    fn paged_layer_geometry(&self) -> Option<Vec<mlxcel_core::cache::PagedLayerGeometry>> {
        delegate_language_model!(self, paged_layer_geometry())
    }

    fn make_layer_state(&self) -> Option<Vec<mlxcel_core::cache::LayerState>> {
        delegate_language_model!(self, make_layer_state())
    }

    fn layer_state_snapshot_spec(&self) -> Option<mlxcel_core::cache::LayerStateSnapshotSpec> {
        delegate_language_model!(self, layer_state_snapshot_spec())
    }

    fn layer_state_paged_lengths(&self, layers: &[mlxcel_core::cache::LayerState]) -> Vec<usize> {
        delegate_language_model!(self, layer_state_paged_lengths(layers))
    }

    fn forward_layer_state(
        &self,
        request: &mlxcel_core::cache::LayerStateForward<'_>,
        rows: &mut [&mut [mlxcel_core::cache::LayerState]],
    ) -> Result<mlxcel_core::UniquePtr<mlxcel_core::MlxArray>, String> {
        delegate_language_model!(self, forward_layer_state(request, rows))
    }

    fn can_snapshot_sequence(&self, seq_id: mlxcel_core::cache::SequenceId) -> bool {
        delegate_language_model!(self, can_snapshot_sequence(seq_id))
    }

    fn on_layer_state_restored(&self, seq_id: mlxcel_core::cache::SequenceId) {
        delegate_language_model!(self, on_layer_state_restored(seq_id))
    }

    fn rewind_layer_state(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        layers: &mut [mlxcel_core::cache::LayerState],
        n: i32,
    ) -> Result<(), String> {
        delegate_language_model!(self, rewind_layer_state(seq_id, layers, n))
    }

    fn rewind_layer_state_decode_appends(
        &self,
        layers: &mut [mlxcel_core::cache::LayerState],
        n: i32,
    ) -> Result<(), String> {
        delegate_language_model!(self, rewind_layer_state_decode_appends(layers, n))
    }

    fn supports_padded_prefill(&self) -> bool {
        delegate_language_model!(self, supports_padded_prefill())
    }

    fn supports_maskless_padded_prefill(&self) -> bool {
        delegate_language_model!(self, supports_maskless_padded_prefill())
    }

    fn supports_batching(&self) -> bool {
        delegate_language_model!(self, supports_batching())
    }

    fn supports_paged_decode_backend(&self) -> bool {
        delegate_language_model!(self, supports_paged_decode_backend())
    }

    fn forward_batched(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        batch_caches: &mut [&mut [mlxcel_core::layers::KVCache]],
        mask: Option<&mlxcel_core::MlxArray>,
    ) -> UniquePtr<mlxcel_core::MlxArray> {
        delegate_language_model!(self, forward_batched(input_ids, batch_caches, mask))
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [mlxcel_core::layers::KVCache],
        mask: Option<&mlxcel_core::MlxArray>,
    ) -> UniquePtr<mlxcel_core::MlxArray> {
        delegate_language_model!(
            self,
            forward_with_sequence_id(input_ids, seq_id, caches, mask)
        )
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        input_embeddings: Option<&mlxcel_core::MlxArray>,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [mlxcel_core::layers::KVCache],
        mask: Option<&mlxcel_core::MlxArray>,
    ) -> UniquePtr<mlxcel_core::MlxArray> {
        delegate_language_model!(
            self,
            forward_with_embeddings_and_sequence_id(
                input_ids,
                input_embeddings,
                seq_id,
                caches,
                mask
            )
        )
    }

    fn sync_sequence_storage(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        cache_pool: &mut mlxcel_core::cache::CachePool,
    ) -> Result<(), String> {
        delegate_language_model!(self, sync_sequence_storage(seq_id, cache_pool))
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        seq_ids: Option<&[mlxcel_core::cache::SequenceId]>,
        batch_caches: &mut [&mut [mlxcel_core::layers::KVCache]],
        mask: Option<&mlxcel_core::MlxArray>,
    ) -> UniquePtr<mlxcel_core::MlxArray> {
        delegate_language_model!(
            self,
            forward_batched_with_ids(input_ids, seq_ids, batch_caches, mask)
        )
    }

    fn supports_batched_prefill(&self) -> bool {
        delegate_language_model!(self, supports_batched_prefill())
    }

    fn supports_padded_cohort_prefill(&self) -> bool {
        delegate_language_model!(self, supports_padded_cohort_prefill())
    }
}
