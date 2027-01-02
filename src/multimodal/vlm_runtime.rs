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

//! Shared VLM runtime preparation used by CLI and server flows.
//!
//! This module answers two questions for the control plane:
//! - should a request prepare multimodal embeddings at all?
//! - if so, which model-family-specific embedding path should be used?
//!
//! It owns request-time image preprocessing and prepared-embedding validation,
//! while model loading and vision math stay in `src/loading/` and `src/vision/`.

use anyhow::Result;
use image::DynamicImage;
use mlxcel_core::MlxArray;

use crate::internvl_prompt::insert_internvl_image_tokens;
use crate::kimi_vl_prompt::{InsertedKimiVlTokens, insert_kimi_vl_media_tokens};
use crate::locateanything_prompt::{
    expand_locateanything_image_markers, insert_locateanything_image_tokens,
};
use crate::minicpmo_prompt::prepare_minicpmo_prompt_tokens;
use crate::moondream2_prompt::{Moondream2PromptMode, prepare_moondream2_prompt_tokens};
use crate::moondream3_prompt::{Moondream3PromptMode, prepare_moondream3_prompt_tokens};
use crate::multimodal::gemma3_vlm_prompt::{
    cached_newline_runs, expand_image_blocks_with_newline_fusion, has_image_block_wrapper,
};
use crate::multimodal::got_ocr_prompt::prepare_got_prompt_tokens;
use crate::multimodal::llmjp_vl_prompt::{insert_llmjp_image_tokens, text_token_count};
use crate::multimodal::plamo2_vl_prompt::{Plamo2VlImageTokenIds, prepare_plamo2_vl_prompt_tokens};
use crate::phi3v_prompt::prepare_phi3v_prompt_tokens;
use crate::phi4_siglip_prompt::prepare_phi4_siglip_prompt_tokens;
use crate::phi4mm_prompt::{expand_phi4mm_placeholders, prepare_phi4mm_prompt_tokens};
use crate::pixtral_prompt::insert_pixtral_image_tokens;
use crate::qwen_vl::{
    InsertedQwenVlmTokens, QwenVisualGrid, QwenVisualKind, insert_qwen_vl_image_tokens,
    insert_qwen_vl_media_tokens, insert_qwen_vl_media_tokens_timestamped,
    insert_qwen3_omni_image_tokens,
};
use crate::server::prompt_cache::CacheSaltSeed;
use crate::smolvlm_prompt::{insert_idefics2_image_tokens, insert_smolvlm_image_tokens};
use crate::vision::InklingVlModel;
use crate::vision::KimiVLModel;
use crate::vision::encoders::kimi_vl::KimiMediaGrid;
use crate::vision::feature_cache::{
    CacheKey, ModelVisionCaches, hash_with_grid_layout, image_hash_from_pixels,
    request_hash_from_image_keys,
};
use crate::vision::merge::InputEmbeddings;
use crate::vision::processors::ImageProcessor;
use crate::vision::processors::qwen2_vl::Qwen2VLMediaInput;
use crate::vlm_prompt::{
    ImageTokenBlockInfo, ImageTokenBlockStats, apply_image_token_blocks,
    expand_inkling_audio_tokens, expand_inkling_image_tokens,
};
use crate::youtu_vl_prompt::insert_youtu_vl_image_tokens;
use crate::{LanguageModel, LoadedModel, VlmRuntimeRef};

const MOLMO_V1_BOS_TOKEN_ID: i32 = 151643;

/// Jina VLM's BOS: the tokenizer declares no `bos_token`, so the reference
/// processor falls back to `eos_token_id` (`<|endoftext|>`).
const JINA_VLM_BOS_TOKEN_ID: i32 = 151643;

/// The literal `<|image|>` placeholder the chat template renders per image
/// content part. The processor-built block replaces it in place, mirroring the
/// reference `JinaVLMProcessor._interleave_text_and_image_tokens`.
const JINA_VLM_IMAGE_MARKER: &str = "<|image|>";
const JINA_VLM_USER_TURN: &str = "User: ";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InklingVideoPreparationStats {
    pub image_blocks: usize,
    pub video_pairs: usize,
    pub total_image_tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InklingAudioPreparationStats {
    pub image_blocks: usize,
    pub total_image_tokens: usize,
    pub audio_clips: usize,
    pub total_audio_tokens: usize,
    pub total_tokens: usize,
}

/// Structural special-token ids emitted by the public Inkling chat template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InklingPromptTokenIds {
    pub message_user: i32,
    pub content_text: i32,
    pub content_image: i32,
    pub end_message: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InklingVideoPromptLayout {
    /// Explicit CLI `--no-chat-template`: prepend media to one plain question.
    Plain,
    /// Insert complete content parts before the final user text part.
    Structured(InklingPromptTokenIds),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InklingAudioPromptLayout {
    /// Explicit CLI `--no-chat-template`: append audio to one plain question.
    Plain,
    /// Insert audio wrappers before the final current-user end marker.
    Structured(InklingPromptTokenIds),
    /// Server prompt whose original message/part positions have already been
    /// materialized into one audio placeholder per clip.
    Ordered,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InklingAudioTokenIds {
    pub audio_bos: i32,
    pub audio_end: i32,
}

fn resolve_inkling_single_token(
    tokenizer: &crate::tokenizer::MlxcelTokenizer,
    literal: &str,
) -> Result<i32> {
    if let Some(tokenizer) = tokenizer.hf_tokenizer()
        && let Some(token) = tokenizer.token_to_id(literal)
    {
        return i32::try_from(token)
            .map_err(|_| anyhow::anyhow!("Inkling token {literal} exceeds i32"));
    }
    let encoded = tokenizer.encode(literal, false)?;
    if encoded.len() != 1 {
        anyhow::bail!("Inkling structural token {literal} is not a single tokenizer id");
    }
    i32::try_from(encoded[0]).map_err(|_| anyhow::anyhow!("Inkling token {literal} exceeds i32"))
}

/// Resolve the four structural tokens required to insert complete Inkling
/// content parts into an already-rendered chat prompt.
pub fn resolve_inkling_prompt_token_ids(
    tokenizer: &crate::tokenizer::MlxcelTokenizer,
) -> Result<InklingPromptTokenIds> {
    Ok(InklingPromptTokenIds {
        message_user: resolve_inkling_single_token(tokenizer, "<|message_user|>")?,
        content_text: resolve_inkling_single_token(tokenizer, "<|content_text|>")?,
        content_image: resolve_inkling_single_token(tokenizer, "<|content_image|>")?,
        end_message: resolve_inkling_single_token(tokenizer, "<|end_message|>")?,
    })
}

pub fn resolve_inkling_audio_token_ids(
    tokenizer: &crate::tokenizer::MlxcelTokenizer,
    processor: &crate::audio::inkling_processor::InklingProcessorConfig,
    expected_audio_token_id: i32,
) -> Result<InklingAudioTokenIds> {
    let audio_token = resolve_inkling_single_token(tokenizer, &processor.audio_token)?;
    if audio_token != expected_audio_token_id {
        anyhow::bail!(
            "Inkling processor audio token resolves to {audio_token}, but config.json declares {expected_audio_token_id}"
        );
    }
    Ok(InklingAudioTokenIds {
        audio_bos: resolve_inkling_single_token(tokenizer, &processor.audio_bos_token)?,
        audio_end: resolve_inkling_single_token(tokenizer, &processor.audio_end_token)?,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VlmPreparationSummary {
    VisualPrefix {
        prefix_len: usize,
    },
    QwenVlm {
        image_blocks: usize,
        video_blocks: usize,
        total_image_tokens: i32,
        total_video_tokens: i32,
    },
    MiniCPMO {
        image_slots: usize,
        total_tokens: usize,
    },
    /// Falcon-OCR expanded each image into a bidirectional block and, when the
    /// user prompt did not already end with it, appended the OCR task token.
    FalconOcr {
        image_blocks: usize,
        total_image_tokens: i32,
        appended_task_token: bool,
    },
    Moondream3 {
        mode: Moondream3PromptMode,
        total_tokens: usize,
        prefix_tokens: usize,
    },
    Moondream2 {
        mode: Moondream2PromptMode,
        total_tokens: usize,
        prefix_tokens: usize,
    },
    Gemma4 {
        image_slots: usize,
        total_tokens: usize,
    },
    Gemma4Audio {
        audio_tokens: usize,
        total_tokens: usize,
    },
    Gemma3nAudio {
        audio_clips: usize,
        audio_tokens: usize,
        total_tokens: usize,
    },
    /// Gemma 4 expanded `<|video|>` placeholders for one or
    /// more decoded videos. `frame_slots` is the total number of frames
    /// across all videos (each frame consumes
    /// `boi + image_token * num_soft_tokens_per_frame + eoi`).
    Gemma4Video {
        video_count: usize,
        frame_slots: usize,
        total_tokens: usize,
    },
    /// Gemma 4 Unified expanded video frame runs and an audio run in the same
    /// prompt (issue #1349). Reports both counts because a caller reading only
    /// the frame slots could not tell whether the audio clip was consumed.
    Gemma4VideoAudio {
        video_count: usize,
        frame_slots: usize,
        audio_tokens: usize,
        total_tokens: usize,
    },
    /// Muse Glimmer expanded each `<|image|>` marker into
    /// `<|image_start|> <|patch|>*N <|image_end|>` and scattered the
    /// projected feature rows into the patch-token positions.
    MuseGlimmer {
        image_blocks: usize,
        image_tokens: usize,
        total_tokens: usize,
    },
    Inkling {
        image_blocks: usize,
        total_image_tokens: usize,
    },
    Phi4MM {
        image_slots: usize,
        total_tokens: usize,
    },
    Molmo {
        total_tokens: usize,
    },
    /// Jina VLM replaced each `<|image|>` placeholder with a processor-built
    /// `<im_start> ... <im_end>` block and prepended the BOS the reference
    /// processor adds.
    JinaVlm {
        image_blocks: usize,
        image_tokens: usize,
        total_tokens: usize,
    },
    Molmo2 {
        total_tokens: usize,
    },
    MolmoPoint {
        total_tokens: usize,
    },
    Phi4SigLip {
        image_slots: usize,
        total_tokens: usize,
    },
    Phi3V {
        image_slots: usize,
        total_tokens: usize,
    },
    NemotronHNanoOmni {
        image_slots: usize,
        total_tokens: usize,
    },
    /// Nemotron H Nano Omni expanded one or more audio
    /// clip placeholders. `audio_clips` is the number of clips
    /// processed; `audio_tokens` is the post-subsampling encoder
    /// output token count fed into the merge step.
    NemotronHNanoOmniAudio {
        audio_clips: usize,
        audio_tokens: usize,
        total_tokens: usize,
    },
    YoutuVL {
        image_blocks: usize,
        total_image_tokens: i32,
    },
    /// InternVL expanded each `<image>`/`<IMG_CONTEXT>` placeholder
    /// into `<img> + <IMG_CONTEXT> * (num_image_token * tiles) + </img>`.
    InternVL {
        image_blocks: usize,
        total_image_tokens: usize,
    },
    /// GOT-OCR 2.0 assembled its fixed conversation around a single
    /// `<img> + <imgpad> * image_token_len + </img>` block. `pre_templated`
    /// records whether the caller's text already carried the framing (the
    /// server render) or was a bare instruction the builder wrapped (the CLI).
    GotOcr {
        image_blocks: usize,
        total_image_tokens: usize,
        total_tokens: usize,
        pre_templated: bool,
    },
    /// LLM-jp-VL framed each image as `<|image_start|> + <|image_pad|> *
    /// (num_image_token * tiles) + <|image_end|>`. `tile_budget` is the
    /// per-request `max_num` the prompt's token count left room for, and
    /// `total_tiles` the tiles the tiler actually produced under it.
    LlmJpVl {
        image_blocks: usize,
        total_image_tokens: usize,
        total_tiles: usize,
        tile_budget: usize,
    },
    /// Mage-VL expanded each `<|image_pad|>` into `t*h*w / merge^2` copies
    /// (one per merged Mage-ViT feature row).
    MageVl {
        images: usize,
        image_tokens: usize,
    },
    /// LocateAnything expanded each image into
    /// `<img> + <IMG_CONTEXT> * (grid_h*grid_w / merge_length) + </img>`.
    LocateAnything {
        image_blocks: usize,
        total_image_tokens: usize,
    },
    GraniteDocling {
        image_blocks: usize,
        total_image_tokens: usize,
    },
    /// SmolVLM expanded each `<image>` placeholder into a
    /// `<fake> <global-img> <image> * (num_image_token * tiles) <fake>` block.
    SmolVLM {
        image_blocks: usize,
        total_image_tokens: usize,
    },
    /// Idefics2 expanded each `<image>` placeholder into a
    /// `<fake> <image> * num_image_token <fake>` block.
    Idefics2 {
        image_blocks: usize,
        total_image_tokens: usize,
    },
    /// LFM2-VL expanded each `<image>` into `[start? <image>*T_i end?]`.
    Lfm2Vl {
        image_blocks: usize,
        total_image_tokens: usize,
    },
    /// LFM3-VL expanded each `<image>` into `t*h*w / merge^2` copies of the
    /// placeholder.
    Lfm3Vl {
        image_blocks: usize,
        total_image_tokens: usize,
    },
    /// PLaMo 2.1 VL wrapped the text in its fixed instruction template and
    /// framed each image as `<siglip2:img> + <plamo:image> * (729 * tiles) +
    /// </siglip2:img>`. `pre_templated` records whether the text already
    /// carried the template (the server render) or was wrapped (the CLI).
    Plamo2Vl {
        image_blocks: usize,
        total_tiles: usize,
        total_image_tokens: usize,
        total_tokens: usize,
        pre_templated: bool,
    },
    /// Granite Vision expanded each `<image>` into `num_image_tokens` copies.
    GraniteVision {
        image_blocks: usize,
        total_image_tokens: i32,
        /// No `<image>` placeholder was found; the runs were spliced after the
        /// first token.
        spliced: bool,
    },
    /// Granite 4 Vision expanded each `<image>` into `num_image_tokens` copies.
    Granite4Vision {
        image_blocks: usize,
        total_image_tokens: i32,
        /// No `<image>` placeholder was found; the runs were spliced after the
        /// first token.
        spliced: bool,
    },
    /// DeepSeek-OCR expanded each `<image>` into its per-image placeholder run.
    DeepSeekOcr {
        image_blocks: usize,
        total_image_tokens: i32,
    },
    /// DeepSeek-OCR 2 expanded each `<image>` into its per-image placeholder run.
    DeepSeekOcr2 {
        image_blocks: usize,
        total_image_tokens: i32,
    },
    /// Unlimited-OCR expanded the `<image>` placeholder(s) into the per-page
    /// placeholder runs (a single `<image>` covers all pages).
    UnlimitedOcr {
        image_blocks: usize,
        total_image_tokens: i32,
    },
    /// DeepSeek-VL2 expanded each `<image>` into its per-image placeholder run.
    DeepSeekVL2 {
        image_blocks: usize,
        total_image_tokens: i32,
    },
    /// DeepSeek-V4.1 expanded each `<image>` into its per-image span run.
    DeepSeekV41 {
        image_blocks: usize,
        total_image_tokens: i32,
    },
    /// FastVLM spliced `-200` sentinels and expanded each to 256 image tokens.
    FastVLM {
        image_blocks: usize,
        total_image_tokens: i32,
    },
    /// Kimi-VL expanded each `<|media_pad|>` into `(h/merge)*(w/merge)`
    /// media-placeholder tokens.
    KimiVL {
        image_blocks: usize,
        total_image_tokens: i32,
    },
    /// Kimi K3 placed one `<|media_begin|>image WxH<|media_content|>
    /// <|media_pad|>*n <|media_end|>` block per image (`n = gh * gw / 4`), or
    /// verified the blocks the XTML renderer had already placed.
    KimiK3 {
        image_blocks: usize,
        total_image_tokens: i32,
        prerendered: bool,
    },
    /// GLM-5 Next expanded each `<|image|>` marker into `t*h*w/4`
    /// placeholders (and each `<|video|>` marker into per-group blocks).
    Glm5Next {
        image_blocks: usize,
        video_blocks: usize,
        total_image_tokens: i32,
        total_video_tokens: i32,
    },
    /// Kimi-VL 2.5 expanded one or more video clips (and optional companion
    /// images) into `<|media_pad|>` runs. `frame_slots` is the total number of
    /// sampled frames across all clips; `total_image_tokens` is the merged token
    /// count (independent of frame count per the temporal mean-pool).
    KimiVLVideo {
        media_blocks: usize,
        video_count: usize,
        frame_slots: usize,
        total_image_tokens: i32,
    },
    /// Step-3.7 expanded each `<im_patch>` placeholder into per-patch
    /// `<patch_start> <im_patch>*81 <patch_end> [<patch_newline>]` blocks plus a
    /// base `<im_start> <im_patch>*169 <im_end>` block.
    Step3p7 {
        image_blocks: usize,
        total_image_tokens: i32,
    },
    /// Pixtral / Mistral3 expanded each `[IMG]` placeholder into a
    /// row-structured `[IMG]* [IMG_BREAK] ... [IMG_END]` block sized to the
    /// image's aspect ratio. `total_image_tokens` counts only `[IMG]` tokens
    /// (== vision features).
    Pixtral {
        image_blocks: usize,
        total_image_tokens: i32,
    },
    ImageBlocks(ImageTokenBlockStats),
}

pub struct PreparedVlmEmbeddings {
    pub embeddings: InputEmbeddings,
    pub preparation: Option<VlmPreparationSummary>,
}

pub fn prepared_embedding_refs(
    embeddings: &InputEmbeddings,
) -> Result<(&MlxArray, Option<&MlxArray>)> {
    let input_embeds = embeddings
        .inputs_embeds
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Prepared VLM embeddings are missing input embeddings"))?;
    let attention_mask = match embeddings.attention_mask_4d.as_ref() {
        Some(mask) => Some(mask.as_ref().ok_or_else(|| {
            anyhow::anyhow!("Prepared VLM embeddings contain a null 4D attention mask")
        })?),
        None => None,
    };
    Ok((input_embeds, attention_mask))
}

fn should_prepare_vlm_embeddings(image_count: usize, is_vlm: bool) -> Result<bool> {
    if image_count == 0 {
        Ok(false)
    } else if is_vlm {
        Ok(true)
    } else {
        Err(anyhow::anyhow!(
            "Images provided but model is not a vision-language model"
        ))
    }
}

fn prompt_ids_array(prompt_tokens: &[i32]) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32])
}

/// Expand or synthesize Inkling audio wrappers without crossing the current
/// user boundary in a structured chat prompt.
pub fn expand_inkling_audio_prompt(
    prompt_tokens: &mut Vec<i32>,
    audio_token_id: i32,
    token_ids: InklingAudioTokenIds,
    valid_frames: &[usize],
    layout: InklingAudioPromptLayout,
) -> Result<usize> {
    let insertion = if prompt_tokens.contains(&audio_token_id) {
        None
    } else {
        match layout {
            InklingAudioPromptLayout::Plain => None,
            InklingAudioPromptLayout::Structured(ids) => {
                let user_text = prompt_tokens
                    .windows(2)
                    .rposition(|window| window == [ids.message_user, ids.content_text])
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Structured Inkling audio prompt has no final user text content boundary"
                        )
                    })?;
                let current_user_end = prompt_tokens[user_text + 2..]
                    .iter()
                    .position(|&token| token == ids.end_message)
                    .map(|offset| user_text + 2 + offset)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Structured Inkling audio prompt has no end marker for the final user text part"
                        )
                    })?;
                if prompt_tokens[current_user_end + 1..].contains(&ids.message_user) {
                    anyhow::bail!(
                        "Structured Inkling audio prompt has user content after the final question boundary"
                    );
                }
                Some(current_user_end)
            }
            InklingAudioPromptLayout::Ordered => {
                anyhow::bail!("Ordered Inkling audio prompt lost its required audio placeholders");
            }
        }
    };
    expand_inkling_audio_tokens(
        prompt_tokens,
        audio_token_id,
        token_ids.audio_bos,
        token_ids.audio_end,
        valid_frames,
        insertion,
    )
    .map_err(anyhow::Error::msg)
}

/// Prepare a single Inkling request containing audio and optional images.
/// Text embeddings are normalized once, HMLP image rows are scattered first,
/// and the valid compact dMel rows are scattered second.
pub fn compute_inkling_audio_embeddings(
    model: &InklingVlModel,
    prompt_tokens: &mut Vec<i32>,
    images: &[DynamicImage],
    dmel: &crate::multimodal::inkling_audio::InklingDmelInput,
    token_ids: InklingAudioTokenIds,
    prompt_layout: InklingAudioPromptLayout,
) -> Result<(InputEmbeddings, InklingAudioPreparationStats)> {
    if !model.supports_audio() {
        anyhow::bail!("This Inkling checkpoint was loaded without an audio tower");
    }
    let total_audio_tokens = expand_inkling_audio_prompt(
        prompt_tokens,
        model.audio_token_id(),
        token_ids,
        &dmel.valid_frames,
        prompt_layout,
    )?;

    let (pixel_values, image_blocks, total_image_tokens) = if images.is_empty() {
        (None, 0, 0)
    } else {
        if prompt_layout == InklingAudioPromptLayout::Ordered {
            let placeholders = prompt_tokens
                .iter()
                .filter(|&&token| token == model.image_token_id())
                .count();
            if placeholders != images.len() {
                anyhow::bail!(
                    "Ordered Inkling prompt contains {placeholders} image placeholder(s), but the request has {} image(s)",
                    images.len()
                );
            }
        }
        let processed = model
            .preprocess_images(images)
            .map_err(anyhow::Error::msg)?;
        let stats = expand_inkling_image_tokens(
            prompt_tokens,
            model.image_token_id(),
            &processed.tiles_per_image,
        )?;
        (
            Some(processed.pixel_values),
            stats.image_blocks,
            stats.total_image_tokens,
        )
    };
    let shape = dmel.mlx_shape().map_err(anyhow::Error::msg)?;
    let audio_input_ids = mlxcel_core::from_slice_i32(&dmel.input_ids, &shape);
    let input_ids = prompt_ids_array(prompt_tokens);
    let embeddings = model
        .prepare_input_embeddings_with_audio(&input_ids, pixel_values.as_deref(), &audio_input_ids)
        .map_err(anyhow::Error::msg)?;
    Ok((
        embeddings,
        InklingAudioPreparationStats {
            image_blocks,
            total_image_tokens,
            audio_clips: dmel.valid_frames.len(),
            total_audio_tokens,
            total_tokens: prompt_tokens.len(),
        },
    ))
}

/// Insert Inkling's timestamped frame sequence before the original question.
///
/// Structured prompts keep existing companion-image parts in place and insert
/// complete Inkling text/image content parts immediately before the final user
/// text part. Plain CLI prompts prepend the same semantic order after BOS.
/// Placeholder and structural-boundary mismatches are rejected instead of
/// moving media outside the current user turn.
fn insert_inkling_video_prompt<E>(
    prompt_tokens: &mut Vec<i32>,
    image_token_id: i32,
    still_image_count: usize,
    timestamps_by_clip: &[Vec<f64>],
    layout: InklingVideoPromptLayout,
    mut encode: E,
) -> Result<()>
where
    E: FnMut(&str, bool) -> Result<Vec<i32>>,
{
    if prompt_tokens.is_empty() {
        anyhow::bail!("Inkling video prompt cannot be empty");
    }
    let placeholder_count = prompt_tokens
        .iter()
        .filter(|&&token| token == image_token_id)
        .count();
    let pair_count = timestamps_by_clip.iter().map(Vec::len).sum::<usize>();
    match layout {
        InklingVideoPromptLayout::Plain => {
            if placeholder_count != 0 {
                anyhow::bail!(
                    "Plain Inkling video prompt contains {placeholder_count} reserved image placeholder(s)"
                );
            }
            let tail = prompt_tokens.split_off(1);
            prompt_tokens.extend(std::iter::repeat_n(image_token_id, still_image_count));
            for timestamps in timestamps_by_clip {
                for part in crate::video::timestamped_pair_messages("", timestamps) {
                    match part {
                        crate::video::InklingVideoPromptPart::Text(text) if !text.is_empty() => {
                            prompt_tokens.extend(encode(&format!("{text}\n"), false)?);
                        }
                        crate::video::InklingVideoPromptPart::Text(_) => {}
                        crate::video::InklingVideoPromptPart::Image => {
                            prompt_tokens.push(image_token_id);
                        }
                    }
                }
            }
            prompt_tokens.extend(tail);
        }
        InklingVideoPromptLayout::Structured(ids) => {
            if placeholder_count != still_image_count {
                anyhow::bail!(
                    "Structured Inkling video prompt contains {placeholder_count} image placeholder(s), but the request has {still_image_count} companion still image(s)"
                );
            }
            let insertion = prompt_tokens
                .windows(2)
                .rposition(|window| window == [ids.message_user, ids.content_text])
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Structured Inkling video prompt has no final user text content boundary"
                    )
                })?;
            let current_user_end = prompt_tokens[insertion + 2..]
                .iter()
                .position(|&token| token == ids.end_message)
                .map(|offset| insertion + 2 + offset)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Structured Inkling video prompt has no end marker for the final user text part"
                    )
                })?;
            if prompt_tokens[current_user_end + 1..].contains(&ids.message_user) {
                anyhow::bail!(
                    "Structured Inkling video prompt has user content after the final question boundary"
                );
            }
            if prompt_tokens
                .iter()
                .enumerate()
                .filter(|(_, token)| **token == image_token_id)
                .any(|(index, _)| index >= insertion)
            {
                anyhow::bail!(
                    "Structured Inkling companion image parts must precede the final user question"
                );
            }

            let mut inserted = Vec::new();
            for timestamps in timestamps_by_clip {
                for part in crate::video::timestamped_pair_messages("", timestamps) {
                    match part {
                        crate::video::InklingVideoPromptPart::Text(text) if !text.is_empty() => {
                            inserted.extend([ids.message_user, ids.content_text]);
                            inserted.extend(encode(&text, false)?);
                            inserted.push(ids.end_message);
                        }
                        crate::video::InklingVideoPromptPart::Text(_) => {}
                        crate::video::InklingVideoPromptPart::Image => {
                            inserted.extend([
                                ids.message_user,
                                ids.content_image,
                                image_token_id,
                                ids.end_message,
                            ]);
                        }
                    }
                }
            }
            prompt_tokens.splice(insertion..insertion, inserted);
        }
    }
    let expected = still_image_count
        .checked_add(pair_count)
        .ok_or_else(|| anyhow::anyhow!("Inkling video placeholder count overflowed"))?;
    let actual = prompt_tokens
        .iter()
        .filter(|&&token| token == image_token_id)
        .count();
    if actual != expected {
        anyhow::bail!(
            "Inkling video prompt contains {actual} image placeholder(s) after insertion, expected {expected}"
        );
    }
    Ok(())
}

/// Prepare Inkling's mixed still-image and adjacent-frame video embeddings.
///
/// The first frame of each selected pair is tiled like a normal image. The
/// matching second frame is tiled separately, then only its temporal slot-0
/// plane is copied into slot 1 of the final video-tile rows. Consequently
/// companion stills retain duplicated temporal planes and every selected pair
/// consumes one image entity in the prompt.
pub fn compute_inkling_video_embeddings<E>(
    model: &InklingVlModel,
    prompt_tokens: &mut Vec<i32>,
    still_images: &[DynamicImage],
    video_clips: &[crate::video::InklingDecodedVideo],
    prompt_layout: InklingVideoPromptLayout,
    encode: E,
) -> Result<(InputEmbeddings, InklingVideoPreparationStats)>
where
    E: FnMut(&str, bool) -> Result<Vec<i32>>,
{
    if video_clips.is_empty() {
        anyhow::bail!("Inkling video preparation requires at least one decoded clip");
    }
    let timestamps_by_clip = video_clips
        .iter()
        .map(|clip| clip.timestamps.clone())
        .collect::<Vec<_>>();
    insert_inkling_video_prompt(
        prompt_tokens,
        model.image_token_id(),
        still_images.len(),
        &timestamps_by_clip,
        prompt_layout,
        encode,
    )?;

    let video_pair_count = video_clips
        .iter()
        .map(|clip| clip.pairs.len())
        .sum::<usize>();
    let mut first_entities = Vec::with_capacity(still_images.len() + video_pair_count);
    first_entities.extend(still_images.iter());
    let mut second_entities = Vec::with_capacity(video_pair_count);
    for clip in video_clips {
        for pair in &clip.pairs {
            first_entities.push(&clip.frames[pair[0]]);
            second_entities.push(&clip.frames[pair[1]]);
        }
    }
    let processed = model
        .preprocess_image_refs(&first_entities)
        .map_err(anyhow::Error::msg)?;
    let second = model
        .preprocess_image_refs(&second_entities)
        .map_err(anyhow::Error::msg)?;
    let first_video_counts = &processed.tiles_per_image[still_images.len()..];
    if first_video_counts != second.tiles_per_image.as_slice() {
        anyhow::bail!(
            "Inkling adjacent video frames produced different tile layouts: first={first_video_counts:?}, second={:?}",
            second.tiles_per_image
        );
    }
    let video_tiles = second
        .tiles_per_image
        .iter()
        .try_fold(0usize, |total, &count| total.checked_add(count))
        .ok_or_else(|| anyhow::anyhow!("Inkling video tile count overflowed"))?;
    let video_tiles_i32 = i32::try_from(video_tiles)
        .map_err(|_| anyhow::anyhow!("Inkling video tile count exceeds the MLX i32 limit"))?;
    let second_slot0 = mlxcel_core::slice(
        &second.pixel_values,
        &[0, 0, 0, 0, 0],
        &[video_tiles_i32, 1, 40, 40, 3],
    );
    let second_slot0 = mlxcel_core::reshape(&second_slot0, &[video_tiles_i32, 40, 40, 3]);

    let stats = expand_inkling_image_tokens(
        prompt_tokens,
        model.image_token_id(),
        &processed.tiles_per_image,
    )?;
    let input_ids = prompt_ids_array(prompt_tokens);
    let embeddings = model
        .prepare_input_embeddings_with_video_slot1(
            &input_ids,
            &processed.pixel_values,
            &second_slot0,
        )
        .map_err(anyhow::Error::msg)?;
    Ok((
        embeddings,
        InklingVideoPreparationStats {
            image_blocks: stats.image_blocks,
            video_pairs: video_pair_count,
            total_image_tokens: stats.total_image_tokens,
        },
    ))
}

/// Request-scoped cache key built from the caller's per-image keys.
///
/// Used by Qwen-VL families, which pack every image of a request into a single
/// pixel tensor and cache the vision output of the whole request under one
/// key, so the key has to cover every image in order (#3265). Returns `Some`
/// only when the caller supplied exactly one key for each of the request's
/// `image_count` images; otherwise `None`, and the caller falls back to
/// [`qwen_pixel_cache_key`] over the whole tensor. Either key also covers the
/// patch grids (`grid_thw`), so the same bytes encoded at another layout never
/// share an entry.
fn qwen_request_cache_key(
    keys: Option<&[Option<CacheKey>]>,
    image_count: usize,
    grid_thw: &[(i32, i32, i32)],
) -> Option<CacheKey> {
    let keys = keys.filter(|keys| !keys.is_empty() && keys.len() == image_count)?;
    let keys: Option<Vec<CacheKey>> = keys.iter().cloned().collect();
    let request = request_hash_from_image_keys(&keys?);
    Some(CacheKey::from_hash(hash_with_grid_layout(
        &request, grid_thw,
    )))
}

/// Fallback request key for Qwen-VL: the pixel tensor's bytes plus its patch
/// grids. The flattened patches carry no shape, so the bytes alone cannot tell
/// two layouts of the same patches apart.
fn qwen_pixel_cache_key(pixel_values: &MlxArray, grid_thw: &[(i32, i32, i32)]) -> CacheKey {
    CacheKey::from_hash(hash_with_grid_layout(
        &image_hash_from_pixels(pixel_values),
        grid_thw,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QwenMediaOrdinal {
    Image(usize),
    Video(usize),
}

impl QwenMediaOrdinal {
    fn kind(self) -> QwenVisualKind {
        match self {
            Self::Image(_) => QwenVisualKind::Image,
            Self::Video(_) => QwenVisualKind::Video,
        }
    }
}

fn qwen_media_order_from_prompt(
    prompt_tokens: &[i32],
    image_token_id: i32,
    video_token_id: i32,
    image_count: usize,
    video_count: usize,
) -> Result<Vec<QwenMediaOrdinal>> {
    let mut prompt_kinds = Vec::new();
    let mut i = 0usize;
    while i < prompt_tokens.len() {
        let kind = if prompt_tokens[i] == image_token_id {
            Some(QwenVisualKind::Image)
        } else if prompt_tokens[i] == video_token_id {
            Some(QwenVisualKind::Video)
        } else {
            None
        };
        let Some(kind) = kind else {
            i += 1;
            continue;
        };
        let token_id = prompt_tokens[i];
        prompt_kinds.push(kind);
        while i < prompt_tokens.len() && prompt_tokens[i] == token_id {
            i += 1;
        }
        if i < prompt_tokens.len()
            && (prompt_tokens[i] == image_token_id || prompt_tokens[i] == video_token_id)
        {
            anyhow::bail!(
                "Qwen-VL prompt has adjacent {:?} visual token run with no framing token between \
                 media items",
                kind
            );
        }
    }

    if prompt_kinds.is_empty() {
        let mut fallback = Vec::with_capacity(image_count + video_count);
        fallback.extend((0..image_count).map(QwenMediaOrdinal::Image));
        fallback.extend((0..video_count).map(QwenMediaOrdinal::Video));
        return Ok(fallback);
    }

    let prompt_image_count = prompt_kinds
        .iter()
        .filter(|&&kind| kind == QwenVisualKind::Image)
        .count();
    let prompt_video_count = prompt_kinds
        .iter()
        .filter(|&&kind| kind == QwenVisualKind::Video)
        .count();
    if prompt_image_count != image_count || prompt_video_count != video_count {
        anyhow::bail!(
            "Qwen-VL prompt/media mismatch: prompt has {} image block(s) and {} video block(s), \
             but request decoded {} image(s) and {} video(s)",
            prompt_image_count,
            prompt_video_count,
            image_count,
            video_count
        );
    }

    let mut next_image = 0usize;
    let mut next_video = 0usize;
    let order = prompt_kinds
        .into_iter()
        .map(|kind| match kind {
            QwenVisualKind::Image => {
                let idx = next_image;
                next_image += 1;
                QwenMediaOrdinal::Image(idx)
            }
            QwenVisualKind::Video => {
                let idx = next_video;
                next_video += 1;
                QwenMediaOrdinal::Video(idx)
            }
        })
        .collect();
    Ok(order)
}

/// Return the loaded Qwen VLM runtime variants that support video input.
///
/// Qwen3-Omni is deliberately excluded: it has its own audio/image runtime and
/// has not been qualified against the Qwen-VL video processor path in this
/// issue.
pub fn qwen_video_runtime(model: &LoadedModel) -> Option<&dyn crate::qwen_vl::QwenVlRuntime> {
    match model {
        LoadedModel::Qwen2VL(model) => Some(model),
        LoadedModel::Qwen25VL(model) => Some(model),
        LoadedModel::Qwen3VL(model) => Some(model),
        LoadedModel::Qwen3VLMoe(model) => Some(model),
        LoadedModel::Qwen35VLM(model) | LoadedModel::Qwen35MoeVLM(model) => Some(model),
        LoadedModel::Qwen4ExpVLM(model) => Some(model),
        LoadedModel::MiMoV2VLM(model) => Some(model),
        _ => None,
    }
}

/// Timing and tokenizer access for rendering per-group video timestamps (#2402).
///
/// Only the Qwen3-VL family renders timestamps; see
/// [`crate::qwen_vl::QwenVlmPromptInfo::video_timestamps`].
pub struct QwenVideoTimestamps<'a> {
    /// `group_seconds[v][g]` is the timestamp, in seconds, of temporal group
    /// `g` of the `v`-th decoded video.
    pub group_seconds: &'a [Vec<f64>],
    /// Encodes marker text such as `<1.5 seconds>` without special tokens.
    pub encode_text: &'a dyn Fn(&str) -> Result<Vec<i32>>,
}

/// Resolve the per-group timestamp marker tokens for each video (#2402).
///
/// Returns `None` for a family (or request) that renders the flat, timeless
/// video layout. Otherwise returns one `Vec<Vec<i32>>` per video, in video
/// order, holding the encoded marker of every temporal group. A timestamp
/// family with videos but no timing is an error, as is any disagreement
/// between the timing and the processor-derived video grids; the caller never
/// falls back to the flat layout.
///
/// Used by: Qwen3VLModel, Qwen3VLMoeModel, Qwen35VLModel (dense and MoE).
fn qwen_video_group_prefixes(
    family_renders_timestamps: bool,
    media_order: &[QwenMediaOrdinal],
    visual_grids: &[QwenVisualGrid],
    video_count: usize,
    video_timestamps: Option<&QwenVideoTimestamps<'_>>,
) -> Result<Option<Vec<Vec<Vec<i32>>>>> {
    if !family_renders_timestamps || video_count == 0 {
        return Ok(None);
    }
    let timestamps = video_timestamps.ok_or_else(|| {
        anyhow::anyhow!(
            "Qwen-VL video request needs per-group timestamps for this model family, but no \
             video timing was provided"
        )
    })?;
    if timestamps.group_seconds.len() != video_count {
        anyhow::bail!(
            "Qwen-VL video timing covers {} video(s), but request has {}",
            timestamps.group_seconds.len(),
            video_count
        );
    }
    let mut group_prefixes = Vec::with_capacity(video_count);
    for (ordinal, item) in media_order.iter().zip(visual_grids) {
        let QwenMediaOrdinal::Video(idx) = *ordinal else {
            continue;
        };
        let seconds = &timestamps.group_seconds[idx];
        if seconds.len() != item.grid_thw.0 as usize {
            anyhow::bail!(
                "Qwen-VL video {idx} has {} temporal group(s), but {} timestamp(s) were provided",
                item.grid_thw.0,
                seconds.len()
            );
        }
        if seconds.iter().any(|secs| !secs.is_finite() || *secs < 0.0) {
            anyhow::bail!("Qwen-VL video timestamps must be finite non-negative seconds");
        }
        let prefixes = seconds
            .iter()
            .map(|&secs| (timestamps.encode_text)(&crate::qwen_vl::qwen_video_timestamp_text(secs)))
            .collect::<Result<Vec<_>>>()?;
        group_prefixes.push(prefixes);
    }
    Ok(Some(group_prefixes))
}

/// Compute Qwen-VL embeddings for a mixed image/video request.
///
/// The media order is taken from the rendered prompt when it already contains
/// image/video placeholders; otherwise it falls back to the CLI's historical
/// images-then-videos order for text-only or no-template prompts.
///
/// A family whose reference processor renders per-group video timestamps
/// (`video_timestamps`) requires `video_timestamps` whenever the request has
/// videos; passing `None` there is an error rather than a silent fall back to
/// the timeless flat layout. Families without timestamps ignore it.
///
/// `video_second_per_grid` is `temporal_patch_size / sampled fps` per clip,
/// indexed like `videos`; it is reordered into prompt order here and handed
/// to the runtime, which uses it only where the reference model spaces video
/// positions by real time (Qwen2.5-VL, Blaizzy/mlx-vlm#2760). `None` means no
/// video is timed, which is what an images-only caller passes.
#[allow(clippy::too_many_arguments)]
pub fn compute_qwen_vl_media_embeddings(
    qwen: &dyn crate::qwen_vl::QwenVlRuntime,
    prompt_tokens: &mut Vec<i32>,
    images: &[DynamicImage],
    videos: &[Vec<DynamicImage>],
    video_timestamps: Option<&QwenVideoTimestamps<'_>>,
    video_second_per_grid: Option<&[f32]>,
    image_cache_keys: Option<&[Option<CacheKey>]>,
    caches: Option<&ModelVisionCaches>,
    cache_salt_seed: Option<CacheSaltSeed>,
) -> Result<(InputEmbeddings, InsertedQwenVlmTokens)> {
    if let Some(model_path) = qwen.text_only_source() {
        return Err(crate::multimodal::qwen_vl::text_only_media_error(
            model_path,
        ));
    }
    let info = qwen.prompt_info();
    let media_order = qwen_media_order_from_prompt(
        prompt_tokens,
        info.image_token_id,
        info.video_token_id,
        images.len(),
        videos.len(),
    )?;
    if media_order.is_empty() {
        anyhow::bail!("Qwen-VL media embedding requested with no images or videos");
    }

    let media_inputs = media_order
        .iter()
        .map(|ordinal| match *ordinal {
            QwenMediaOrdinal::Image(idx) => Qwen2VLMediaInput::Image(&images[idx]),
            QwenMediaOrdinal::Video(idx) => Qwen2VLMediaInput::Video(&videos[idx]),
        })
        .collect::<Vec<_>>();
    let (pixel_values, grid_thw) = info
        .processor
        .preprocess_media_with_grid(&media_inputs)
        .map_err(anyhow::Error::msg)?;
    let visual_grids = media_order
        .iter()
        .zip(grid_thw.iter())
        .map(|(ordinal, &grid)| QwenVisualGrid {
            kind: ordinal.kind(),
            grid_thw: grid,
        })
        .collect::<Vec<_>>();
    let inserted = if let Some(group_prefixes) = qwen_video_group_prefixes(
        info.video_timestamps,
        &media_order,
        &visual_grids,
        videos.len(),
        video_timestamps,
    )? {
        insert_qwen_vl_media_tokens_timestamped(
            prompt_tokens,
            &visual_grids,
            info.spatial_merge_size,
            info.vision_start_token_id,
            info.image_token_id,
            info.video_token_id,
            &group_prefixes,
        )?
    } else {
        insert_qwen_vl_media_tokens(
            prompt_tokens,
            &visual_grids,
            info.spatial_merge_size,
            info.vision_start_token_id,
            info.image_token_id,
            info.video_token_id,
        )?
    };
    let stats = inserted
        .ok_or_else(|| anyhow::anyhow!("Qwen-VL failed to prepare visual placeholder tokens"))?;

    let active_caches = if videos.is_empty() {
        caches.filter(|c| c.enabled())
    } else {
        None
    };
    let qwen_cache_key = if active_caches.is_some() {
        qwen_request_cache_key(image_cache_keys, images.len(), &grid_thw)
            .or_else(|| Some(qwen_pixel_cache_key(&pixel_values, &grid_thw)))
            .map(|key| key.salted(cache_salt_seed))
    } else {
        None
    };

    // Per-clip timing arrives in the caller's `videos` order; the runtime
    // wants one entry per video grid in prompt order.
    let prompt_order_second_per_grid = match video_second_per_grid {
        Some(second_per_grid) => {
            if second_per_grid.len() != videos.len() {
                anyhow::bail!(
                    "Qwen-VL video timing covers {} video(s), but request has {}",
                    second_per_grid.len(),
                    videos.len()
                );
            }
            media_order
                .iter()
                .filter_map(|ordinal| match *ordinal {
                    QwenMediaOrdinal::Video(idx) => Some(second_per_grid[idx]),
                    QwenMediaOrdinal::Image(_) => None,
                })
                .collect::<Vec<_>>()
        }
        None => Vec::new(),
    };

    let input_ids_arr = prompt_ids_array(prompt_tokens);
    let embeddings = qwen.input_embeddings_with_video_timing(
        &input_ids_arr,
        &pixel_values,
        &grid_thw,
        &prompt_order_second_per_grid,
        qwen_cache_key.as_ref(),
        active_caches,
    )?;
    Ok((embeddings, stats))
}

/// Build a per-image cache key list, preferring explicit caller-supplied keys
/// and falling back to pixel-byte hashing for entries the caller left `None`.
///
/// This is used by Gemma 4 VLM which runs the vision tower once per image and
/// therefore benefits from per-image cache lookup.
///
/// Every key, explicit or fallback, is partitioned by the request's
/// `cache_salt` seed (issue #4155), so a salted request never reads or writes
/// an entry another salt (or no salt) can reach.
fn resolve_per_image_keys<F>(
    explicit: Option<&[Option<CacheKey>]>,
    count: usize,
    cache_salt_seed: Option<CacheSaltSeed>,
    mut fallback: F,
) -> Vec<Option<CacheKey>>
where
    F: FnMut(usize) -> Option<[u8; 32]>,
{
    (0..count)
        .map(|idx| {
            let key =
                if let Some(key) = explicit.and_then(|slice| slice.get(idx).cloned()).flatten() {
                    Some(key)
                } else {
                    fallback(idx).map(CacheKey::from_hash)
                };
            key.map(|key| key.salted(cache_salt_seed))
        })
        .collect()
}

pub fn prepare_vlm_embeddings<E>(
    model: &LoadedModel,
    prompt_tokens: &mut Vec<i32>,
    prompt: &str,
    images: &[DynamicImage],
    encode: E,
) -> Result<Option<PreparedVlmEmbeddings>>
where
    E: FnMut(&str, bool) -> Vec<i32>,
{
    prepare_vlm_embeddings_with_cache(
        model,
        prompt_tokens,
        prompt,
        images,
        None,
        None,
        None,
        None,
        encode,
    )
}

/// [`prepare_vlm_embeddings`] with a per-request Gemma 4 image
/// soft-token budget.
///
/// `image_soft_tokens = None` is identical to
/// [`prepare_vlm_embeddings`]. The budget must already have passed
/// [`crate::vision::processors::gemma4::validate_image_soft_tokens`]; every
/// non-Gemma-4 family ignores it.
pub fn prepare_vlm_embeddings_with_budget<E>(
    model: &LoadedModel,
    prompt_tokens: &mut Vec<i32>,
    prompt: &str,
    images: &[DynamicImage],
    image_soft_tokens: Option<usize>,
    encode: E,
) -> Result<Option<PreparedVlmEmbeddings>>
where
    E: FnMut(&str, bool) -> Vec<i32>,
{
    prepare_vlm_embeddings_with_cache(
        model,
        prompt_tokens,
        prompt,
        images,
        None,
        None,
        image_soft_tokens,
        None,
        encode,
    )
}

fn ensure_image_token_feature_cardinality<I>(
    family: &str,
    prompt_tokens: &[i32],
    image_token_id: i32,
    tiles_per_image: I,
    num_image_token: usize,
) -> Result<()>
where
    I: IntoIterator<Item = usize>,
{
    let expected = tiles_per_image
        .into_iter()
        .try_fold(0usize, |acc, tiles| {
            tiles
                .checked_mul(num_image_token)
                .and_then(|count| acc.checked_add(count))
        })
        .ok_or_else(|| anyhow::anyhow!("{family} image-token cardinality overflowed"))?;
    let actual = prompt_tokens
        .iter()
        .filter(|&&token| token == image_token_id)
        .count();
    if actual != expected {
        anyhow::bail!(
            "{family} prompt contains {actual} image token(s), but preprocessing produced {expected} image feature row(s)"
        );
    }
    Ok(())
}

/// Cache-aware wrapper for [`prepare_vlm_embeddings`].
///
/// When `caches` is `Some`, the VLM runtime is invoked through its
/// cache-aware variant. Cache keys (one per image for per-image VLM families
/// like Gemma 4, or a single request-scoped key for batch-style VLM families
/// like Qwen2.5/3-VL) are supplied via `image_cache_keys`. When no keys are
/// provided, keys are derived on the fly from the pixel tensor bytes.
///
/// Passing `caches == None` or `caches.enabled() == false` falls through to
/// the un-cached path with zero additional cost.
///
/// `image_soft_tokens` is the per-request Gemma 4 soft-token budget (`None` =
/// the checkpoint's configured budget). When set, callers that also pass
/// `image_cache_keys` must have folded the budget into those keys (see
/// [`crate::vision::feature_cache::image_hash_from_bytes_with_soft_tokens`]),
/// because the cached vision features differ per budget.
#[allow(clippy::too_many_arguments)]
pub fn prepare_vlm_embeddings_with_cache<E>(
    model: &LoadedModel,
    prompt_tokens: &mut Vec<i32>,
    prompt: &str,
    images: &[DynamicImage],
    image_cache_keys: Option<&[Option<CacheKey>]>,
    caches: Option<&ModelVisionCaches>,
    image_soft_tokens: Option<usize>,
    cache_salt_seed: Option<CacheSaltSeed>,
    mut encode: E,
) -> Result<Option<PreparedVlmEmbeddings>>
where
    E: FnMut(&str, bool) -> Vec<i32>,
{
    if let Some(VlmRuntimeRef::MuseGlimmer(model)) = model.vlm_runtime() {
        crate::multimodal::muse_glimmer_runtime::reject_muse_glimmer_text_fallback(
            model,
            prompt_tokens,
            images.len(),
        )?;
    }
    if let LoadedModel::MuseGlimmer(model) = model {
        crate::multimodal::muse_glimmer_runtime::reject_muse_glimmer_text_only_markers(
            model,
            prompt_tokens,
        )?;
    }
    // A text-only DeepSeek-V4.1 checkpoint cannot build image embeddings. Name
    // the checkpoint and the fix instead of the generic non-VLM message.
    if !images.is_empty() && matches!(model, LoadedModel::DeepSeekV41(_)) {
        return Err(anyhow::anyhow!(
            crate::vision::deepseek_v41_vl::missing_vision_tower_message()
        ));
    }
    if !images.is_empty() && matches!(model, LoadedModel::Mistral5(_)) {
        return Err(anyhow::anyhow!(crate::models::mistral5::IMAGE_REFUSAL));
    }
    if !should_prepare_vlm_embeddings(images.len(), model.is_vlm())? {
        model.validate_image_placeholders(prompt, images.len())?;
        return Ok(None);
    }

    let runtime = model
        .vlm_runtime()
        .ok_or_else(|| anyhow::anyhow!("Images provided but model has no VLM runtime"))?;

    // Only activate the cache when both the caches are present AND enabled.
    let active_caches = caches.filter(|c| c.enabled());

    match runtime {
        VlmRuntimeRef::Inkling(model) => {
            let processed = model
                .preprocess_images(images)
                .map_err(anyhow::Error::msg)?;
            let stats = expand_inkling_image_tokens(
                prompt_tokens,
                model.image_token_id(),
                &processed.tiles_per_image,
            )?;
            let input_ids = prompt_ids_array(prompt_tokens);
            let embeddings = model
                .prepare_input_embeddings(&input_ids, &processed.pixel_values)
                .map_err(anyhow::Error::msg)?;
            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::Inkling {
                    image_blocks: stats.image_blocks,
                    total_image_tokens: stats.total_image_tokens,
                }),
            }))
        }
        VlmRuntimeRef::Inkling2(model) => {
            let refs: Vec<&DynamicImage> = images.iter().collect();
            let processed = model
                .preprocess_image_refs(&refs)
                .map_err(anyhow::Error::msg)?;
            // One template placeholder per image becomes `rows * cols` slots.
            let stats = expand_inkling_image_tokens(
                prompt_tokens,
                model.image_token_id(),
                &processed.tiles_per_image(),
            )?;
            let input_ids = prompt_ids_array(prompt_tokens);
            let embeddings = model
                .prepare_input_embeddings(&input_ids, &processed)
                .map_err(anyhow::Error::msg)?;
            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::Inkling {
                    image_blocks: stats.image_blocks,
                    total_image_tokens: stats.total_image_tokens,
                }),
            }))
        }
        VlmRuntimeRef::MuseGlimmer(model) => {
            crate::multimodal::muse_glimmer_runtime::prepare_muse_glimmer_vlm_embeddings(
                model,
                prompt_tokens,
                images,
            )
            .map(Some)
        }
        VlmRuntimeRef::Qwen(qwen) => {
            let (embeddings, stats) = compute_qwen_vl_media_embeddings(
                qwen,
                prompt_tokens,
                images,
                &[],
                None,
                None,
                image_cache_keys,
                active_caches,
                cache_salt_seed,
            )?;
            let preparation = Some(VlmPreparationSummary::QwenVlm {
                image_blocks: stats.image_blocks,
                video_blocks: stats.video_blocks,
                total_image_tokens: stats.total_image_tokens,
                total_video_tokens: stats.total_video_tokens,
            });

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::PaddleOcr(paddle) => {
            let (pixel_values, grid_thw) = paddle.processor.preprocess_with_grid(images);
            let preparation = insert_qwen_vl_image_tokens(
                prompt_tokens,
                &grid_thw,
                paddle.spatial_merge_size,
                paddle.vision_start_token_id,
                paddle.image_token_id,
            )
            .map(|stats| VlmPreparationSummary::QwenVlm {
                image_blocks: stats.image_blocks,
                video_blocks: stats.video_blocks,
                total_image_tokens: stats.total_image_tokens,
                total_video_tokens: stats.total_video_tokens,
            });

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = paddle.input_embeddings(&input_ids_arr, &pixel_values, &grid_thw);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::Step3p7(step3p7) => {
            // Base + tiled-patch preprocessing, then placeholder expansion using
            // the processor's per-image layout so prompt and processor counts
            // cannot drift.
            let preprocessed = step3p7.processor.preprocess(images);
            let preparation = crate::multimodal::step3p7_prompt::insert_step3p7_image_tokens(
                prompt_tokens,
                &preprocessed.layouts,
                &step3p7.tokens,
            )
            .map(|stats| VlmPreparationSummary::Step3p7 {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
            });

            // Step-3.7 runs both passes for the whole request in one wrapper
            // call; the opportunistic vision cache is skipped for this first
            // integration (mirrors Youtu-VL / InternVL).
            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = step3p7.input_embeddings(&input_ids_arr, &preprocessed)?;

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::Oxr(model) => {
            let grids = images
                .iter()
                .map(|image| model.processor.grid(image.height(), image.width()))
                .collect::<Result<Vec<_>>>()?;
            let total_image_tokens = i32::try_from(grids.iter().map(|g| g.atoms()).sum::<usize>())?;
            let expanded = crate::vision::oxr_vl::expand_prompt(prompt, &grids)?;
            *prompt_tokens = encode(&expanded, false);
            let embeddings = model.embeddings(prompt_tokens, images, &grids)?;
            // OXR has the same variable-length start/pad/end image blocks as
            // Qwen-VL, so its preparation reports the same block and token counts.
            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::QwenVlm {
                    image_blocks: grids.len(),
                    video_blocks: 0,
                    total_image_tokens,
                    total_video_tokens: 0,
                }),
            }))
        }
        VlmRuntimeRef::DotsOcr(dots) => {
            let (pixel_values, grid_thw) = dots.processor.preprocess_with_grid(images);
            let preparation = insert_qwen_vl_image_tokens(
                prompt_tokens,
                &grid_thw,
                dots.spatial_merge_size as usize,
                dots.vision_start_token_id,
                dots.image_token_id,
            )
            .map(|stats| VlmPreparationSummary::QwenVlm {
                image_blocks: stats.image_blocks,
                video_blocks: stats.video_blocks,
                total_image_tokens: stats.total_image_tokens,
                total_video_tokens: stats.total_video_tokens,
            });

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = dots.input_embeddings(&input_ids_arr, &pixel_values, &grid_thw);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::FalconOcr(falcon) => {
            // Early fusion: "preprocessing" ends at a patch matrix, and the
            // decoder's own projector is the encoder.
            let (patches, grids) = falcon.processor.preprocess_with_grid(images);
            let token_ids = falcon.token_ids();
            let preparation = crate::falcon_ocr_prompt::insert_falcon_ocr_image_tokens(
                prompt_tokens,
                &grids,
                &token_ids,
                falcon.ocr_task_token_id,
            )
            .map(|stats| VlmPreparationSummary::FalconOcr {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
                appended_task_token: stats.appended_task_token,
            });

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings =
                falcon.input_embeddings(&input_ids_arr, prompt_tokens, &patches, &grids);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::MiniMaxM3Vl(model) => {
            // Native-resolution CLIP tower: preprocess to (pixel_values,
            // grid_thw), expand image placeholders with the shared Qwen-VL
            // helper (its `t*(h/merge)*(w/merge)` count and vision_start/+1
            // framing already match MiniMax-M3-VL: start 200029, end 200030),
            // then scatter the projected features LLaVA-style.
            let (pixel_values, grid_thw) = model.processor.preprocess_with_grid(images);
            let preparation = insert_qwen_vl_image_tokens(
                prompt_tokens,
                &grid_thw,
                model.spatial_merge_size as usize,
                model.vision_start_token_id,
                model.image_token_id,
            )
            .map(|stats| VlmPreparationSummary::QwenVlm {
                image_blocks: stats.image_blocks,
                video_blocks: stats.video_blocks,
                total_image_tokens: stats.total_image_tokens,
                total_video_tokens: stats.total_video_tokens,
            });

            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = model.input_embeddings(&input_ids_arr, &pixel_values, &grid_thw);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::MiniCPMO(minicpmo) => {
            let prepared = prepare_minicpmo_prompt_tokens(
                prompt,
                images.len(),
                minicpmo.processor.image_feature_size,
                &mut encode,
            )
            .map_err(|err| anyhow::anyhow!("{}", err))?;
            *prompt_tokens = prepared.tokens;

            let processed_images = minicpmo.processor.preprocess(images);
            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = minicpmo.get_input_embeddings(
                &input_ids_arr,
                &processed_images,
                &prepared.image_bounds,
            );

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::MiniCPMO {
                    image_slots: prepared.image_slots,
                    total_tokens: prompt_tokens.len(),
                }),
            }))
        }
        // MiniCPM-V 4.6 reuses MiniCPM-O's `<image>`/`</image>` bounds, but its
        // block is `<image_id>{i}</image_id><image>` + `<|image_pad|>` * N +
        // `</image>` followed by `\n` (`MiniCPMV4_6Processor`, see
        // `minicpmv46_prompt`), and it runs a Qwen3.5 text backbone with the
        // VitMerger+Merger vision pipeline instead of the resampler.
        VlmRuntimeRef::MiniCPMV46(minicpmv46) => {
            let (processed_images, prepared) =
                minicpmv46.prepare_images(images, prompt, &mut encode)?;
            *prompt_tokens = prepared.tokens;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            minicpmv46.prepare_canvas(prompt_tokens, &processed_images)?;
            let embeddings = minicpmv46.get_input_embeddings(
                &input_ids_arr,
                &processed_images,
                &prepared.image_bounds,
            )?;

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::MiniCPMO {
                    image_slots: prepared.image_slots,
                    total_tokens: prompt_tokens.len(),
                }),
            }))
        }
        VlmRuntimeRef::Moondream3(moondream3) => {
            let prepared = prepare_moondream3_prompt_tokens(prompt, images.len(), &mut encode)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            *prompt_tokens = prepared.tokens;

            let processed_image = moondream3.processor.preprocess_image(&images[0]);
            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = moondream3.get_input_embeddings(&input_ids_arr, &processed_image);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::Moondream3 {
                    mode: prepared.mode,
                    total_tokens: prompt_tokens.len(),
                    prefix_tokens: moondream3.prefix_token_count(),
                }),
            }))
        }
        VlmRuntimeRef::Moondream2(moondream2) => {
            let prepared = prepare_moondream2_prompt_tokens(
                prompt,
                images.len(),
                moondream2.prompt_style,
                &mut encode,
            )
            .map_err(|err| anyhow::anyhow!("{}", err))?;
            *prompt_tokens = prepared.tokens;

            let processed_image = moondream2.processor.preprocess_image(&images[0]);
            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = moondream2.get_input_embeddings(&input_ids_arr, &processed_image);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::Moondream2 {
                    mode: prepared.mode,
                    total_tokens: prompt_tokens.len(),
                    prefix_tokens: moondream2.prefix_token_count(),
                }),
            }))
        }
        VlmRuntimeRef::Gemma3n(gemma3n_vl) => {
            let preparation = match model.image_token_block_info() {
                Some(info) => apply_image_token_blocks(prompt_tokens, info, images.len())?
                    .map(VlmPreparationSummary::ImageBlocks),
                None => None,
            };

            let pixel_values = gemma3n_vl.processor.preprocess(images);
            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = gemma3n_vl.get_input_embeddings(&input_ids_arr, &pixel_values);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::Gemma4(gemma4_vl) => {
            // The placeholder expansion below is derived from the
            // `num_soft_tokens` the preprocessor actually produced for THIS
            // call's budget, not from the budget itself. That is what keeps the
            // prompt's image-token run exactly as long as the feature rows the
            // vision tower will emit; recomputing the count from the budget
            // independently would desync the two whenever the resize rounds
            // down to a smaller patch grid than the budget allows.
            let processed_images = gemma4_vl
                .processor
                .preprocess_with_budget(images, image_soft_tokens);
            let num_soft_tokens: Vec<usize> = processed_images
                .iter()
                .map(|image| image.num_soft_tokens)
                .collect();
            expand_gemma4_image_tokens(
                prompt_tokens,
                gemma4_vl.image_token_id,
                gemma4_vl.boi_token_id,
                gemma4_vl.eoi_token_id,
                &num_soft_tokens,
            )?;

            // Build per-image cache keys when caching is enabled. Explicit
            // keys supplied by the caller take precedence over hashing the
            // pixel tensor, which matches the "path > hash" policy.
            let gemma4_keys: Option<Vec<Option<CacheKey>>> = if active_caches.is_some() {
                Some(resolve_per_image_keys(
                    image_cache_keys,
                    processed_images.len(),
                    cache_salt_seed,
                    |i| {
                        processed_images[i]
                            .pixel_values
                            .as_ref()
                            .map(image_hash_from_pixels)
                    },
                ))
            } else {
                None
            };

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = gemma4_vl
                .get_input_embeddings_with_audio_and_cache(
                    &input_ids_arr,
                    &processed_images,
                    None,
                    None,
                    gemma4_keys.as_deref(),
                    active_caches.map(|c| &c.single),
                )
                .map_err(|e| anyhow::anyhow!(e))?;

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::Gemma4 {
                    image_slots: processed_images.len(),
                    total_tokens: prompt_tokens.len(),
                }),
            }))
        }
        VlmRuntimeRef::Gemma4Unified(unified) => {
            // Encoder-free patch projector: preprocess to flat patch matrices +
            // 2-D positions, expand BOI/IMAGE/EOI placeholders, then merge.
            // Same lockstep rule as the Gemma4 arm: the placeholder expansion
            // below counts the `num_soft_tokens` this call actually produced,
            // which is the real (unpadded) patch count, not the budget.
            let processed_images = unified
                .processor
                .preprocess_with_budget(images, image_soft_tokens);
            let num_soft_tokens: Vec<usize> = processed_images
                .iter()
                .map(|image| image.num_soft_tokens)
                .collect();
            expand_gemma4_image_tokens(
                prompt_tokens,
                unified.image_token_id,
                unified.boi_token_id,
                unified.eoi_token_id,
                &num_soft_tokens,
            )?;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = unified.get_input_embeddings(&input_ids_arr, &processed_images);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::Gemma4 {
                    image_slots: processed_images.len(),
                    total_tokens: prompt_tokens.len(),
                }),
            }))
        }
        VlmRuntimeRef::Phi4MM(phi4mm) => {
            let processed_images = phi4mm.processor.preprocess(images);
            let prepared = prepare_phi4mm_prompt_tokens(prompt, images.len(), 0, &mut encode)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            let image_sizes: Vec<usize> = processed_images
                .iter()
                .map(|image| image.num_img_tokens)
                .collect();
            *prompt_tokens = expand_phi4mm_placeholders(&prepared.tokens, &image_sizes, &[])
                .map_err(anyhow::Error::msg)?;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = phi4mm
                .get_input_embeddings(&input_ids_arr, &processed_images)
                .map_err(anyhow::Error::msg)?;

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::Phi4MM {
                    image_slots: prepared.image_slots,
                    total_tokens: prompt_tokens.len(),
                }),
            }))
        }
        VlmRuntimeRef::Phi4SigLip(phi4_siglip) => {
            let prepared = prepare_phi4_siglip_prompt_tokens(prompt, images.len(), &mut encode)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            *prompt_tokens = prepared.tokens;

            let processed_images = phi4_siglip.processor.preprocess(images);
            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = phi4_siglip.get_input_embeddings(&input_ids_arr, &processed_images);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::Phi4SigLip {
                    image_slots: prepared.image_slots,
                    total_tokens: prompt_tokens.len(),
                }),
            }))
        }
        VlmRuntimeRef::Molmo(molmo) => {
            // Molmo v1 builds the `<im_start>…<im_end>` token block as explicit
            // IDs, then prepends an EOS-as-BOS token to the whole sequence. The
            // model-local processor also wraps text as ` User: ... Assistant:`
            // and shifts `image_input_idx` by one after inserting BOS.
            let proc_out = molmo.processor.preprocess_image(&images[0]);

            let molmo_prompt = format_molmo_v1_prompt_for_processor(prompt);
            let prompt_text_ids = encode(&molmo_prompt, false);
            let mut combined =
                Vec::with_capacity(1 + proc_out.image_token_ids.len() + prompt_text_ids.len());
            combined.push(MOLMO_V1_BOS_TOKEN_ID);
            combined.extend(proc_out.image_token_ids.clone());
            combined.extend(prompt_text_ids);
            *prompt_tokens = combined;

            let image_input_idx_shifted =
                shift_molmo_v1_image_input_idx_for_bos(&proc_out.image_input_idx);
            let pixel_values =
                mlxcel_core::from_slice_f32(&proc_out.pixel_values, &proc_out.pixel_values_shape);
            let image_input_idx = mlxcel_core::from_slice_i32(
                &image_input_idx_shifted,
                &[proc_out.image_input_idx_len],
            );
            let image_masks =
                mlxcel_core::from_slice_f32(&proc_out.image_masks, &proc_out.image_masks_shape);
            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = molmo.get_input_embeddings(
                &input_ids_arr,
                &pixel_values,
                &image_input_idx,
                &image_masks,
            );

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::Molmo {
                    total_tokens: prompt_tokens.len(),
                }),
            }))
        }
        VlmRuntimeRef::JinaVlm(jina) => {
            let prepared = prepare_jina_vlm_inputs(jina, prompt, images, &mut encode);
            *prompt_tokens = prepared.tokens;

            let pixel_values =
                mlxcel_core::from_slice_f32(&prepared.pixel_values, &prepared.pixel_values_shape);
            let image_masks =
                mlxcel_core::from_slice_f32(&prepared.image_masks, &prepared.image_masks_shape);
            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = jina.get_input_embeddings(
                &input_ids_arr,
                &pixel_values,
                &prepared.image_input_idx,
                &image_masks,
            );

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::JinaVlm {
                    image_blocks: images.len(),
                    image_tokens: prepared.image_tokens,
                    total_tokens: prompt_tokens.len(),
                }),
            }))
        }
        VlmRuntimeRef::Molmo2(molmo2) => {
            let proc_out = molmo2.processor.preprocess_image(&images[0]);
            let image_token_str = molmo2.processor.get_image_tokens(&proc_out.image_grid);
            let text = if prompt.contains("<|image|>") {
                prompt.replace("<|image|>", &image_token_str)
            } else {
                format!("{}{}", image_token_str, prompt)
            };
            *prompt_tokens = encode(&text, true);

            let pixel_values =
                mlxcel_core::from_slice_f32(&proc_out.pixel_values, &proc_out.pixel_values_shape);
            let image_token_pooling = mlxcel_core::from_slice_i32(
                &proc_out.image_token_pooling,
                &proc_out.image_token_pooling_shape,
            );
            let image_grids = mlxcel_core::from_slice_i32(&proc_out.image_grid, &[4]);
            let image_num_crops = mlxcel_core::from_slice_i32(&[proc_out.image_num_crops], &[1]);
            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = molmo2.get_input_embeddings(
                &input_ids_arr,
                &pixel_values,
                &image_token_pooling,
                &image_grids,
                &image_num_crops,
            );

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::Molmo2 {
                    total_tokens: prompt_tokens.len(),
                }),
            }))
        }
        VlmRuntimeRef::MolmoPoint(molmo_point) => {
            let proc_out = molmo_point.processor.preprocess_image(&images[0]);
            let image_token_str = molmo_point.processor.get_image_tokens(&proc_out.image_grid);
            let text = if prompt.contains("<|image|>") {
                prompt.replace("<|image|>", &image_token_str)
            } else {
                format!("{image_token_str}{prompt}")
            };
            *prompt_tokens = encode(&text, true);

            let pixel_values =
                mlxcel_core::from_slice_f32(&proc_out.pixel_values, &proc_out.pixel_values_shape);
            let image_token_pooling = mlxcel_core::from_slice_i32(
                &proc_out.image_token_pooling,
                &proc_out.image_token_pooling_shape,
            );
            let image_grids = mlxcel_core::from_slice_i32(&proc_out.image_grid, &[4]);
            let image_num_crops = mlxcel_core::from_slice_i32(&[proc_out.image_num_crops], &[1]);
            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = molmo_point.get_input_embeddings(
                &input_ids_arr,
                &pixel_values,
                &image_token_pooling,
                &image_grids,
                &image_num_crops,
            );

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::MolmoPoint {
                    total_tokens: prompt_tokens.len(),
                }),
            }))
        }
        VlmRuntimeRef::Phi3V(phi3v) => {
            let preparation = if let Some(prepared) =
                prepare_phi3v_prompt_tokens(prompt, images.len(), &mut encode, |image_num| {
                    let image = &images[image_num - 1];
                    phi3v
                        .processor
                        .calc_num_image_tokens(image.width(), image.height())
                }) {
                *prompt_tokens = prepared.tokens;
                Some(VlmPreparationSummary::Phi3V {
                    image_slots: prepared.image_slots,
                    total_tokens: prompt_tokens.len(),
                })
            } else {
                None
            };

            let (pixel_values, image_sizes) = phi3v.processor.preprocess(images);
            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings =
                phi3v.get_input_embeddings(&input_ids_arr, &pixel_values, &image_sizes);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::NemotronHNanoOmni(model) => {
            // Per-image dynamic-resolution preprocessing produces a
            // distinct `num_tokens` per image. We expand each
            // `<image>`-style placeholder in the existing prompt token
            // stream into `image_start + img_context * n + image_end`
            // (mirrors upstream `processing_nemotron_h_nano_omni`).
            let processed_images = model.processor.preprocess_batch(images);
            let placeholder = model.config.img_context_token_id;
            let image_start = model.config.image_start_token_id;
            let image_end = model.config.image_end_token_id;

            // Count placeholder occurrences. Each occurrence consumes
            // one preprocessed image; if the prompt has no placeholder
            // (e.g., legacy callers passing only an image), we prepend
            // one block per image so the runtime always sees the
            // image-context tokens before any text tokens.
            let placeholder_positions: Vec<usize> = prompt_tokens
                .iter()
                .enumerate()
                .filter_map(|(idx, &tok)| if tok == placeholder { Some(idx) } else { None })
                .collect();

            let mut expanded: Vec<i32> = Vec::with_capacity(
                prompt_tokens.len()
                    + processed_images
                        .iter()
                        .map(|img| img.num_tokens + 2)
                        .sum::<usize>(),
            );

            if placeholder_positions.is_empty() {
                for image in processed_images.iter() {
                    if image_start != 0 {
                        expanded.push(image_start);
                    }
                    for _ in 0..image.num_tokens {
                        expanded.push(placeholder);
                    }
                    if image_end != 0 {
                        expanded.push(image_end);
                    }
                }
                expanded.extend_from_slice(prompt_tokens);
            } else {
                let mut image_idx = 0usize;
                for &token in prompt_tokens.iter() {
                    if token == placeholder && image_idx < processed_images.len() {
                        let image = &processed_images[image_idx];
                        if image_start != 0 {
                            expanded.push(image_start);
                        }
                        for _ in 0..image.num_tokens {
                            expanded.push(placeholder);
                        }
                        if image_end != 0 {
                            expanded.push(image_end);
                        }
                        image_idx += 1;
                    } else {
                        expanded.push(token);
                    }
                }
            }
            *prompt_tokens = expanded;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = model.get_input_embeddings(&input_ids_arr, &processed_images);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::NemotronHNanoOmni {
                    image_slots: processed_images.len(),
                    total_tokens: prompt_tokens.len(),
                }),
            }))
        }
        VlmRuntimeRef::YoutuVL(youtu) => {
            // Preprocess images into the flattened-patch + spatial_shapes
            // contract that Youtu-VL's vision tower expects.
            let (pixel_values, spatial_shapes) = youtu
                .processor
                .try_preprocess_with_spatial(images)
                .map_err(|err| anyhow::anyhow!("Youtu-VL image preprocessing failed: {err}"))?;

            // Expand the template's `<|image_pad|>` placeholders (or splice
            // framed runs when there are none) so the prompt carries one image
            // token per merged feature, as the checkpoint's processor does.
            let preparation = insert_youtu_vl_image_tokens(
                prompt_tokens,
                &spatial_shapes,
                youtu.spatial_merge_size,
                youtu.vision_start_token_id,
                youtu.vision_end_token_id,
                youtu.image_token_id,
            )
            .map_err(|err| anyhow::anyhow!("Youtu-VL prompt preparation failed: {err}"))?
            .map(|stats| VlmPreparationSummary::YoutuVL {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
            });

            // Drop any opportunistic cache wiring for now — Youtu-VL processes
            // every image's pixels in one tower call, but we can revisit later
            // to avoid recomputation across multi-turn requests sharing the
            // same image set. Skipping the cache here keeps the first
            // integration small and easy to validate.
            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = youtu
                .get_input_embeddings(&input_ids_arr, &pixel_values, &spatial_shapes)
                .map_err(|err| anyhow::anyhow!(err))?;

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::InternVL(internvl) => {
            // Dynamic tiling: each image becomes `tiles` 448x448 tiles
            // (plus a thumbnail when split). Each tile contributes
            // `num_image_token` (256) image-feature tokens.
            let (pixel_values, tiles_per_image) = internvl.processor.preprocess_with_tiles(images);

            let preparation = insert_internvl_image_tokens(
                prompt,
                prompt_tokens,
                &tiles_per_image,
                internvl.num_image_token,
                internvl.img_start_token_id,
                internvl.image_context_token_id,
                internvl.img_end_token_id,
                &mut encode,
            )
            .map(|stats| VlmPreparationSummary::InternVL {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
            });

            // InternVL processes all tiles for the request in one tower call;
            // skip the opportunistic vision cache for the first integration
            // (mirrors the Youtu-VL decision).
            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = internvl.get_input_embeddings(&input_ids_arr, &pixel_values);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::Plamo2Vl(plamo) => {
            // One shared context budget tiles every image (at most 4 tiles
            // for a single image), then the fixed instruction template is
            // assembled around the text and each image block is sized to its
            // tile count. `prompt` is the raw `-p` text (CLI) or the builtin
            // template's render (server); the builder converges both.
            let (pixel_values, tiles_per_image) = plamo
                .processor
                .preprocess_with_tiles(images)
                .map_err(|err| anyhow::anyhow!(err))?;
            let ids = Plamo2VlImageTokenIds {
                bos: plamo.bos_token_id,
                img_start: plamo.img_start_token_id,
                image: plamo.image_token_id,
                img_end: plamo.img_end_token_id,
            };
            let (tokens, stats) = prepare_plamo2_vl_prompt_tokens(
                prompt,
                &tiles_per_image,
                plamo.num_image_token,
                ids,
                &mut encode,
            )
            .map_err(|err| anyhow::anyhow!(err))?;
            *prompt_tokens = tokens;
            ensure_image_token_feature_cardinality(
                "PLaMo 2.1 VL",
                prompt_tokens,
                plamo.image_token_id,
                tiles_per_image.iter().copied(),
                plamo.num_image_token,
            )?;
            tracing::debug!(
                image_blocks = stats.image_blocks,
                total_tiles = stats.total_tiles,
                total_image_tokens = stats.total_image_tokens,
                total_tokens = prompt_tokens.len(),
                "PLaMo 2.1 VL prompt prepared"
            );

            // All tiles go through the tower in one call; the opportunistic
            // vision cache is off, as for InternVL and GOT-OCR.
            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = plamo
                .get_input_embeddings(&input_ids_arr, &pixel_values, stats.total_image_tokens)
                .map_err(|err| anyhow::anyhow!(err))?;
            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::Plamo2Vl {
                    image_blocks: stats.image_blocks,
                    total_tiles: stats.total_tiles,
                    total_image_tokens: stats.total_image_tokens,
                    total_tokens: prompt_tokens.len(),
                    pre_templated: stats.pre_templated,
                }),
            }))
        }
        VlmRuntimeRef::NemotronParseV35(model) => {
            let [page] = images else {
                anyhow::bail!("Nemotron 3.5 Parse requires one page image")
            };
            let control = if prompt.is_empty() {
                "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
            } else {
                prompt
            };
            *prompt_tokens = encode(control, false);
            let text_len = prompt_tokens.len();
            let embeddings = model.prepare(prompt_tokens, page)?;
            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::VisualPrefix {
                    prefix_len: prompt_tokens.len() - text_len,
                }),
            }))
        }
        VlmRuntimeRef::GotOcr(got) => {
            // GOT ships no chat template of its own, so `prompt` is either the
            // raw `-p` instruction (CLI) or the render of the builtin GOT
            // template (server). The builder recognizes the framing and wraps
            // only what needs wrapping, so both converge on one prompt.
            let (tokens, stats) =
                prepare_got_prompt_tokens(prompt, images.len(), got.image_token_len, &mut encode)
                    .map_err(|err| anyhow::anyhow!("{}", err))?;
            *prompt_tokens = tokens;

            // The scatter writes one feature row per `<imgpad>`. If the
            // tokenizer resolved the tags to something other than the
            // checkpoint's ids (a HunYuan special table, say) the placeholder
            // count collapses to zero and this is where that surfaces, rather
            // than as a model that quietly ignores the page.
            ensure_image_token_feature_cardinality(
                "GOT-OCR 2.0",
                prompt_tokens,
                got.im_patch_token_id,
                (0..images.len()).map(|_| 1usize),
                got.image_token_len,
            )?;

            let pixel_values = got.processor.preprocess(images);

            // One 1024x1024 view per request, so the opportunistic vision cache
            // buys nothing here (it is off for InternVL and Youtu-VL too).
            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = got.get_input_embeddings(&input_ids_arr, &pixel_values);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::GotOcr {
                    image_blocks: stats.image_blocks,
                    total_image_tokens: stats.total_image_tokens,
                    total_tokens: prompt_tokens.len(),
                    pre_templated: stats.pre_templated,
                }),
            }))
        }
        VlmRuntimeRef::MageVl(mage) => {
            // Refuse before preprocessing when the checkpoint shipped no tower.
            if mage.vision.is_none() {
                return Err(crate::qwen_vl::text_only_media_error(&mage.model_path));
            }
            let (pixel_values, grid_thw) = mage.processor.preprocess_with_grid(images);

            // Qwen2-VL framing and expansion: each `<|image_pad|>` becomes
            // `t*h*w / merge^2` pads. The decoder uses plain 1-D positions,
            // so no MRoPE state is built (deliberately not `QwenVlRuntime`).
            let inserted = insert_qwen_vl_image_tokens(
                prompt_tokens,
                &grid_thw,
                mage.spatial_merge_size,
                mage.token_ids.vision_start_token_id,
                mage.token_ids.image_token_id,
            );
            let merge = mage.spatial_merge_size.max(1);
            let per_image: Vec<usize> = grid_thw
                .iter()
                .map(|&(t, h, w)| (t * h * w) as usize / (merge * merge))
                .collect();
            ensure_image_token_feature_cardinality(
                "Mage-VL",
                prompt_tokens,
                mage.token_ids.image_token_id,
                per_image.iter().copied(),
                1,
            )?;
            let preparation = inserted.map(|stats| VlmPreparationSummary::MageVl {
                images: stats.image_blocks,
                image_tokens: stats.total_image_tokens.max(0) as usize,
            });

            // One tower call per request; the opportunistic vision cache stays
            // off for this first integration (mirrors LLM-jp-VL / GOT-OCR).
            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = mage.get_input_embeddings(&input_ids_arr, &pixel_values, &grid_thw)?;

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::LlmJpVl(llmjp) => {
            // Upstream sizes the dynamic-tiling budget per request from what is
            // left of the tokenizer context after the prompt text, because each
            // tile costs `image_seq_length` tokens. A short prompt saturates at
            // the checkpoint's `max_dynamic_patch` (12); a long one falls back
            // toward a single tile rather than overrunning the context.
            let text_tokens = text_token_count(prompt_tokens, llmjp.image_context_token_id);
            let tile_budget = llmjp.tile_budget(text_tokens, images.len());
            let (pixel_values, tiles_per_image) = llmjp
                .processor
                .preprocess_with_tiles_max(images, tile_budget);

            let preparation = insert_llmjp_image_tokens(
                prompt,
                prompt_tokens,
                &tiles_per_image,
                llmjp.num_image_token,
                llmjp.img_start_token_id,
                llmjp.image_context_token_id,
                llmjp.img_end_token_id,
                &mut encode,
            )
            .map(|stats| VlmPreparationSummary::LlmJpVl {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
                total_tiles: tiles_per_image.iter().sum(),
                tile_budget,
            });

            // Guard the scatter: `merge_llava` writes one feature row per
            // `<|image_pad|>` position, so a placement bug that lost or
            // duplicated a block would otherwise surface as garbled output
            // rather than an error.
            ensure_image_token_feature_cardinality(
                "LLM-jp-VL",
                prompt_tokens,
                llmjp.image_context_token_id,
                tiles_per_image.iter().copied(),
                llmjp.num_image_token,
            )?;

            // All tiles for the request go through the tower in one call; the
            // opportunistic vision cache stays off for this first integration
            // (mirrors the InternVL / Youtu-VL decision).
            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = llmjp.get_input_embeddings(&input_ids_arr, &pixel_values);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::Mllama(mllama) => {
            // Llama 3.2 Vision keeps image features out of the token stream and
            // consults them through gated cross-attention. Preprocess the
            // image(s), run the tower + projector, and stash the resulting
            // cross-attention states in the model's fallback slot; the server
            // binds that slot to the request's sequence id right after this
            // returns (#2567), so the sequence's prefill and decode steps
            // attend to it. No merged embeddings are produced (the `<|image|>`
            // placeholder already sits in the prompt), so return `None` and let
            // the standard forward path pick up the bound state.
            let _ = active_caches;
            let _ = image_cache_keys;
            let inputs = mllama.processor.process(images);
            mllama.prepare_cross_attention_states(&inputs);
            Ok(None)
        }
        VlmRuntimeRef::GraniteDocling(model) => {
            use crate::multimodal::granite_docling_prompt::{check_placeholders, expand_pages};
            check_placeholders(prompt, images.len())?;
            let (pages, grids): (Vec<_>, Vec<_>) = images
                .iter()
                .map(|image| model.processor.preprocess(image))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .unzip();
            let tokens_per_tile = model.processor.image_seq_len;
            let expanded = expand_pages(prompt, &grids, tokens_per_tile)?;
            // Preserve the caller's BOS policy when re-tokenizing the full
            // rendered text, including BPE joins across the image boundary.
            let add_special = encode(prompt, false) != *prompt_tokens;
            let ids = encode(&expanded, add_special);
            ensure_image_token_feature_cardinality(
                "Granite Docling",
                &ids,
                model.image_token_id,
                grids.iter().map(|grid| grid.tile_count()),
                tokens_per_tile,
            )?;
            let embeddings = model
                .get_input_embeddings_with_cache(
                    &prompt_ids_array(&ids),
                    &pages,
                    active_caches.map(|c| &c.deepstack),
                    cache_salt_seed,
                )
                .map_err(anyhow::Error::msg)?;
            *prompt_tokens = ids;
            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::GraniteDocling {
                    image_blocks: pages.len(),
                    total_image_tokens: grids
                        .iter()
                        .map(|grid| grid.tile_count() * tokens_per_tile)
                        .sum(),
                }),
            }))
        }
        VlmRuntimeRef::SmolVLM(smolvlm) => {
            // Each image becomes `tiles` square tiles (a single global tile when
            // splitting is disabled, or a `rows x cols` grid plus a global tile
            // when enabled). Each tile contributes `num_image_token` compressed
            // image-feature tokens.
            let (pixel_values, tiles_per_image) = smolvlm.processor.preprocess_with_tiles(images);

            let preparation = insert_smolvlm_image_tokens(
                prompt_tokens,
                &tiles_per_image,
                smolvlm.num_image_token,
                smolvlm.image_token_id,
                |marker| smolvlm.encode_prompt_marker(marker, &mut encode),
            )
            .map(|stats| VlmPreparationSummary::SmolVLM {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
            });
            ensure_image_token_feature_cardinality(
                "SmolVLM",
                prompt_tokens,
                smolvlm.image_token_id,
                tiles_per_image
                    .iter()
                    .copied()
                    .map(|layout| layout.total_tiles()),
                smolvlm.num_image_token,
            )?;

            // SmolVLM processes all tiles for the request in one tower call;
            // skip the opportunistic vision cache for the first integration
            // (mirrors the InternVL / Youtu-VL decision).
            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = smolvlm.get_input_embeddings(&input_ids_arr, &pixel_values);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::Idefics2(idefics2) => {
            // Each image becomes a single full-resolution square tile (splitting
            // disabled for this first port). Each tile contributes
            // `num_image_token` (64) perceiver-compressed image-feature tokens.
            let (pixel_values, tiles_per_image) = idefics2.processor.preprocess_with_tiles(images);

            // Idefics2 frames each image with `<fake_token_around_image>` only;
            // keep it off the SmolVLM row/global framing path.
            let preparation = insert_idefics2_image_tokens(
                prompt_tokens,
                &tiles_per_image,
                idefics2.num_image_token,
                idefics2.image_token_id,
                idefics2.fake_image_token_id,
            )
            .map(|stats| VlmPreparationSummary::Idefics2 {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
            });
            ensure_image_token_feature_cardinality(
                "Idefics2",
                prompt_tokens,
                idefics2.image_token_id,
                tiles_per_image.iter().copied(),
                idefics2.num_image_token,
            )?;

            // Idefics2 runs every tile in one tower call; skip the opportunistic
            // vision cache for this first integration (mirrors the SmolVLM decision).
            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = idefics2.get_input_embeddings(&input_ids_arr, &pixel_values);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::Lfm2Vl(lfm2vl) => {
            // Each image is packed at its native patch count; the tower + connector
            // run per image and produce `ceil(h/f)*ceil(w/f)` compressed tokens.
            let (pixel_values, layouts) = lfm2vl.processor.preprocess_with_grid(images);

            let preparation = crate::multimodal::lfm2_vl_prompt::insert_lfm2_vl_image_tokens(
                prompt_tokens,
                &layouts,
                lfm2vl.downsample_factor,
                lfm2vl.image_token_id,
                lfm2vl.image_start_id,
                lfm2vl.image_end_id,
                &lfm2vl.img_row_col_ids,
                lfm2vl.img_thumbnail_id,
                lfm2vl.use_image_special_tokens,
            )
            .map(|stats| {
                stats.map(|stats| VlmPreparationSummary::Lfm2Vl {
                    image_blocks: stats.image_blocks,
                    total_image_tokens: stats.total_image_tokens,
                })
            })?;

            let lfm2_keys: Option<Vec<Option<CacheKey>>> = if active_caches.is_some() {
                let mut patch_ranges = Vec::with_capacity(layouts.len());
                let mut offset = 0i32;
                for layout in &layouts {
                    let count: i32 = layout.views.iter().map(|&(h, w)| h * w).sum();
                    patch_ranges.push((offset, count));
                    offset += count;
                }
                Some(resolve_per_image_keys(
                    image_cache_keys,
                    layouts.len(),
                    cache_salt_seed,
                    |idx| {
                        let (start, count) = patch_ranges[idx];
                        if count <= 0 {
                            return None;
                        }
                        let patches = mlxcel_core::slice(
                            &pixel_values,
                            &[0, start, 0],
                            &[1, start + count, lfm2vl.patch_dim],
                        );
                        Some(image_hash_from_pixels(&patches))
                    },
                ))
            } else {
                None
            };

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = lfm2vl.get_input_embeddings_with_cache(
                &input_ids_arr,
                &pixel_values,
                &layouts,
                lfm2_keys.as_deref(),
                active_caches.map(|c| &c.single),
            );

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::Lfm3Vl(lfm3vl) => {
            // Images reuse the Qwen smart resize; the tower and projector run
            // once over the request's patches and each `<|image|>` expands to
            // `h*w / merge^2` placeholder rows.
            let (pixel_values, grid_thw) = lfm3vl
                .processor
                .preprocess_images(images)
                .map_err(anyhow::Error::msg)?;
            let stats = crate::multimodal::lfm3_vl_prompt::expand_lfm3_vl_image_tokens(
                prompt_tokens,
                lfm3vl.image_token_id,
                &grid_thw,
                lfm3vl.spatial_merge_size,
            )
            .map(|stats| VlmPreparationSummary::Lfm3Vl {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
            })?;

            // The opportunistic vision cache is not wired for the first
            // integration (mirrors the SmolVLM / Idefics2 decision).
            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let pixels = crate::vision::lfm3_vl::Lfm3VlPixels {
                pixel_values,
                grid_thw,
            };
            let embeddings = lfm3vl
                .get_input_embeddings(&input_ids_arr, Some(&pixels), None)
                .map_err(anyhow::Error::msg)?;
            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(stats),
            }))
        }
        VlmRuntimeRef::Lfm3Omni(omni) => {
            // The same LFM3-VL image path, but the embedding pass scatters into
            // the Omni model (vision first, then any speech the caller also
            // supplied through the dedicated audio branch).
            *prompt_tokens = crate::vision::processors::lfm3_omni::wrap_media_tokens(
                std::mem::take(prompt_tokens),
                omni.vision_start_token_id(),
                omni.vision_end_token_id(),
                &[
                    omni.image_token_id(),
                    omni.video_token_id(),
                    omni.config.audio.audio_token_id,
                ],
            );
            let (pixel_values, grid_thw) = omni
                .processor
                .preprocess_images(images)
                .map_err(anyhow::Error::msg)?;
            let stats = crate::multimodal::lfm3_vl_prompt::expand_lfm3_vl_image_tokens(
                prompt_tokens,
                omni.image_token_id(),
                &grid_thw,
                omni.spatial_merge_size(),
            )
            .map(|stats| VlmPreparationSummary::Lfm3Vl {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
            })?;
            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let pixels = crate::vision::lfm3_vl::Lfm3VlPixels {
                pixel_values,
                grid_thw,
            };
            let embeddings = omni
                .get_input_embeddings(
                    &input_ids_arr,
                    Some(&pixels),
                    None,
                    &crate::audio::lfm3_audio::SlotMedia::default(),
                )
                .map_err(anyhow::Error::msg)?;
            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(stats),
            }))
        }
        VlmRuntimeRef::LlavaOnevision(model) => Ok(Some(PreparedVlmEmbeddings {
            embeddings: crate::multimodal::llava_onevision::prepare_media(
                model,
                prompt_tokens,
                images,
                &[],
            )?,
            preparation: None,
        })),
        VlmRuntimeRef::GraniteVision(granite) => {
            // AnyRes tiling: each image becomes `1 + n_tiles_h*n_tiles_w` tiles
            // (base tile + grid), and packs into `729 + H*(W+1)` merged tokens.
            let (pixel_values, infos) = granite.processor.preprocess_with_tiles(images);

            let preparation =
                crate::multimodal::granite_vision_prompt::insert_granite_vision_image_tokens(
                    prompt_tokens,
                    &infos,
                    granite.image_token_index,
                    granite.feature_side,
                    granite.base_tokens,
                )
                .map(|stats| VlmPreparationSummary::GraniteVision {
                    image_blocks: stats.image_blocks,
                    total_image_tokens: stats.total_image_tokens,
                    spliced: stats.spliced,
                });

            // Granite Vision runs every tile in one tower call; skip the
            // opportunistic vision cache for this first integration.
            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = granite.get_input_embeddings(&input_ids_arr, &pixel_values, &infos);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::Granite4Vision(granite4) => {
            // AnyRes tiling at grid side 12 (patch 16, downsample /2); each image
            // packs into `144 + H*(W+1)` tokens per injected stream.
            let (pixel_values, infos) = granite4.processor.preprocess_with_tiles(images);

            let preparation =
                crate::multimodal::granite_vision_prompt::insert_granite_vision_image_tokens(
                    prompt_tokens,
                    &infos,
                    granite4.image_token_index,
                    granite4.feature_side,
                    granite4.base_tokens,
                )
                .map(|stats| VlmPreparationSummary::Granite4Vision {
                    image_blocks: stats.image_blocks,
                    total_image_tokens: stats.total_image_tokens,
                    spliced: stats.spliced,
                });

            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = granite4.get_input_embeddings(&input_ids_arr, &pixel_values, &infos);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::DeepSeekOcr(model) => {
            let pre = model.processor.preprocess(images);

            // The rendered prompt is re-tokenized here, as the reference's
            // `infer()` builds it: stripped, `<image>\n` ahead of the
            // instruction, BOS first. The checkpoint's template ends every
            // message with a space the reference never feeds.
            let preparation =
                crate::multimodal::deepseekocr_prompt::prepare_deepseekocr_prompt_tokens(
                    prompt_tokens,
                    prompt,
                    &pre.placeholder_counts,
                    model.image_token_id,
                    &mut encode,
                )
                .map(|stats| VlmPreparationSummary::DeepSeekOcr {
                    image_blocks: stats.image_blocks,
                    total_image_tokens: stats.total_image_tokens,
                });

            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = model.input_embeddings(&input_ids_arr, &pre);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::DeepSeekOcr2(model) => {
            let pre = model.processor.preprocess(images);

            // Same prompt as DeepSeek-OCR: `modeling_deepseekocr2.py` builds
            // it with the same code.
            let preparation =
                crate::multimodal::deepseekocr_prompt::prepare_deepseekocr_prompt_tokens(
                    prompt_tokens,
                    prompt,
                    &pre.placeholder_counts,
                    model.image_token_id,
                    &mut encode,
                )
                .map(|stats| VlmPreparationSummary::DeepSeekOcr2 {
                    image_blocks: stats.image_blocks,
                    total_image_tokens: stats.total_image_tokens,
                });

            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = model.input_embeddings(&input_ids_arr, &pre);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::UnlimitedOcr(model) => {
            let pre = model.inner.processor.preprocess(images);

            use crate::multimodal::deepseekocr_prompt::{
                insert_deepseekocr_image_tokens, insert_unlimited_ocr_image_tokens,
                insert_unlimited_ocr2_page_tokens,
            };
            let preparation = if let Some(page_token_id) = model.dash_page_token_id() {
                if prompt_tokens.contains(&page_token_id) {
                    // page_prompt preserves an authored <PAGE> layout. Upstream
                    // still expands its literal <image> placeholders at tokenization.
                    let placeholders = prompt_tokens
                        .iter()
                        .filter(|&&id| id == model.inner.image_token_id)
                        .count();
                    if placeholders == pre.placeholder_counts.len() {
                        insert_deepseekocr_image_tokens(
                            prompt_tokens,
                            &pre.placeholder_counts,
                            model.inner.image_token_id,
                        )
                    } else if placeholders == pre.placeholder_counts.iter().sum::<i32>() as usize {
                        None // Already expanded.
                    } else {
                        anyhow::bail!(
                            "Unlimited-OCR-2 marked prompt does not match the supplied pages"
                        );
                    }
                } else {
                    Some(
                        insert_unlimited_ocr2_page_tokens(
                            prompt_tokens,
                            &pre.placeholder_counts,
                            model.inner.image_token_id,
                            page_token_id,
                        )
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "Unlimited-OCR-2 image placeholders do not match the supplied pages"
                            )
                        })?,
                    )
                }
            } else {
                insert_unlimited_ocr_image_tokens(
                    prompt_tokens,
                    &pre.placeholder_counts,
                    model.inner.image_token_id,
                )
            }
            .map(|stats| VlmPreparationSummary::UnlimitedOcr {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
            });

            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = model.inner.input_embeddings(&input_ids_arr, &pre);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::DeepSeekVL2(model) => {
            let pre = model.processor.preprocess(images);

            let stats = crate::multimodal::deepseek_vl2_prompt::insert_deepseek_vl2_image_tokens(
                prompt_tokens,
                &pre.placeholder_counts,
                model.image_token_id,
            )
            .ok_or_else(|| anyhow::anyhow!("invalid DeepSeek-VL2 image placeholder count"))?;
            let preparation = Some(VlmPreparationSummary::DeepSeekVL2 {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
            });

            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = model.input_embeddings(&input_ids_arr, &pre);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::DeepSeekV41VLM(model) => {
            let prepared = model.processor.preprocess(images);
            let span_lengths: Vec<i32> = prepared.iter().map(|image| image.span_len()).collect();
            let stats = crate::multimodal::deepseek_v41_prompt::insert_deepseek_v41_image_tokens(
                prompt_tokens,
                &span_lengths,
                model.image_token_id,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let preparation = Some(VlmPreparationSummary::DeepSeekV41 {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
            });

            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = model
                .input_embeddings(&input_ids_arr, &prepared)
                .map_err(anyhow::Error::msg)?;

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::FastVLM(vision_module) => {
            // `<image>` is not a vocabulary token (the sentinel is -200), so the
            // rendered prompt is re-tokenized here with one sentinel spliced per
            // image, then each sentinel is expanded to mm_tokens_per_image copies.
            let prepared = crate::multimodal::fastvlm_prompt::prepare_fastvlm_prompt_tokens(
                prompt,
                images.len(),
                &mut encode,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            *prompt_tokens = prepared.tokens;

            let info = ImageTokenBlockInfo {
                use_boi_eoi: false,
                image_token_id: vision_module.image_token_id,
                mm_tokens_per_image: vision_module.mm_tokens_per_image,
                boi_token_id: 0,
                eoi_token_id: 0,
                has_bos: true,
                separator_token_id: None,
                suffix_tokens: Vec::new(),
                block_prefix_tokens: Vec::new(),
                block_suffix_tokens: Vec::new(),
            };
            let tokens_per_image = vision_module.mm_tokens_per_image;
            let preparation =
                apply_image_token_blocks(prompt_tokens, info, images.len())?.map(|_| {
                    VlmPreparationSummary::FastVLM {
                        image_blocks: images.len(),
                        total_image_tokens: (images.len() * tokens_per_image) as i32,
                    }
                });

            let pixel_values = vision_module.processor.preprocess(images);
            let mask =
                mlxcel_core::ones(&[1, prompt_tokens.len() as i32], mlxcel_core::dtype::INT32);
            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = vision_module.get_input_embeddings(
                model,
                &input_ids_arr,
                Some(&pixel_values),
                &mask,
            )?;

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::HunyuanVl(model) => {
            // Per image the merger emits mh * (mw + 1) + 2 rows (newline column
            // plus begin/end framing), so the prompt needs exactly that many
            // placeholder ids; expansion/splicing is count-based with no
            // framing tokens (the framing is carried by the features).
            let (pixel_values, grid_thw) = model.processor.preprocess_with_grid(images);
            let counts: Vec<i32> = grid_thw
                .iter()
                .map(|&(_t, gh, gw)| model.processor.placeholder_count(gh, gw))
                .collect();
            let preparation =
                crate::multimodal::deepseekocr_prompt::insert_deepseekocr_image_tokens(
                    prompt_tokens,
                    &counts,
                    model.image_token_id,
                )
                .map(|stats| VlmPreparationSummary::QwenVlm {
                    image_blocks: stats.image_blocks,
                    video_blocks: 0,
                    total_image_tokens: stats.total_image_tokens,
                    total_video_tokens: 0,
                });

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = model.input_embeddings(&input_ids_arr, &pixel_values, &grid_thw);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::Qwen3OmniMoe(model) => {
            // Qwen chat prompts open with `<|im_start|>system`; the generic
            // after-BOS splice would break that header (the omni thinker then
            // emits an immediate end-of-turn). Insert the framed image run at
            // the end of the LAST user turn instead: right before the final
            // `<|im_end|>` when present, else after the leading token.
            let (pixel_values, grid_thw) = model.processor.preprocess_with_grid(images);
            let preparation = insert_qwen3_omni_image_tokens(
                prompt_tokens,
                &grid_thw,
                model.spatial_merge_size,
                model.vision_start_token_id,
                model.image_token_id,
                model.im_end_token_id,
            )
            .map(|stats| VlmPreparationSummary::QwenVlm {
                image_blocks: stats.image_blocks,
                video_blocks: stats.video_blocks,
                total_image_tokens: stats.total_image_tokens,
                total_video_tokens: stats.total_video_tokens,
            });

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = model.input_embeddings_multimodal(
                &input_ids_arr,
                Some((&pixel_values, &grid_thw[..])),
                None,
            );

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::Ernie45MoeVl(model) => {
            // Qwen2-VL-family flow: smart-resize into packed patch rows plus
            // grid_thw, expand (or splice) one `<|IMAGE_PLACEHOLDER|>` run of
            // t*(h/merge)*(w/merge) tokens per image framed by
            // `<|IMAGE_START|>` / `<|IMAGE_END|>`, then merge features and set
            // the 3D MRoPE prefill state.
            let (pixel_values, grid_thw) = model.processor.preprocess_with_grid(images);
            let preparation = insert_qwen_vl_image_tokens(
                prompt_tokens,
                &grid_thw,
                model.spatial_merge_size,
                model.vision_start_token_id,
                model.image_token_id,
            )
            .map(|stats| VlmPreparationSummary::QwenVlm {
                image_blocks: stats.image_blocks,
                video_blocks: stats.video_blocks,
                total_image_tokens: stats.total_image_tokens,
                total_video_tokens: stats.total_video_tokens,
            });

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = model.input_embeddings(&input_ids_arr, &pixel_values, &grid_thw);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::KimiVL(kimi) => {
            // Kimi-VL runs every image's patches in one tower call; skip the
            // opportunistic vision cache for this first integration (mirrors the
            // Youtu-VL / InternVL decision).
            let _ = active_caches;
            let _ = image_cache_keys;

            // Image-only path: route through the shared media helper with no
            // video clips, so image and video code stays token-identical.
            let (embeddings, stats) =
                compute_kimi_vl_media_embeddings(kimi, prompt_tokens, images, &[])?;
            let preparation = stats.map(|s| VlmPreparationSummary::KimiVL {
                image_blocks: s.image_blocks,
                total_image_tokens: s.total_image_tokens,
            });

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::Glm5Next(model) => {
            // Each image runs the tower on its own grid; no vision cache for
            // this first integration.
            let _ = active_caches;
            let _ = image_cache_keys;
            let (embeddings, stats) =
                crate::multimodal::glm5_next_prompt::compute_glm5_next_media_embeddings(
                    model,
                    prompt_tokens,
                    images,
                    &[],
                    |text| encode(text, false),
                )?;
            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation: Some(VlmPreparationSummary::Glm5Next {
                    image_blocks: stats.image_blocks,
                    video_blocks: stats.video_blocks,
                    total_image_tokens: stats.total_image_tokens as i32,
                    total_video_tokens: stats.total_video_tokens as i32,
                }),
            }))
        }
        VlmRuntimeRef::KimiK3(model) => {
            // MoonViT3D runs each image through the whole tower on its own;
            // no opportunistic vision cache for this first integration.
            let _ = active_caches;
            let _ = image_cache_keys;
            let (embeddings, stats) =
                crate::multimodal::kimi_k3_prompt::compute_kimi_k3_image_embeddings(
                    model,
                    prompt_tokens,
                    images,
                    |label| encode(label, false),
                )?;
            let preparation = Some(VlmPreparationSummary::KimiK3 {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
                prerendered: stats.prerendered,
            });

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::LocateAnything(model) => {
            // Native-resolution MoonViT: every image gets its own patch grid,
            // so the placeholder run is sized per image from the grid the
            // processor actually produced. That keeps the `<IMG_CONTEXT>` run
            // exactly as long as the connector's feature rows, which is what
            // the LLaVA-style scatter depends on.
            let (pixel_values, grids) = model.processor.preprocess_with_grid(images);
            let per_image_counts: Vec<usize> = grids
                .iter()
                .map(|&grid| model.merged_token_count(grid))
                .collect();

            // The chat template renders one `<image-N>` marker per image, and
            // that marker is plain text rather than a vocabulary token, so the
            // expansion has to happen on the rendered prompt and be re-encoded
            // (upstream `LocateAnythingProcessor.__call__` does the same
            // `re.sub`). Only when no marker is present (a `--no-chat-template`
            // run) does the token-level splice apply.
            let expanded =
                expand_locateanything_image_markers(prompt, &per_image_counts).map_err(|err| {
                    anyhow::anyhow!("LocateAnything prompt preparation failed: {err}")
                })?;
            let preparation = match expanded {
                Some((rewritten, stats)) => {
                    *prompt_tokens = encode(&rewritten, true);
                    Some(stats)
                }
                None => insert_locateanything_image_tokens(
                    prompt_tokens,
                    &per_image_counts,
                    model.img_start_token_id,
                    model.image_token_id,
                    model.img_end_token_id,
                ),
            };

            // The merge scatters one connector feature row per `<IMG_CONTEXT>`
            // position, so a prompt whose run length drifted from the grid
            // would silently mix image features into text positions. Check the
            // encoded stream rather than trusting the rewrite.
            if let Some(stats) = preparation.as_ref() {
                let placeholders = prompt_tokens
                    .iter()
                    .filter(|&&t| t == model.image_token_id)
                    .count();
                if placeholders != stats.total_image_tokens {
                    return Err(anyhow::anyhow!(
                        "LocateAnything prompt has {placeholders} image placeholder token(s) but \
                         the vision tower will emit {} feature row(s)",
                        stats.total_image_tokens
                    ));
                }
            }

            let preparation = preparation.map(|stats| VlmPreparationSummary::LocateAnything {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
            });

            // LocateAnything runs every image's patches in one tower call; skip
            // the opportunistic vision cache for this first integration
            // (mirrors the InternVL / Kimi-VL decision).
            let _ = active_caches;
            let _ = image_cache_keys;

            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = model.get_input_embeddings(&input_ids_arr, &pixel_values, &grids);

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::Pixtral(vision_module) => {
            // Dynamic aspect-ratio path for Pixtral / Mistral3. Each image is
            // resized preserving aspect ratio, so images in a multi-image batch
            // may have different sizes and cannot be packed into one dense pixel
            // tensor. We therefore run the encoder + connector once per image and
            // concatenate the projected features in prompt order; the encoder's
            // 2D-RoPE grid is derived per call from the actual pixel shape, and
            // the connector receives that image's `(patches_h, patches_w)` so the
            // Mistral3 PatchMerger unfolds the correct non-square grid. See
            // lablup/mlxcel#779.
            let layout = vision_module.pixtral_layout.as_ref().ok_or_else(|| {
                anyhow::anyhow!("Pixtral runtime selected but pixtral_layout is missing")
            })?;
            let _ = active_caches;
            let _ = image_cache_keys;

            let per_image: Vec<_> = images
                .iter()
                .map(|img| layout.processor.preprocess_one(img))
                .collect();

            // Row-structured token expansion: one `[IMG]`-block per image sized to
            // its post-merge `(tokens_h, tokens_w)` grid. The `[IMG]` count per
            // image equals `tokens_h * tokens_w`, matching the feature count.
            let token_grids: Vec<(usize, usize)> =
                per_image.iter().map(|p| (p.tokens_h, p.tokens_w)).collect();
            let placeholder_count = prompt_tokens
                .iter()
                .filter(|&&t| t == layout.image_token_id)
                .count();
            // Expand before any encoder work. A `None` here means the `[IMG]`
            // placeholder count matched neither the image count nor zero, which
            // desyncs the prompt from the features. Proceeding would feed
            // `merge_llava` an unexpanded prompt whose `[IMG]` positions no
            // longer line up with the projected features, producing a wrong
            // result and, for a tiny image whose grid is a single feature, an
            // out-of-range scatter. Fail the request cleanly instead. A caller
            // can provoke this by placing the literal `[IMG]` marker in the
            // prompt text, so it is a request error, not an internal invariant.
            let stats = insert_pixtral_image_tokens(
                prompt_tokens,
                &token_grids,
                layout.image_token_id,
                layout.image_break_token_id,
                layout.image_end_token_id,
            )
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Pixtral image-token expansion failed: the number of [IMG] placeholders \
                     ({placeholder_count}) matches neither the image count ({}) nor zero. \
                     Remove any literal [IMG] markers from the prompt text.",
                    token_grids.len()
                )
            })?;
            let preparation = Some(VlmPreparationSummary::Pixtral {
                image_blocks: stats.image_blocks,
                total_image_tokens: stats.total_image_tokens,
            });

            // Text embeddings must be built AFTER expansion so the `[IMG]`
            // positions line up with the projected features on merge.
            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let inputs_embeds = model.embed_tokens(&input_ids_arr).ok_or_else(|| {
                anyhow::anyhow!("Text model must support embed_tokens for Pixtral VLM")
            })?;
            let embed_dtype = mlxcel_core::array_dtype(&inputs_embeds);

            let mut image_features: Option<mlxcel_core::UniquePtr<MlxArray>> = None;
            for p in &per_image {
                // Processor emits channels-first [1, C, H, W]; the encoder wants
                // channels-last [1, H, W, C] in the text embedding dtype.
                let pv = mlxcel_core::transpose_axes(&p.pixel_values, &[0, 2, 3, 1]);
                let pv = mlxcel_core::astype(&pv, embed_dtype);
                let encoded = vision_module.encoder.forward(&pv);
                let projected = vision_module.connector.forward_with_grid(
                    &encoded.hidden_states,
                    p.patches_h as i32,
                    p.patches_w as i32,
                );
                image_features = Some(match image_features {
                    None => projected,
                    Some(acc) => mlxcel_core::concatenate(&acc, &projected, 1),
                });
            }

            let embeddings = match image_features {
                Some(features) => crate::vision::merge::merge_llava(
                    layout.image_token_id,
                    &features,
                    &inputs_embeds,
                    &input_ids_arr,
                ),
                None => InputEmbeddings {
                    inputs_embeds,
                    attention_mask_4d: None,
                },
            };

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
        VlmRuntimeRef::Standard(vision_module) => {
            let preparation = match model.image_token_block_info() {
                Some(info) => {
                    // Gemma 3 wraps each block in `\n\n`, which the reference
                    // tokenizer fuses with a neighbouring template newline
                    // (issue #2547). The newline-run table is probed once per
                    // model (#2761); layouts without a wrapper never probe it.
                    let newline_runs: &[i32] = if has_image_block_wrapper(&info) {
                        cached_newline_runs(&vision_module.newline_runs, &mut encode)
                    } else {
                        &[]
                    };
                    expand_image_blocks_with_newline_fusion(
                        prompt_tokens,
                        &info,
                        images.len(),
                        newline_runs,
                    )?
                    .map(VlmPreparationSummary::ImageBlocks)
                }
                None => None,
            };

            let pixel_values = vision_module.processor.preprocess(images);
            let mask =
                mlxcel_core::ones(&[1, prompt_tokens.len() as i32], mlxcel_core::dtype::INT32);
            let input_ids_arr = prompt_ids_array(prompt_tokens);
            let embeddings = vision_module.get_input_embeddings(
                model,
                &input_ids_arr,
                Some(&pixel_values),
                &mask,
            )?;

            Ok(Some(PreparedVlmEmbeddings {
                embeddings,
                preparation,
            }))
        }
    }
}

/// Compute Kimi-VL / Kimi-VL 2.5 input embeddings for a mixed set of images and
/// video clips, expanding the `<|media_pad|>` placeholders to match.
///
/// Media order is images first, then video clips; the pixel patch tensors and
/// the `<|media_pad|>` expansion runs follow the same order. Shared by the CLI
/// (`commands/generate_vlm`) and the server (`server/model_worker`) so both
/// surfaces build the identical mixed media-grid list and pixel packing.
///
/// `images` are already-decoded stills; `videos` are already-decoded frame
/// sequences (one `Vec` per clip, as returned by `multimodal::video`). Returns
/// the merged embeddings plus the insertion stats (the caller maps them to a
/// [`VlmPreparationSummary`]).
pub fn compute_kimi_vl_media_embeddings(
    kimi: &KimiVLModel,
    prompt_tokens: &mut Vec<i32>,
    images: &[DynamicImage],
    videos: &[Vec<DynamicImage>],
) -> Result<(InputEmbeddings, Option<InsertedKimiVlTokens>)> {
    // Preprocess images ((h, w) grids) and video clips ((t, h, w) grids).
    let (image_pixels, image_grids) = if images.is_empty() {
        (None, Vec::new())
    } else {
        let (pv, grids) = kimi.processor.preprocess_with_grid(images);
        (Some(pv), grids)
    };
    let (video_pixels, video_grids) = if videos.is_empty() {
        (None, Vec::new())
    } else {
        let (pv, grids) = kimi.processor.preprocess_video_with_grid(videos);
        (Some(pv), grids)
    };

    // Media order: images first, then video clips.
    let mut media_grids: Vec<KimiMediaGrid> =
        Vec::with_capacity(image_grids.len() + video_grids.len());
    for &(h, w) in &image_grids {
        media_grids.push(KimiMediaGrid::Image { h, w });
    }
    for &(t, h, w) in &video_grids {
        media_grids.push(KimiMediaGrid::Video { t, h, w });
    }

    if media_grids.is_empty() {
        return Err(anyhow::anyhow!(
            "Kimi-VL media embedding requested with no images or videos"
        ));
    }

    // Concatenate the pixel patch tensors in the same media order.
    let pixel_values = match (image_pixels, video_pixels) {
        (Some(img), Some(vid)) => mlxcel_core::concatenate(&img, &vid, 0),
        (Some(img), None) => img,
        (None, Some(vid)) => vid,
        (None, None) => unreachable!("media_grids non-empty implies pixel tensors present"),
    };

    // Expand each `<|media_pad|>` into (h/merge)*(w/merge) placeholders (or
    // splice runs after the first token when absent), in media order.
    let stats = insert_kimi_vl_media_tokens(
        prompt_tokens,
        &media_grids,
        kimi.spatial_merge_size,
        kimi.media_placeholder_token_id,
    );

    let input_ids_arr = prompt_ids_array(prompt_tokens);
    let embeddings = kimi.get_input_embeddings(&input_ids_arr, &pixel_values, &media_grids);
    Ok((embeddings, stats))
}

fn format_molmo_v1_prompt_for_processor(prompt: &str) -> String {
    let without_image_placeholder = prompt.replace("<|image|>", "");
    let prompt = without_image_placeholder.trim();
    if prompt.starts_with("User:") && prompt.ends_with("Assistant:") {
        format!(" {prompt}")
    } else {
        format!(" User: {prompt} Assistant:")
    }
}

/// Everything the Jina VLM merge needs, assembled from the processor output and
/// the chat template.
struct PreparedJinaVlmInputs {
    tokens: Vec<i32>,
    pixel_values: Vec<f32>,
    pixel_values_shape: [i32; 3],
    image_masks: Vec<f32>,
    image_masks_shape: [i32; 2],
    image_input_idx: Vec<i32>,
    image_tokens: usize,
}

/// Split the Jina VLM prompt at every `<|image|>` placeholder.
///
/// The checkpoint's `chat_template.jinja` renders one turn as
/// `" <Role>: " + parts + "Assistant:"` and emits `<|image|>` for each image
/// content part, with the leading space on the first turn gated by
/// `always_start_with_space`. The reference
/// `JinaVLMProcessor._interleave_text_and_image_tokens` then replaces each
/// `<|image|>` token in place with that image's block, keeping the text before,
/// between and after the markers exactly where the template put it.
///
/// Returns `n_images + 1` segments: image block `i` is spliced between segment
/// `i` and segment `i + 1`.
pub(crate) fn split_jina_vlm_prompt(
    prompt: &str,
    n_images: usize,
    always_start_with_space: bool,
) -> Vec<String> {
    let lead = if always_start_with_space { " " } else { "" };
    let trimmed = prompt.trim();
    let mut templated = if is_jina_vlm_templated(trimmed) {
        format!("{lead}{trimmed}")
    } else {
        format!("{lead}{JINA_VLM_USER_TURN}{trimmed} Assistant:")
    };

    // An image with no placeholder still has to land somewhere. Put it at the
    // head of the first user turn, which is where the checkpoint's own template
    // renders `<|image|>` for the usual image-first content list.
    if n_images > 0 && !templated.contains(JINA_VLM_IMAGE_MARKER) {
        let at = templated
            .find(JINA_VLM_USER_TURN)
            .map(|start| start + JINA_VLM_USER_TURN.len())
            .unwrap_or(0);
        templated.insert_str(at, &JINA_VLM_IMAGE_MARKER.repeat(n_images));
    }

    let mut segments: Vec<String> = templated
        .split(JINA_VLM_IMAGE_MARKER)
        .map(str::to_string)
        .collect();
    // A marker with no image behind it would open a feature-less block, and an
    // image with no marker has to go somewhere; reconcile both against the
    // image count so the caller always gets exactly `n_images + 1` segments.
    while segments.len() > n_images + 1 {
        let surplus = segments.remove(n_images + 1);
        segments[n_images].push_str(&surplus);
    }
    while segments.len() < n_images + 1 {
        let last = segments.len() - 1;
        segments.insert(last, String::new());
    }
    segments
}

/// Whether the prompt already carries the rendered turn structure, in which
/// case it is preserved verbatim so a system turn or an image in a later turn
/// keeps its position.
fn is_jina_vlm_templated(trimmed: &str) -> bool {
    trimmed.ends_with("Assistant:")
        && ["User:", "System:", "Assistant:"]
            .iter()
            .any(|role| trimmed.starts_with(role))
}

fn prepare_jina_vlm_inputs<E>(
    jina: &crate::vision::JinaVlmModel,
    prompt: &str,
    images: &[DynamicImage],
    encode: &mut E,
) -> PreparedJinaVlmInputs
where
    E: FnMut(&str, bool) -> Vec<i32>,
{
    let segments = split_jina_vlm_prompt(prompt, images.len(), jina.always_start_with_space);

    // The reference processor prepends BOS (`bos_token_id or eos_token_id`,
    // which is `<|endoftext|>` here) and shifts every image position by one.
    let mut tokens: Vec<i32> = vec![JINA_VLM_BOS_TOKEN_ID];
    if !segments[0].is_empty() {
        tokens.extend(encode(&segments[0], false));
    }

    let mut pixel_values: Vec<f32> = Vec::new();
    let mut image_masks: Vec<f32> = Vec::new();
    let mut image_input_idx: Vec<i32> = Vec::new();
    let mut total_crops = 0i32;
    let mut n_patches = 0i32;
    let mut patch_dim = 0i32;
    let mut image_tokens = 0usize;

    for (index, image) in images.iter().enumerate() {
        let processed = jina.processor.preprocess_image(image);
        let block_start = tokens.len() as i32;
        image_input_idx.extend(
            processed
                .image_input_idx
                .iter()
                .map(|&idx| if idx < 0 { idx } else { idx + block_start }),
        );
        image_tokens += processed.image_token_ids.len();
        tokens.extend(processed.image_token_ids);

        pixel_values.extend(processed.pixel_values);
        image_masks.extend(processed.image_masks);
        total_crops += processed.pixel_values_shape[0];
        n_patches = processed.pixel_values_shape[1];
        patch_dim = processed.pixel_values_shape[2];

        // The text that followed this marker resumes right after its block, so
        // the interleaving matches the reference processor.
        let after = &segments[index + 1];
        if !after.is_empty() {
            tokens.extend(encode(after, false));
        }
    }

    PreparedJinaVlmInputs {
        tokens,
        pixel_values,
        pixel_values_shape: [total_crops, n_patches, patch_dim],
        image_masks,
        image_masks_shape: [total_crops, n_patches],
        image_input_idx,
        image_tokens,
    }
}

fn shift_molmo_v1_image_input_idx_for_bos(image_input_idx: &[i32]) -> Vec<i32> {
    image_input_idx
        .iter()
        .map(|&idx| if idx < 0 { idx } else { idx + 1 })
        .collect()
}

fn expand_gemma4_image_tokens(
    prompt_tokens: &mut Vec<i32>,
    image_token_id: i32,
    boi_token_id: i32,
    eoi_token_id: i32,
    num_soft_tokens: &[usize],
) -> Result<()> {
    if prompt_tokens.is_empty() || num_soft_tokens.is_empty() {
        return Ok(());
    }

    let placeholder_count = prompt_tokens
        .iter()
        .filter(|&&token| token == image_token_id || token == boi_token_id)
        .count();

    if placeholder_count > 0 {
        if placeholder_count != num_soft_tokens.len() {
            return Err(anyhow::anyhow!(
                "Gemma4 prompt has {} image placeholder(s) but {} image(s) were provided",
                placeholder_count,
                num_soft_tokens.len()
            ));
        }

        let mut expanded = Vec::new();
        let mut soft_tokens = num_soft_tokens.iter();
        for &token in prompt_tokens.iter() {
            if token == image_token_id || token == boi_token_id {
                let count = *soft_tokens.next().ok_or_else(|| {
                    anyhow::anyhow!("Gemma4 soft-token expansion ran out of images")
                })?;
                expanded.push(boi_token_id);
                expanded.extend(std::iter::repeat_n(image_token_id, count));
                expanded.push(eoi_token_id);
            } else {
                expanded.push(token);
            }
        }
        *prompt_tokens = expanded;
        return Ok(());
    }

    let mut image_tokens = Vec::new();
    for &count in num_soft_tokens {
        image_tokens.push(boi_token_id);
        image_tokens.extend(std::iter::repeat_n(image_token_id, count));
        image_tokens.push(eoi_token_id);
    }

    let bos = prompt_tokens[0];
    let rest = prompt_tokens[1..].to_vec();
    *prompt_tokens = vec![bos];
    prompt_tokens.extend(image_tokens);
    prompt_tokens.extend(rest);
    Ok(())
}

/// Public wrapper for Gemma4 image token expansion.
/// Used by generate_vlm when combining image + audio inputs.
pub fn expand_gemma4_image_tokens_pub(
    prompt_tokens: &mut Vec<i32>,
    image_token_id: i32,
    boi_token_id: i32,
    eoi_token_id: i32,
    num_soft_tokens: &[usize],
) -> Result<()> {
    expand_gemma4_image_tokens(
        prompt_tokens,
        image_token_id,
        boi_token_id,
        eoi_token_id,
        num_soft_tokens,
    )
}

/// Expand a Gemma 4 video token placeholder into per-frame
/// `<boi> image_token * N <eoi>` runs.
///
/// Mirrors the upstream Python `Gemma4Processor.__call__(videos=...)`
/// expansion: every `video_token_id` in `prompt_tokens` is replaced by
/// the concatenation of its corresponding video's frames, where each
/// frame contributes `<boi>` + `image_token_id × num_soft_tokens_per_frame`
/// + `<eoi>`.
///
/// When the prompt does not contain a `video_token_id` (e.g. the chat
/// template did not insert one — common for the basic CLI path that
/// just appends `--video` files), the expansion runs are inserted
/// after the BOS token, in the same position the image expansion path
/// uses for fallback insertion.
///
/// # Errors
/// Returns `Err` if the prompt has more `video_token_id` placeholders
/// than the number of supplied videos.
pub fn expand_gemma4_video_tokens(
    prompt_tokens: &mut Vec<i32>,
    video_token_id: i32,
    image_token_id: i32,
    boi_token_id: i32,
    eoi_token_id: i32,
    soft_tokens_per_frame_per_video: &[Vec<usize>],
) -> Result<()> {
    if prompt_tokens.is_empty() || soft_tokens_per_frame_per_video.is_empty() {
        return Ok(());
    }

    let placeholder_count = prompt_tokens
        .iter()
        .filter(|&&t| t == video_token_id)
        .count();

    let build_video_run = |frames: &[usize]| -> Vec<i32> {
        let total_len: usize = frames.iter().map(|n| n + 2).sum();
        let mut run = Vec::with_capacity(total_len);
        for &n in frames {
            run.push(boi_token_id);
            run.extend(std::iter::repeat_n(image_token_id, n));
            run.push(eoi_token_id);
        }
        run
    };

    if placeholder_count > 0 {
        if placeholder_count != soft_tokens_per_frame_per_video.len() {
            return Err(anyhow::anyhow!(
                "Gemma4 prompt has {} video placeholder(s) but {} video(s) were provided",
                placeholder_count,
                soft_tokens_per_frame_per_video.len()
            ));
        }
        let mut runs = soft_tokens_per_frame_per_video.iter();
        let mut expanded = Vec::with_capacity(prompt_tokens.len());
        for &token in prompt_tokens.iter() {
            if token == video_token_id {
                let frames = runs
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("video run iterator drained early"))?;
                expanded.extend(build_video_run(frames));
            } else {
                expanded.push(token);
            }
        }
        *prompt_tokens = expanded;
        return Ok(());
    }

    // No placeholder in prompt — splice all video runs in after BOS.
    let bos = prompt_tokens[0];
    let rest: Vec<i32> = prompt_tokens[1..].to_vec();
    let mut expanded = vec![bos];
    for frames in soft_tokens_per_frame_per_video {
        expanded.extend(build_video_run(frames));
    }
    expanded.extend(rest);
    *prompt_tokens = expanded;
    Ok(())
}

/// Expand a Gemma 4 **Unified** video placeholder into per-frame
/// `<boi> video_token * N <eoi>` runs.
///
/// Differs from [`expand_gemma4_video_tokens`] (the ViT-backed `gemma4` VLM
/// path) in that each frame's soft tokens are `video_token_id`, not
/// `image_token_id`: the encoder-free unified model scatters per-frame video
/// features into `video_token_id` placeholder spans (issue #164). The boi/eoi
/// framing per frame matches the upstream Gemma 4 processor, which emits
/// `{boi}{video_token * n}{eoi}` per frame (see
/// https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/gemma4/processing_gemma4.py).
///
/// When the prompt already carries `video_token_id` placeholders (one per
/// video, inserted by the chat template's `<|video|>`), each is replaced in
/// prompt order by its video's per-frame runs. The replacement scan iterates
/// the original token stream, so the `video_token_id` tokens introduced by the
/// runs are not re-scanned. When the prompt has no placeholder (the basic CLI
/// path), every video's runs are spliced in after the BOS token, mirroring the
/// image-token fallback.
///
/// # Errors
/// Returns `Err` if the prompt has a different number of `video_token_id`
/// placeholders than the number of supplied videos.
pub fn expand_gemma4_unified_video_tokens(
    prompt_tokens: &mut Vec<i32>,
    video_token_id: i32,
    boi_token_id: i32,
    eoi_token_id: i32,
    soft_tokens_per_frame_per_video: &[Vec<usize>],
) -> Result<()> {
    if prompt_tokens.is_empty() || soft_tokens_per_frame_per_video.is_empty() {
        return Ok(());
    }

    let placeholder_count = prompt_tokens
        .iter()
        .filter(|&&t| t == video_token_id)
        .count();

    let build_video_run = |frames: &[usize]| -> Vec<i32> {
        let total_len: usize = frames.iter().map(|n| n + 2).sum();
        let mut run = Vec::with_capacity(total_len);
        for &n in frames {
            run.push(boi_token_id);
            run.extend(std::iter::repeat_n(video_token_id, n));
            run.push(eoi_token_id);
        }
        run
    };

    if placeholder_count > 0 {
        if placeholder_count != soft_tokens_per_frame_per_video.len() {
            return Err(anyhow::anyhow!(
                "Gemma4 Unified prompt has {} video placeholder(s) but {} video(s) were provided",
                placeholder_count,
                soft_tokens_per_frame_per_video.len()
            ));
        }
        let mut runs = soft_tokens_per_frame_per_video.iter();
        let mut expanded = Vec::with_capacity(prompt_tokens.len());
        for &token in prompt_tokens.iter() {
            if token == video_token_id {
                let frames = runs
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("video run iterator drained early"))?;
                expanded.extend(build_video_run(frames));
            } else {
                expanded.push(token);
            }
        }
        *prompt_tokens = expanded;
        return Ok(());
    }

    // No placeholder in prompt: splice all video runs in after BOS.
    let bos = prompt_tokens[0];
    let rest: Vec<i32> = prompt_tokens[1..].to_vec();
    let mut expanded = vec![bos];
    for frames in soft_tokens_per_frame_per_video {
        expanded.extend(build_video_run(frames));
    }
    expanded.extend(rest);
    *prompt_tokens = expanded;
    Ok(())
}

/// Expand the Gemma 4 audio placeholder in server prompt tokens into a full
/// `boa + audio_token*N + eoa` block.
///
/// Placement order, most specific first:
///
/// 1. **In place.** If a rendered `<|audio|>` (`audio_token_id`) placeholder is
///    already present (e.g. a future template path emits one into the user
///    turn), wrap the first occurrence as `boa + audio_token*N + eoa`. This is
///    the same in-place expansion the CLI relies on after its chat template
///    renders the marker.
/// 2. **End of the last user turn.** The server renders chat messages
///    text-only (`MessageContent::text()` drops `input_audio` content parts),
///    so no `<|audio|>` marker reaches the prompt. When `end_of_turn_token_id`
///    is supplied, insert the audio block immediately before the *last*
///    `<end_of_turn>` token. In a Gemma generation prompt
///    (`<start_of_turn>user\n…<end_of_turn>\n<start_of_turn>model\n`) the final
///    `<end_of_turn>` closes the latest user turn (the pending model turn has
///    no closing marker yet), so the block lands inside the user turn. This is
///    the fix for issue #437: the previous "before the last token" fallback put
///    the audio inside the model turn, which forced an immediate EOS (0-token
///    output).
/// 3. **Before the final token.** Last-resort fallback for prompts with no
///    `<end_of_turn>` marker (e.g. `--no-chat-template`). Preserves the
///    historical behavior so a non-Gemma-shaped prompt still gets an audio
///    block rather than none.
pub fn expand_gemma4_audio_tokens_for_server(
    prompt_tokens: &mut Vec<i32>,
    audio_token_id: i32,
    boa_token_id: i32,
    eoa_token_id: i32,
    num_audio_tokens: usize,
    end_of_turn_token_id: Option<i32>,
) {
    let build_block = || {
        let mut block = Vec::with_capacity(num_audio_tokens + 2);
        block.push(boa_token_id);
        block.extend(std::iter::repeat_n(audio_token_id, num_audio_tokens));
        block.push(eoa_token_id);
        block
    };

    // 1. Wrap a rendered `<|audio|>` placeholder in place.
    if prompt_tokens.contains(&audio_token_id) {
        let mut expanded = Vec::with_capacity(prompt_tokens.len() + num_audio_tokens + 2);
        let mut found = false;
        for &token in prompt_tokens.iter() {
            if token == audio_token_id && !found {
                found = true;
                expanded.extend(build_block());
            } else {
                expanded.push(token);
            }
        }
        *prompt_tokens = expanded;
        return;
    }

    // 2. Insert inside the last user turn (before its closing `<end_of_turn>`).
    if let Some(eot) = end_of_turn_token_id
        && let Some(pos) = prompt_tokens.iter().rposition(|&token| token == eot)
    {
        prompt_tokens.splice(pos..pos, build_block());
        return;
    }

    // 3. Last resort: insert before the final token.
    let last = prompt_tokens.pop();
    prompt_tokens.extend(build_block());
    if let Some(tok) = last {
        prompt_tokens.push(tok);
    }
}

/// Expand Gemma 3n audio placeholders using the pinned processor's fixed
/// `boa + audio*188 + eoa` sequence for every clip. When the rendered template
/// dropped audio content parts, all clip blocks are inserted before the last
/// user-turn terminator. Existing placeholders must match the clip count
/// exactly; a mismatch is rejected instead of silently reordering media.
pub fn expand_gemma3n_audio_tokens(
    prompt_tokens: &mut Vec<i32>,
    audio_token_id: i32,
    boa_token_id: i32,
    eoa_token_id: i32,
    audio_clips: usize,
    soft_tokens_per_clip: usize,
    wrapper_tokens: &[i32],
    end_of_turn_token_id: Option<i32>,
) -> Result<()> {
    if audio_clips == 0 {
        return Ok(());
    }
    let block = || {
        let mut tokens = Vec::with_capacity(wrapper_tokens.len() * 2 + soft_tokens_per_clip + 2);
        tokens.extend_from_slice(wrapper_tokens);
        tokens.push(boa_token_id);
        tokens.extend(std::iter::repeat_n(audio_token_id, soft_tokens_per_clip));
        tokens.push(eoa_token_id);
        tokens.extend_from_slice(wrapper_tokens);
        tokens
    };
    let placeholders = prompt_tokens
        .iter()
        .filter(|token| **token == audio_token_id)
        .count();
    if placeholders > 0 {
        if placeholders != audio_clips {
            anyhow::bail!(
                "Gemma3n audio placeholder mismatch: prompt has {placeholders}, request has {audio_clips} clips"
            );
        }
        let mut expanded =
            Vec::with_capacity(prompt_tokens.len() + audio_clips * (soft_tokens_per_clip + 2));
        for token in prompt_tokens.iter().copied() {
            if token == audio_token_id {
                expanded.extend(block());
            } else {
                expanded.push(token);
            }
        }
        *prompt_tokens = expanded;
        return Ok(());
    }

    let insertion = end_of_turn_token_id
        .and_then(|eot| prompt_tokens.iter().rposition(|token| *token == eot))
        .unwrap_or(prompt_tokens.len());
    let mut blocks = Vec::with_capacity(audio_clips * (soft_tokens_per_clip + 2));
    for _ in 0..audio_clips {
        blocks.extend(block());
    }
    prompt_tokens.splice(insertion..insertion, blocks);
    Ok(())
}

/// Place the Nemotron H Nano Omni sound-context block in the server prompt.
///
/// The server renders chat messages text-only (see
/// `chat_request::build_chat_messages_with_thinking`, which keeps only
/// `content.text()`), so an `input_audio` request produces a prompt with no
/// `<so_embedding>` (`sound_context_token_id`) marker. This is the audio
/// analogue of [`expand_gemma4_audio_tokens_for_server`]:
///
/// 1. If the rendered placeholder is present, wrap its first occurrence in
///    place as `sound_start? + sound_context * N + sound_end?`.
/// 2. Otherwise splice the block before the last end-of-turn token (the
///    Nemotron ChatML template closes every turn with `<|im_end|>`), so it
///    lands inside the last user turn rather than the open assistant turn.
///    Placing it in the assistant turn forces an immediate EOS at prefill
///    (issue #437 class).
/// 3. Failing that (no end-of-turn id, or none in the prompt), fall back to
///    inserting before the final token.
///
/// Unlike the Gemma helper, the start/end framing tokens are emitted only when
/// non-zero, matching the CLI expander `expand_nemotron_h_nano_omni_audio_tokens`
/// (the released checkpoint surfaces no sound framing tokens, so both default to
/// `0`, which means "no framing token in the stream").
/// Expand the Qwen3-Omni audio placeholder in server prompt tokens.
///
/// Same two-strategy shape as
/// [`expand_nemotron_h_nano_omni_audio_tokens_for_server`]: wrap a rendered
/// `<|audio_pad|>` placeholder in place when the chat template emitted one, or
/// splice the framed `audio_start + audio_token * N + audio_end` block right
/// before the LAST `end_of_turn_token_id` (the close of the user turn) when
/// the prompt is text-only; a prompt without either falls back to inserting
/// after the leading token.
///
/// Used by: Qwen3OmniMoeModel (server `input_audio` path).
pub fn expand_qwen3_omni_audio_tokens_for_server(
    prompt_tokens: &mut Vec<i32>,
    audio_token_id: i32,
    audio_start_token_id: i32,
    audio_end_token_id: i32,
    num_audio_tokens: usize,
    end_of_turn_token_id: Option<i32>,
) -> usize {
    let mut block = Vec::with_capacity(num_audio_tokens + 2);
    block.push(audio_start_token_id);
    block.extend(std::iter::repeat_n(audio_token_id, num_audio_tokens));
    block.push(audio_end_token_id);

    // 1. Wrap a rendered placeholder in place.
    if let Some(pos) = prompt_tokens.iter().position(|&t| t == audio_token_id) {
        prompt_tokens.splice(pos..pos + 1, block);
        return num_audio_tokens;
    }

    // 2. Splice before the last end-of-turn marker (end of the user turn).
    let insert_at = end_of_turn_token_id
        .and_then(|eot| prompt_tokens.iter().rposition(|&t| t == eot))
        .unwrap_or(1.min(prompt_tokens.len()));
    prompt_tokens.splice(insert_at..insert_at, block);
    num_audio_tokens
}

pub fn expand_nemotron_h_nano_omni_audio_tokens_for_server(
    prompt_tokens: &mut Vec<i32>,
    sound_context_token_id: i32,
    sound_start_token_id: i32,
    sound_end_token_id: i32,
    num_audio_tokens: usize,
    end_of_turn_token_id: Option<i32>,
) {
    let build_block = || {
        let mut block = Vec::with_capacity(num_audio_tokens + 2);
        if sound_start_token_id != 0 {
            block.push(sound_start_token_id);
        }
        block.extend(std::iter::repeat_n(
            sound_context_token_id,
            num_audio_tokens,
        ));
        if sound_end_token_id != 0 {
            block.push(sound_end_token_id);
        }
        block
    };

    // 1. Wrap a rendered `<so_embedding>` placeholder in place.
    if prompt_tokens.contains(&sound_context_token_id) {
        let mut expanded = Vec::with_capacity(prompt_tokens.len() + num_audio_tokens + 2);
        let mut found = false;
        for &token in prompt_tokens.iter() {
            if token == sound_context_token_id && !found {
                found = true;
                expanded.extend(build_block());
            } else {
                expanded.push(token);
            }
        }
        *prompt_tokens = expanded;
        return;
    }

    // 2. Insert inside the last user turn (before its closing `<|im_end|>`).
    if let Some(eot) = end_of_turn_token_id
        && let Some(pos) = prompt_tokens.iter().rposition(|&token| token == eot)
    {
        prompt_tokens.splice(pos..pos, build_block());
        return;
    }

    // 3. Last resort: insert before the final token.
    let last = prompt_tokens.pop();
    prompt_tokens.extend(build_block());
    if let Some(tok) = last {
        prompt_tokens.push(tok);
    }
}

/// Expand Nemotron H Nano Omni image placeholders for the server path.
///
/// Mirrors the image-only runtime expansion in
/// [`prepare_vlm_embeddings`] (the `VlmRuntimeRef::NemotronHNanoOmni`
/// arm) so a combined image + audio chat request produces the same image-token
/// stream as an image-only request. When the text-only server prompt carries no
/// `img_context_token_id` marker, one block per image is prepended; otherwise
/// each placeholder is expanded in order. Framing tokens are emitted only when
/// non-zero.
pub fn expand_nemotron_h_nano_omni_image_tokens_for_server(
    prompt_tokens: &mut Vec<i32>,
    img_context_token_id: i32,
    image_start_token_id: i32,
    image_end_token_id: i32,
    images: &[crate::vision::processors::nemotron_h_nano_omni::NemotronHNanoOmniImageInput],
) {
    let mut expanded = Vec::with_capacity(
        prompt_tokens.len() + images.iter().map(|img| img.num_tokens + 2).sum::<usize>(),
    );
    let has_placeholder = prompt_tokens.contains(&img_context_token_id);

    if !has_placeholder {
        for image in images.iter() {
            if image_start_token_id != 0 {
                expanded.push(image_start_token_id);
            }
            for _ in 0..image.num_tokens {
                expanded.push(img_context_token_id);
            }
            if image_end_token_id != 0 {
                expanded.push(image_end_token_id);
            }
        }
        expanded.extend_from_slice(prompt_tokens);
    } else {
        let mut image_idx = 0usize;
        for &token in prompt_tokens.iter() {
            if token == img_context_token_id && image_idx < images.len() {
                let image = &images[image_idx];
                if image_start_token_id != 0 {
                    expanded.push(image_start_token_id);
                }
                for _ in 0..image.num_tokens {
                    expanded.push(img_context_token_id);
                }
                if image_end_token_id != 0 {
                    expanded.push(image_end_token_id);
                }
                image_idx += 1;
            } else {
                expanded.push(token);
            }
        }
    }
    *prompt_tokens = expanded;
}

#[cfg(test)]
#[path = "vlm_runtime_tests.rs"]
mod tests;
