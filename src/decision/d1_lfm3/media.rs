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
// Adapted from the System One code shipped with the LiquidAI d1 checkpoints
// (LFM Open License v1.0) and mlx-vlm's d1_lfm3_vl. See NOTICE.

//! The tokenizer and the picture/audio encoders of a d1 LFM3 checkpoint.
//!
//! Ported from mlx-vlm's `d1_lfm3_vl` `Reader` and `D1.d1_features`: each
//! picture (and, on Omni, the clip) is encoded once per request, its markup is
//! the LFM3 template's `<|vision_start|>...<|vision_end|>` span around one
//! placeholder per projected row, and the features are scattered at those
//! placeholders in every packed row.

use std::path::Path;

use anyhow::{Context, Result};
use image::DynamicImage;
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::Value;

use super::super::{DecisionError, MediaKind};
use super::prompt::TokenEncoder;
use crate::audio::lfm3_audio::encoder::AudioEncoder;
use crate::audio::lfm3_audio::features as audio_features;
use crate::embeddings::tokenize::strip_padding_and_truncation;
use crate::models::lfm3::Lfm3Model;
use crate::tokenizer::{MlxcelTokenizer, load_tokenizer};
use crate::vision::connectors::lfm3_vl::Lfm3VlProjector;
use crate::vision::encoders::lfm3_vl::Lfm3VlVisionTower;
use crate::vision::processors::lfm3_omni::Lfm3OmniProcessor;
use crate::vision::processors::lfm3_vl::Lfm3VlProcessor;

/// The ChatML media markup the LFM3 template writes.
const IMAGE_PLACEHOLDER: &str = "<|image|>";
const AUDIO_PLACEHOLDER: &str = "<|audio|>";
const VISION_START: &str = "<|vision_start|>";
const VISION_END: &str = "<|vision_end|>";

fn internal(message: impl std::fmt::Display) -> DecisionError {
    DecisionError::Internal(format!("d1 on LFM3: {message}"))
}

fn invalid(message: impl Into<String>) -> DecisionError {
    DecisionError::InvalidInput(message.into())
}

/// The checkpoint tokenizer plus the special-token set
/// [`super::prompt::plain`] escapes and the BOS spelling the prefix starts
/// with.
pub(crate) struct D1Tokenizer {
    tokenizer: MlxcelTokenizer,
    specials: Vec<String>,
    pub(crate) bos: String,
}

impl D1Tokenizer {
    pub(crate) fn load(model_dir: &Path) -> Result<Self> {
        let tokenizer =
            strip_padding_and_truncation(load_tokenizer(model_dir).with_context(|| {
                format!("failed to load the tokenizer in {}", model_dir.display())
            })?);
        let mut specials: Vec<String> = tokenizer
            .hf_tokenizer()
            .map(|tokenizer| {
                tokenizer
                    .get_added_tokens_decoder()
                    .values()
                    .filter(|token| token.special)
                    .map(|token| token.content.clone())
                    .filter(|content| content.chars().count() > 1)
                    .collect()
            })
            .unwrap_or_default();
        specials.sort_by(|left, right| {
            right
                .chars()
                .count()
                .cmp(&left.chars().count())
                .then_with(|| left.cmp(right))
        });
        specials.dedup();
        Ok(Self {
            tokenizer,
            specials,
            bos: read_bos_token(model_dir),
        })
    }
}

impl TokenEncoder for D1Tokenizer {
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, DecisionError> {
        self.tokenizer
            .encode(text, false)
            .map_err(|error| DecisionError::Internal(format!("tokenizer failed: {error}")))
    }

    fn special_tokens(&self) -> &[String] {
        &self.specials
    }
}

fn read_bos_token(model_dir: &Path) -> String {
    let path = model_dir.join("tokenizer_config.json");
    let Ok(raw) = std::fs::read_to_string(path) else {
        return String::new();
    };
    let Ok(config) = serde_json::from_str::<Value>(&raw) else {
        return String::new();
    };
    match config.get("bos_token") {
        Some(Value::String(token)) => token.clone(),
        Some(Value::Object(token)) => token
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        _ => String::new(),
    }
}

/// One media item's projected features and the placeholder token they fill.
pub(crate) struct MediaFeatures {
    pub(crate) kind: MediaKind,
    pub(crate) token_id: i32,
    pub(crate) features: UniquePtr<MlxArray>,
}

/// The media encoders a d1 LFM3 checkpoint owns.
pub(crate) enum MediaSource {
    Vl {
        vision: Lfm3VlVisionTower,
        projector: Lfm3VlProjector,
        processor: Lfm3VlProcessor,
        image_token_id: i32,
        merge_size: i32,
    },
    Omni {
        vision: Lfm3VlVisionTower,
        projector: Lfm3VlProjector,
        processor: Lfm3OmniProcessor,
        audio: AudioEncoder,
        image_token_id: i32,
        audio_token_id: i32,
        merge_size: i32,
    },
}

/// Merged rows one media grid expands to (`t * h * w / merge_size^2`).
pub(crate) fn merged_tokens(
    grid: (i32, i32, i32),
    merge_size: i32,
) -> Result<usize, DecisionError> {
    let (t, h, w) = grid;
    if t <= 0 || h <= 0 || w <= 0 || merge_size <= 0 {
        return Err(internal(format!(
            "media grid {t}x{h}x{w} is not positive with merge size {merge_size}"
        )));
    }
    let total = i64::from(t) * i64::from(h) * i64::from(w);
    let merge = i64::from(merge_size) * i64::from(merge_size);
    if total % merge != 0 {
        return Err(internal(format!(
            "media grid {t}x{h}x{w} is not a multiple of merge size {merge_size}"
        )));
    }
    usize::try_from(total / merge).map_err(|_| internal("media token count overflows"))
}

/// A picture downscaled to at most `max_pixels`, bicubic (PIL `BICUBIC`),
/// after conversion to RGB. Each side is `max(1, floor(side * scale))`.
pub(crate) fn cap_pixels(image: &DynamicImage, max_pixels: u64) -> DynamicImage {
    let rgb = DynamicImage::ImageRgb8(image.to_rgb8());
    let (width, height) = (u64::from(rgb.width()), u64::from(rgb.height()));
    if width.saturating_mul(height) <= max_pixels || width == 0 || height == 0 {
        return rgb;
    }
    let scale = (max_pixels as f64 / (width * height) as f64).sqrt();
    let side = |value: u64| ((value as f64 * scale) as u32).max(1);
    rgb.resize_exact(
        side(width),
        side(height),
        image::imageops::FilterType::CatmullRom,
    )
}

fn image_markup(grids: &[(i32, i32, i32)], merge_size: i32) -> Result<String, DecisionError> {
    let mut markup = String::new();
    for &grid in grids {
        let count = merged_tokens(grid, merge_size)?;
        markup.push_str(VISION_START);
        markup.push_str(&IMAGE_PLACEHOLDER.repeat(count));
        markup.push_str(VISION_END);
    }
    Ok(markup)
}

impl MediaSource {
    /// The request's media markup and the features to scatter, in order:
    /// pictures first, then one audio clip.
    pub(crate) fn encode(
        &self,
        text: &Lfm3Model,
        images: &[DynamicImage],
        audio: Option<&[f32]>,
        max_pixels: u64,
    ) -> Result<(String, Vec<MediaFeatures>), DecisionError> {
        let mut markup = String::new();
        let mut parts = Vec::new();
        match self {
            MediaSource::Vl {
                vision,
                projector,
                processor,
                image_token_id,
                merge_size,
            } => {
                if audio.is_some() {
                    return Err(invalid("This model does not support audio input"));
                }
                if !images.is_empty() {
                    let capped: Vec<DynamicImage> = images
                        .iter()
                        .map(|image| cap_pixels(image, max_pixels))
                        .collect();
                    let (pixel_values, grids) =
                        processor.preprocess_images(&capped).map_err(internal)?;
                    markup.push_str(&image_markup(&grids, *merge_size)?);
                    let tower = vision.forward(&pixel_values, &grids).map_err(internal)?;
                    parts.push(MediaFeatures {
                        kind: MediaKind::Image,
                        token_id: *image_token_id,
                        features: projector.forward(&tower).map_err(internal)?,
                    });
                }
            }
            MediaSource::Omni {
                vision,
                projector,
                processor,
                audio: encoder,
                image_token_id,
                audio_token_id,
                merge_size,
            } => {
                if !images.is_empty() {
                    let capped: Vec<DynamicImage> = images
                        .iter()
                        .map(|image| cap_pixels(image, max_pixels))
                        .collect();
                    let (pixel_values, grids) =
                        processor.preprocess_images(&capped).map_err(internal)?;
                    markup.push_str(&image_markup(&grids, *merge_size)?);
                    let tower = vision.forward(&pixel_values, &grids).map_err(internal)?;
                    parts.push(MediaFeatures {
                        kind: MediaKind::Image,
                        token_id: *image_token_id,
                        features: projector.forward(&tower).map_err(internal)?,
                    });
                }
                if let Some(samples) = audio {
                    let (flat, lengths, max_frames) =
                        audio_features::extract_features(&[samples.to_vec()]);
                    if max_frames == 0 {
                        return Err(invalid("the audio clip has no feature frames"));
                    }
                    let input = mlxcel_core::from_slice_f32(
                        &flat,
                        &[
                            1,
                            crate::audio::lfm3_audio::config::NUM_MEL_BINS as i32,
                            max_frames as i32,
                        ],
                    );
                    let features = encoder
                        .forward(&input, &lengths, text.activation_dtype())
                        .map_err(internal)?;
                    let rows = mlxcel_core::array_shape(&features)[0] as usize;
                    markup.push_str(VISION_START);
                    markup.push_str(&AUDIO_PLACEHOLDER.repeat(rows));
                    markup.push_str(VISION_END);
                    parts.push(MediaFeatures {
                        kind: MediaKind::Audio,
                        token_id: *audio_token_id,
                        features,
                    });
                }
            }
        }
        Ok((markup, parts))
    }
}

#[cfg(test)]
#[path = "media_tests.rs"]
mod tests;
