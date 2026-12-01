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
// Derived from mlx-vlm's LFM3-Omni (MIT project); see NOTICE.

//! LFM3-Omni media processor.
//!
//! The image and video preprocessing is LFM3-VL's ([`Lfm3VlProcessor`]); this
//! module adds the three pieces the Omni processor needs on top:
//!
//! - [`wrap_media`] puts every `<|image|>`, `<|video|>` and `<|audio|>`
//!   placeholder inside exactly one `<|vision_start|>...<|vision_end|>` pair,
//!   unwrapping an existing pair first.
//! - [`group_seconds`] uses the Omni reference's index-sum timestamp rule.
//! - [`validate_feature_extractor`] rejects a `processor_config.json`
//!   `feature_extractor` block that would feed the encoder a different log-mel
//!   transform than the ported front end, naming the differing keys.
//!
//! Expansion of the placeholders themselves stays with the parents:
//! [`crate::multimodal::lfm3_vl_prompt`] for images and videos and
//! [`crate::audio::lfm3_audio::prompt`] for speech, driven by the runtime.
//!
//! Used by: `models::lfm3_omni`, `server::model_worker`, `multimodal::vlm_runtime`.

use serde_json::Value;

use super::lfm3_vl::{GroupSecondsRule, Lfm3VlProcessor};

/// The hard-coded Omni span markers.
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PLACEHOLDER: &str = "<|image|>";
pub const VIDEO_PLACEHOLDER: &str = "<|video|>";
pub const AUDIO_PLACEHOLDER: &str = "<|audio|>";

/// String placeholders that receive one span pair each.
pub const MEDIA_PLACEHOLDERS: [&str; 3] = [IMAGE_PLACEHOLDER, VIDEO_PLACEHOLDER, AUDIO_PLACEHOLDER];

/// Wrap every media placeholder in `text` in exactly one span pair, unwrapping
/// an existing pair first. Mirrors the reference `Lfm3OmniProcessor.wrap_media`.
#[must_use]
pub fn wrap_media(text: &str) -> String {
    let mut out = text.to_string();
    for token in MEDIA_PLACEHOLDERS {
        let wrapped = format!("{VISION_START}{token}{VISION_END}");
        out = out.replace(&wrapped, token);
        out = out.replace(token, &wrapped);
    }
    out
}

/// Token-level counterpart of [`wrap_media`] for a prompt already tokenized by
/// the chat template. Each media id ends up between exactly one
/// `vision_start`/`vision_end` pair.
pub fn wrap_media_tokens(
    tokens: Vec<i32>,
    vision_start_id: i32,
    vision_end_id: i32,
    media_ids: &[i32],
) -> Vec<i32> {
    // First unwrap exact triples for each media id, then wrap the rest.
    let mut current = tokens;
    for &media in media_ids {
        let mut unwrapped = Vec::with_capacity(current.len());
        let mut index = 0;
        while index < current.len() {
            if current[index] == vision_start_id
                && current.get(index + 1) == Some(&media)
                && current.get(index + 2) == Some(&vision_end_id)
            {
                unwrapped.push(media);
                index += 3;
            } else {
                unwrapped.push(current[index]);
                index += 1;
            }
        }
        let mut wrapped = Vec::with_capacity(unwrapped.len());
        for token in unwrapped {
            if token == media {
                wrapped.push(vision_start_id);
                wrapped.push(media);
                wrapped.push(vision_end_id);
            } else {
                wrapped.push(token);
            }
        }
        current = wrapped;
    }
    current
}

/// Per-temporal-group timestamps under the Omni index-sum rule, passed to the
/// shared LFM3-VL timestamp code rather than a second copy.
#[must_use]
pub fn group_seconds(indices: &[usize], fps: f64, temporal_patch_size: usize) -> Vec<f64> {
    GroupSecondsRule::IndexSum.timestamps(indices, fps, temporal_patch_size)
}

/// One `feature_extractor` setting the ported log-mel front end implements.
struct FeatureSetting {
    key: &'static str,
    expected: Expected,
}

enum Expected {
    Number(f64),
    Text(&'static str),
}

/// The `processor_config.json` `feature_extractor` values the ported front end
/// implements. Mirrors mlx-vlm's `_FEATURES`.
const FEATURE_SETTINGS: &[FeatureSetting] = &[
    FeatureSetting {
        key: "sampling_rate",
        expected: Expected::Number(16_000.0),
    },
    FeatureSetting {
        key: "n_fft",
        expected: Expected::Number(400.0),
    },
    FeatureSetting {
        key: "win_length",
        expected: Expected::Number(400.0),
    },
    FeatureSetting {
        key: "hop_length",
        expected: Expected::Number(160.0),
    },
    FeatureSetting {
        key: "feature_size",
        expected: Expected::Number(128.0),
    },
    FeatureSetting {
        key: "log_floor",
        expected: Expected::Number(-12.0),
    },
    FeatureSetting {
        key: "normalization_offset",
        expected: Expected::Number(4.0),
    },
    FeatureSetting {
        key: "normalization_divisor",
        expected: Expected::Number(4.0),
    },
    FeatureSetting {
        key: "encoder_stride",
        expected: Expected::Number(8.0),
    },
    FeatureSetting {
        key: "padding_side",
        expected: Expected::Text("right"),
    },
];

/// Validate the `feature_extractor` block of `processor_config.json`.
///
/// A missing key takes its expected value, exactly as the reference check does;
/// a present key that differs is collected and the error names every one.
pub fn validate_feature_extractor(settings: Option<&Value>) -> Result<(), String> {
    let Some(settings) = settings else {
        // No block at all: every key takes its default, so nothing differs.
        return Ok(());
    };
    let mut changed = Vec::new();
    for setting in FEATURE_SETTINGS {
        let Some(value) = settings.get(setting.key) else {
            continue;
        };
        let matches = match (&setting.expected, value) {
            (Expected::Number(expected), Value::Number(actual)) => actual
                .as_f64()
                .is_some_and(|actual| (actual - expected).abs() <= 1e-9),
            (Expected::Text(expected), Value::String(actual)) => actual == expected,
            _ => false,
        };
        if !matches {
            changed.push(setting.key);
        }
    }
    if changed.is_empty() {
        return Ok(());
    }
    Err(format!(
        "Unsupported LFM3-Omni feature_extractor settings: {}",
        changed.join(", ")
    ))
}

/// Validate a parsed `processor_config.json` value (the whole file).
pub fn validate_processor_config(config: Option<&Value>) -> Result<(), String> {
    validate_feature_extractor(config.and_then(|config| config.get("feature_extractor")))
}

/// LFM3-Omni processor: the LFM3-VL image/video preprocessing plus the Omni
/// span and timestamp rules.
pub struct Lfm3OmniProcessor {
    vl: Lfm3VlProcessor,
}

impl Lfm3OmniProcessor {
    #[must_use]
    pub fn new(vl: Lfm3VlProcessor) -> Self {
        Self { vl }
    }

    #[must_use]
    pub fn vl(&self) -> &Lfm3VlProcessor {
        &self.vl
    }

    #[must_use]
    pub fn temporal_patch_size(&self) -> usize {
        self.vl.temporal_patch_size()
    }

    /// Preprocess images to `([sum(h*w), patch_dim], image_grid_thw)` through
    /// the LFM3-VL processor.
    pub fn preprocess_images(
        &self,
        images: &[image::DynamicImage],
    ) -> Result<
        (
            mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
            Vec<(i32, i32, i32)>,
        ),
        String,
    > {
        self.vl.preprocess_images(images)
    }

    /// Preprocess pre-sampled video frames through the LFM3-VL processor.
    pub fn preprocess_videos(
        &self,
        videos: &[Vec<image::DynamicImage>],
    ) -> Result<
        (
            mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
            Vec<(i32, i32, i32)>,
        ),
        String,
    > {
        self.vl.preprocess_videos(videos)
    }
}

#[cfg(test)]
#[path = "lfm3_omni_tests.rs"]
mod tests;
