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

//! FLUX.3 Image Klein text-to-image and editing (family `flux3`).
//!
//! A port of <https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/flux3>
//! (which credits BFL's Apache-2.0 reference,
//! <https://github.com/black-forest-labs/flux-3-image-klein>) for
//! `black-forest-labs/flux-3-image-klein` (distilled flow map, 16 steps,
//! guidance 1) and `black-forest-labs/flux-3-image-klein-base` (50 steps,
//! CFG 3.5): generation, editing with 1 to 10 references, and layout boxes.
//! See `docs/image-generation.md`.
//!
//! The transformer is new (three early streams, a joint single stream, a
//! flow-map target-time embedding), so this is its own family rather than a
//! FLUX.2 variant; it reuses FLUX.2's RoPE, time embedding, text ids, latent
//! packing, tokenizer wrapper and VAE, and the shared Qwen3 conditioner.
//!
//! Prompt expansion through the `flux-3-image-klein-pup` VLM, which upstream
//! enables by default, is not implemented: `upsample_prompt: true` and
//! `prompt_expansion_model` are refused, and every run is upstream's
//! `upsample_prompt=False` path.
//!
//! Generation batches `n` images from one noise tensor and reports `seed` for
//! each, as FLUX.2 does; edits run once per image with seed `seed + i`.

pub mod boxes;
pub mod conditioner;
pub mod config;
pub mod edit;
pub mod pipeline;
pub mod transformer;
pub mod weights;

#[cfg(test)]
mod parity_tests;

use std::path::Path;

use anyhow::{Result, bail};
use image::DynamicImage;
use serde_json::{Map, Value};

use self::config::{Flux3Config, Flux3Layout, MAX_TEXT_TOKENS, validate_dimensions};
use self::edit::{MAX_REFERENCES, PreparedReference, default_edit_size, prepare_reference};
use self::pipeline::{Flux3Pipeline, RunSpec};
use super::flux2::Flux2Model;
use super::pipeline::{
    GeneratedImage, ImageGenerationModel, ImageRequest, ImageSamplingDefaults, ImageTask,
};

/// Probe family name.
pub const FAMILY: &str = "flux3";

/// Request options read from `extra` (`--gen-kwargs`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Flux3Options {
    /// Prompt token cap, `1..=4096`; `None` is the package's `max_tokens`.
    pub max_sequence_length: Option<usize>,
    /// Layout boxes, appended to the prompt on the `0..1000` canvas.
    pub boxes: Vec<Value>,
}

impl Flux3Options {
    /// Parse and check `extra` against a request for `n` images.
    pub fn from_extra(extra: &Map<String, Value>, n: u32) -> Result<Self> {
        let max_sequence_length = match extra.get("max_sequence_length") {
            None | Some(Value::Null) => None,
            Some(v) => match v.as_u64() {
                Some(n) if (1..=MAX_TEXT_TOKENS as u64).contains(&n) => Some(n as usize),
                _ => bail!(
                    "max_sequence_length must be an integer between 1 and {MAX_TEXT_TOKENS}, \
                     got {v}"
                ),
            },
        };
        match extra.get("num_images") {
            None | Some(Value::Null) => {}
            Some(v) if v.as_u64() == Some(u64::from(n)) => {}
            Some(v) => bail!(
                "num_images is the request's image count (n = {n}) and must match it, got {v}"
            ),
        }
        match extra.get("upsample_prompt") {
            None | Some(Value::Null) | Some(Value::Bool(false)) => {}
            Some(Value::Bool(true)) => bail!(
                "FLUX.3 upsample_prompt is not supported by mlxcel: prompt expansion through \
                 the flux-3-image-klein-pup VLM is not implemented; pass a detailed caption \
                 instead"
            ),
            Some(v) => bail!("upsample_prompt must be true or false, got {v}"),
        }
        if let Some(v) = extra.get("prompt_expansion_model")
            && !v.is_null()
        {
            bail!(
                "FLUX.3 prompt_expansion_model is not supported by mlxcel: prompt expansion is \
                 not implemented; pass a detailed caption instead"
            );
        }
        let boxes = match extra.get("boxes") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => items.clone(),
            Some(v) => bail!("boxes must be a list of box objects, got {v}"),
        };
        // Malformed boxes are the caller's fault: reject them before any work.
        boxes::to_canvas(&boxes)?;
        Ok(Self {
            max_sequence_length,
            boxes,
        })
    }
}

/// A loaded FLUX.3 package.
pub struct Flux3Model {
    pipeline: Flux3Pipeline,
}

impl Flux3Model {
    /// Check the layout and config and read the tokenizer. The text encoder,
    /// transformer and VAE load on the first request, as upstream does.
    pub fn load(path: &Path) -> Result<Self> {
        let config = Flux3Config::from_dir(path)?;
        let layout = Flux3Layout::from_dir(path)?;
        Ok(Self {
            pipeline: Flux3Pipeline::new(layout, config)?,
        })
    }

    #[must_use]
    pub fn pipeline(&self) -> &Flux3Pipeline {
        &self.pipeline
    }

    fn config(&self) -> &Flux3Config {
        self.pipeline.config()
    }

    /// Prepare the references, choose the output size and the crop-back.
    ///
    /// The CLI and the server fill an edit's missing size from
    /// [`ImageGenerationModel::default_edit_size`], which sees only the first
    /// reference: a lone reference's padded canvas. A size equal to that
    /// default is therefore read as "no size requested": a lone padded
    /// reference is cropped back to its unpadded area, and several
    /// references take the first one's own (1 MP) size, as upstream does.
    fn plan_edit(references: &[DynamicImage], width: u32, height: u32) -> Result<EditPlan> {
        let Some(first) = references.first() else {
            bail!("FLUX.3 editing requires at least one reference image");
        };
        let multi = references.len() > 1;
        let prepared: Vec<PreparedReference> = references
            .iter()
            .map(|r| prepare_reference(r, multi))
            .collect();
        let defaulted = (width, height) == default_edit_size(first.width(), first.height());
        let size = if multi && defaulted {
            prepared[0].image.dimensions()
        } else {
            (width, height)
        };
        validate_dimensions(size.0, size.1)?;
        let crop = if multi || !defaulted {
            None
        } else {
            prepared[0].crop
        };
        Ok(EditPlan {
            references: prepared.into_iter().map(|p| p.image).collect(),
            size,
            crop,
        })
    }
}

/// Prepared references, the size to sample at and the area to return.
pub struct EditPlan {
    pub references: Vec<image::RgbImage>,
    pub size: (u32, u32),
    pub crop: Option<edit::CropBox>,
}

impl Flux3Model {
    /// [`Self::plan_edit`] for a request, for tests.
    #[cfg(test)]
    pub(crate) fn plan(req: &ImageRequest) -> Result<EditPlan> {
        Self::plan_edit(&req.reference_images, req.width, req.height)
    }
}

/// [`super::registry::FAMILIES`] constructor.
pub fn load(path: &Path) -> Result<Box<dyn ImageGenerationModel>> {
    Ok(Box::new(Flux3Model::load(path)?))
}

impl ImageGenerationModel for Flux3Model {
    fn family(&self) -> &'static str {
        FAMILY
    }

    fn supports(&self, _task: ImageTask) -> bool {
        true
    }

    fn variant(&self) -> Option<&'static str> {
        Some(self.config().variant())
    }

    fn defaults(&self, _task: ImageTask) -> ImageSamplingDefaults {
        ImageSamplingDefaults {
            steps: self.config().default_steps,
            guidance: self.config().default_guidance,
        }
    }

    fn default_edit_size(&self) -> fn(u32, u32) -> (u32, u32) {
        default_edit_size
    }

    /// Sizes, the `extra` options, the reference count and the guidance a
    /// flow map accepts, checked before anything runs.
    fn check_request(&self, req: &ImageRequest) -> Result<()> {
        validate_dimensions(req.width, req.height)?;
        Flux3Options::from_extra(&req.extra, req.n)?;
        if req.task == ImageTask::Edit
            && !(1..=MAX_REFERENCES).contains(&req.reference_images.len())
        {
            bail!(
                "FLUX.3 editing requires between 1 and {MAX_REFERENCES} reference images, got {}",
                req.reference_images.len()
            );
        }
        let guidance = req.resolve_guidance(self.defaults(req.task));
        if self.config().flow_map {
            if guidance != 1.0 {
                bail!(
                    "The distilled FLUX.3 flow map runs without CFG; use guidance 1, got {guidance}"
                );
            }
            if req
                .negative_prompt
                .as_deref()
                .is_some_and(|p| !p.trim().is_empty())
            {
                bail!(
                    "The distilled FLUX.3 flow map runs without CFG and takes no negative prompt"
                );
            }
        }
        Ok(())
    }

    fn generate(&self, req: &ImageRequest) -> Result<Vec<GeneratedImage>> {
        self.check_request(req)?;
        let defaults = self.defaults(req.task);
        let steps = req.resolve_steps(defaults);
        let guidance = req.resolve_guidance(defaults);
        let options = Flux3Options::from_extra(&req.extra, req.n)?;
        let prompt = boxes::prompt_with_boxes(&req.prompt, &options.boxes)?;
        let revised_prompt = (prompt != req.prompt).then(|| prompt.clone());
        let negative = req.negative_prompt.as_deref().unwrap_or("");
        let image =
            |pixels: &mlxcel_core::MlxArray, index: i32, seed: u64| -> Result<GeneratedImage> {
                let (pixels, width, height) = Flux2Model::pixels(pixels, index)?;
                Ok(GeneratedImage {
                    pixels,
                    width,
                    height,
                    channels: 3,
                    seed,
                    revised_prompt: revised_prompt.clone(),
                })
            };
        let mut out = Vec::with_capacity(req.n as usize);
        match req.task {
            ImageTask::Generate => {
                let batch = i32::try_from(req.n)?;
                let pixels = self.pipeline.run(&RunSpec {
                    prompt: &prompt,
                    negative,
                    references: &[],
                    encoded_references: None,
                    seed: req.seed,
                    steps,
                    width: req.width,
                    height: req.height,
                    guidance,
                    batch,
                    max_sequence_length: options.max_sequence_length,
                    crop: None,
                })?;
                for i in 0..batch {
                    out.push(image(&pixels, i, req.seed)?);
                }
            }
            ImageTask::Edit => {
                let EditPlan {
                    references,
                    size: (width, height),
                    crop,
                } = Self::plan_edit(&req.reference_images, req.width, req.height)?;
                // Encode the references once for all `n` images.
                let encoded = self.pipeline.encode_references(&references)?;
                for i in 0..req.n {
                    let seed = req.seed_for(i);
                    let pixels = self.pipeline.run(&RunSpec {
                        prompt: &prompt,
                        negative,
                        references: &references,
                        encoded_references: encoded.as_ref(),
                        seed,
                        steps,
                        width,
                        height,
                        guidance,
                        batch: 1,
                        max_sequence_length: options.max_sequence_length,
                        crop,
                    })?;
                    out.push(image(&pixels, 0, seed)?);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
