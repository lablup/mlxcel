// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

//! `mlxcel predict` entry for Depth Pro 2 (mlx-vlm `generate.py`:
//! `prediction`, `DepthPro2Predictor.infer`, `infer_video`; and
//! `processing_depth_pro_2.py`).

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use image::{ColorType, DynamicImage, GenericImageView};
use serde_json::{Map, Value, json};

use super::config::{
    Backbone, DepthPro2Config, INPUT_MULTIPLE, PATCH_SIZE, PREFIX_TOKENS, PredictOptions,
    StreamMode, backbone,
};
use super::focal::{FocalEstimator, focal_geometry, focal_length_from_fov};
use super::model::DepthPro2Model;
use super::stream;
use super::trunk::{CrossFrameCache, MAX_SCORE_VALUES};
use super::weights;
use crate::vision::dense::{DenseInput, DenseOutput, DensePredictor};

const TASKS: &[&str] = &["depth"];
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
/// Bound on values held on the host: the normalized frames plus both outputs.
const MAX_HOST_WORKING_VALUES: usize = 512 * 1024 * 1024;
/// Bound on the estimated device working set of one clip, in values.
const MAX_MODEL_WORKING_VALUES: usize = 3 * 1024 * 1024 * 1024;

pub struct DepthPro2Predictor {
    model: DepthPro2Model,
    config: DepthPro2Config,
}

impl DepthPro2Predictor {
    pub fn load(path: &Path) -> Result<Box<dyn DensePredictor>> {
        let config: DepthPro2Config = crate::vision::dense::registry::read_checkpoint_config(path)?;
        config.validate()?;
        let weights = weights::load(path)?;
        let model = DepthPro2Model::load(&weights, &config)
            .with_context(|| format!("load Depth Pro 2 checkpoint {}", path.display()))?;
        Ok(Box::new(Self { model, config }))
    }

    fn focal(
        &self,
        options: &PredictOptions,
        pixels: &[f32],
        frames: usize,
        size: (usize, usize),
    ) -> Result<Focal> {
        if let Some(f_px) = options.f_px {
            return Ok(Focal { f_px, angles: None });
        }
        let standalone;
        let estimator = match (&self.model.fov, &options.focal_checkpoint) {
            (Some(bundled), _) => bundled,
            (None, Some(path)) => {
                standalone = FocalEstimator::from_dir(path)?;
                &standalone
            }
            (None, None) => bail!(
                "this Depth Pro 2 checkpoint has no bundled focal estimator (`fov: false`); \
                 pass a focal length with --opts '{{\"f_px\": <pixels>}}' or the \
                 apple/DepthPro2-focal directory with --opts '{{\"focal_checkpoint\": \"<path>\"}}'"
            ),
        };
        let input = to_array(pixels, frames, size)?;
        let angles = estimator.angles(&input)?;
        Ok(Focal {
            f_px: focal_length_from_fov(&angles, size.0, size.1)?,
            angles: Some(angles),
        })
    }

    fn infer(&self, input: &DenseInput, options: &PredictOptions) -> Result<DenseOutput> {
        let images: &[DynamicImage] = match input {
            DenseInput::Image(image) => std::slice::from_ref(image),
            DenseInput::Video { frames, .. } => frames,
        };
        let size = frame_size(images)?;
        let frames = images.len();
        let clip = match (input.is_video(), options.mode) {
            (false, _) => 1,
            (true, StreamMode::Buffered) => options.window.min(frames),
            (true, StreamMode::Unbuffered) => 1,
        };
        let ring = match (input.is_video(), options.mode) {
            (true, StreamMode::Unbuffered) => options.window.min(frames),
            _ => 0,
        };
        // Video estimates one focal length from the first window.
        let focal_frames = if input.is_video() {
            options.window.min(frames)
        } else {
            1
        };
        // A given `f_px` skips the estimator, and with it the focal pass.
        let estimator_frames = if options.f_px.is_some() {
            0
        } else {
            focal_frames
        };
        check_budget(&self.config, frames, clip, ring, estimator_frames, size)?;
        let pixels = preprocess(images)?;
        let pixels_per_frame = size.0 * size.1;
        let frame_values = pixels_per_frame * 3;
        let clip_pixels = |indices: &[usize]| -> Vec<f32> {
            indices
                .iter()
                .flat_map(|&index| &pixels[index * frame_values..(index + 1) * frame_values])
                .copied()
                .collect()
        };

        let focal = self.focal(
            options,
            &pixels[..focal_frames * frame_values],
            focal_frames,
            size,
        )?;

        let inverse: Vec<Vec<f32>> = if !input.is_video() {
            vec![self.run(&pixels, 1, size, None)?.remove(0)]
        } else if options.mode == StreamMode::Buffered {
            stream::buffered(frames, options.window, options.overlap, |indices| {
                self.run(&clip_pixels(indices), indices.len(), size, None)
            })?
        } else {
            let mut cache = CrossFrameCache::new(options.window.min(frames));
            (0..frames)
                .map(|index| {
                    Ok(self
                        .run(&clip_pixels(&[index]), 1, size, Some(&mut cache))?
                        .remove(0))
                })
                .collect::<Result<_>>()?
        };
        drop(pixels);
        outputs(inverse, input.is_video(), size, focal, options, frames)
    }

    /// One clip through the model, returned per frame on the host.
    fn run(
        &self,
        pixels: &[f32],
        frames: usize,
        size: (usize, usize),
        cache: Option<&mut CrossFrameCache>,
    ) -> Result<Vec<Vec<f32>>> {
        let input = to_array(pixels, frames, size)?;
        let inverse = match cache {
            Some(cache) => {
                let inverse = self.model.forward(&input, Some(&mut *cache))?;
                cache.materialize(&inverse);
                inverse
            }
            None => {
                let inverse = self.model.forward(&input, None)?;
                mlxcel_core::eval(&inverse);
                inverse
            }
        };
        let values = mlxcel_core::utils::array_to_vec_f32(&inverse);
        let plane = size.0 * size.1;
        ensure!(
            values.len() == frames * plane,
            "Depth Pro 2 returned {} values for {frames} frames",
            values.len()
        );
        Ok(values.chunks_exact(plane).map(<[f32]>::to_vec).collect())
    }
}

/// `(height, width)` shared by every frame; upstream refuses mixed sizes.
fn frame_size(images: &[DynamicImage]) -> Result<(usize, usize)> {
    let first = images
        .first()
        .ok_or_else(|| anyhow::anyhow!("Depth Pro 2 needs at least one frame"))?;
    let (width, height) = first.dimensions();
    ensure!(
        images
            .iter()
            .all(|image| image.dimensions() == (width, height)),
        "All frames in a Depth Pro 2 stream must have the same shape"
    );
    Ok((height as usize, width as usize))
}

struct Focal {
    f_px: f32,
    angles: Option<Vec<[f32; 2]>>,
}

fn to_array(pixels: &[f32], frames: usize, size: (usize, usize)) -> Result<weights::Array> {
    let shape = [
        i32::try_from(frames)?,
        i32::try_from(size.0)?,
        i32::try_from(size.1)?,
        3,
    ];
    ensure!(
        pixels.len() == frames * size.0 * size.1 * 3,
        "Depth Pro 2 input holds {} values for {frames} frames of {}x{}",
        pixels.len(),
        size.1,
        size.0
    );
    Ok(mlxcel_core::from_slice_f32(pixels, &shape))
}

/// `DepthPro2Processor`: RGB to `[0, 1]` (8-bit by 255, 16-bit by 65535,
/// float taken as is), alpha dropped, then ImageNet mean and std, channels
/// last. Frames are concatenated `[T, H, W, 3]`.
pub fn preprocess(images: &[DynamicImage]) -> Result<Vec<f32>> {
    let mut values = Vec::new();
    for image in images {
        // 8-bit sources divide by 255 in f32 exactly as upstream's processor
        // does after PIL's RGB conversion; `to_rgb32f` rounds gray differently.
        let rgb: Vec<f32> = match image.color() {
            ColorType::L8 | ColorType::La8 | ColorType::Rgb8 | ColorType::Rgba8 => image
                .to_rgb8()
                .into_raw()
                .into_iter()
                .map(|value| f32::from(value) / 255.0)
                .collect(),
            _ => image.to_rgb32f().into_raw(),
        };
        values.try_reserve(rgb.len())?;
        for pixel in rgb.chunks_exact(3) {
            for (channel, &value) in pixel.iter().enumerate() {
                ensure!(value.is_finite(), "Depth Pro 2 input pixels must be finite");
                values.push((value - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel]);
            }
        }
    }
    Ok(values)
}

fn checked(label: &str, factors: &[usize]) -> Result<usize> {
    factors.iter().try_fold(1usize, |product, &factor| {
        product
            .checked_mul(factor)
            .ok_or_else(|| anyhow::anyhow!("Depth Pro 2 {label} size overflowed"))
    })
}

fn checked_sum(values: &[usize]) -> Result<usize> {
    values
        .iter()
        .try_fold(0usize, |sum, &value| sum.checked_add(value))
        .ok_or_else(|| anyhow::anyhow!("Depth Pro 2 working set overflowed"))
}

/// Device values of one trunk pass over `clip` frames of `patches` patch
/// tokens, as `(running, taps)`: `running` is live while the blocks run and
/// `taps` is what the decoder keeps once the trunk has returned.
fn trunk_values(backbone: Backbone, clip: usize, patches: usize) -> Result<(usize, usize)> {
    let tokens = checked("token", &[clip, patches + PREFIX_TOKENS])?;
    let dim = backbone.dim;
    // The running sequence, four retained taps, and one block's temporaries
    // (QKV, the 4x or gated 8x MLP hidden, norm and attention outputs).
    let mlp = if backbone.gated { 8 } else { 4 };
    let trunk = checked("trunk", &[tokens, dim, 5 + 3 + mlp + 2])?;
    // One attention score block, its softmax and one temporary.
    let scores = 3 * MAX_SCORE_VALUES;
    let taps = checked("taps", &[4, tokens, dim])?;
    Ok((checked_sum(&[trunk, scores])?, taps))
}

/// Estimated device values live while one clip of `clip` frames runs at
/// `size` (padded to 32), with `ring` frames of cross-frame keys and values
/// cached when streaming (0 otherwise).
///
/// The trunk and the decoder do not run at the same time: the attention score
/// blocks are gone once `encode` returns, and the full-resolution head only
/// runs after it. Only the four taps and the cache live through both phases,
/// so the estimate is the larger phase plus the cache.
pub fn model_working_values(
    config: &DepthPro2Config,
    clip: usize,
    ring: usize,
    size: (usize, usize),
) -> Result<usize> {
    let backbone = config.validate()?;
    let pad = |side: usize| side.div_ceil(INPUT_MULTIPLE) * INPUT_MULTIPLE;
    let (height, width) = (pad(size.0), pad(size.1));
    let patches = checked("patch grid", &[height / PATCH_SIZE, width / PATCH_SIZE])?;
    let dim = backbone.dim;
    let (trunk, taps) = trunk_values(backbone, clip, patches)?;
    // Streaming keeps keys and values of `ring` frames per cross-frame block.
    let cache = checked(
        "cross-frame cache",
        &[
            2 * config.cross_frame_blocks.len(),
            ring,
            patches + PREFIX_TOKENS,
            dim,
        ],
    )?;
    // One frame is decoded at a time and the full-resolution head dominates.
    // Its per-pixel cost includes MLX's and cuDNN's convolution temporaries,
    // so it is calibrated against device peaks measured on GB10 (see
    // `working_set_estimate_bounds_the_measured_peak`) rather than counted
    // tensor by tensor: S (`dim_decoder` 64) grew by about 195 values per
    // pixel between 1080p and 1440x1920.
    let head = checked("head", &[height, width, config.dim_decoder * 3 / 2 + 128])?;
    let decode = checked_sum(&[taps, head])?;
    checked_sum(&[trunk.max(decode), cache])
}

/// Estimated device values of the focal pass over `frames` frames at `size`
/// (0 frames when `f_px` is given): the normalized frames, their resized copy
/// and the ViT-S trunk at the estimator's resolution. The pass finishes before
/// the model runs, so it is a separate phase.
pub fn focal_working_values(frames: usize, size: (usize, usize)) -> Result<usize> {
    if frames == 0 {
        return Ok(0);
    }
    let geometry = focal_geometry(size.0, size.1)?;
    let (resize_h, resize_w) = geometry.resize;
    let (crop_h, crop_w) = geometry.crop.map_or(geometry.resize, |(keep, _)| keep);
    let input = checked("focal input", &[frames, size.0, size.1, 3])?;
    let resized = checked("focal resize", &[frames, resize_h, resize_w, 3])?;
    let patches = checked("focal grid", &[crop_h / PATCH_SIZE, crop_w / PATCH_SIZE])?;
    let small = backbone("vit_small_patch16_dinov3").expect("ViT-S preset");
    let (trunk, _) = trunk_values(small, frames, patches)?;
    checked_sum(&[input, resized, trunk])
}

fn check_budget(
    config: &DepthPro2Config,
    frames: usize,
    clip: usize,
    ring: usize,
    focal_frames: usize,
    size: (usize, usize),
) -> Result<()> {
    // Normalized input plus `inverse_depth` and `depth` for every frame.
    let host = checked("host output", &[frames, size.0, size.1, 3 + 2])?;
    ensure!(
        host <= MAX_HOST_WORKING_VALUES,
        "Depth Pro 2 input of {frames} frame{} at {}x{} exceeds the \
         {MAX_HOST_WORKING_VALUES}-value host limit; use fewer frames (--max-frames) or a smaller \
         input",
        if frames == 1 { "" } else { "s" },
        size.1,
        size.0
    );
    // The focal pass and the model run one after the other.
    let model = model_working_values(config, clip, ring, size)?
        .max(focal_working_values(focal_frames, size)?);
    let at_once = clip.max(ring).max(focal_frames).max(1);
    let plural = if at_once == 1 { "" } else { "s" };
    ensure!(
        model <= MAX_MODEL_WORKING_VALUES,
        "Depth Pro 2 needs about {model} working values for {at_once} frame{plural} of {}x{} at \
         once, over the {MAX_MODEL_WORKING_VALUES}-value limit; use a smaller input or, for \
         video, a smaller `window` option",
        size.1,
        size.0
    );
    Ok(())
}

/// `prediction()`: metric depth `f_px / (W * inverse_depth)`, where zero
/// inverse depth is infinite depth.
pub fn metric_depth(inverse: &[f32], f_px: f32, width: usize) -> Vec<f32> {
    let width = width as f32;
    inverse
        .iter()
        .map(|&value| f_px / (width * value))
        .collect()
}

fn outputs(
    inverse: Vec<Vec<f32>>,
    is_video: bool,
    size: (usize, usize),
    focal: Focal,
    options: &PredictOptions,
    frames: usize,
) -> Result<DenseOutput> {
    ensure!(
        inverse.len() == frames,
        "Depth Pro 2 returned {} frames",
        inverse.len()
    );
    let (height, width) = (i32::try_from(size.0)?, i32::try_from(size.1)?);
    let shape: Vec<i32> = if is_video {
        vec![i32::try_from(frames)?, height, width]
    } else {
        vec![height, width]
    };
    let inverse: Vec<f32> = inverse.into_iter().flatten().collect();
    ensure!(
        inverse.iter().all(|value| value.is_finite()),
        "Depth Pro 2 produced non-finite inverse depth"
    );
    let depth = metric_depth(&inverse, focal.f_px, size.1);
    let mut tensors = BTreeMap::new();
    tensors.insert("depth".into(), mlxcel_core::from_slice_f32(&depth, &shape));
    tensors.insert(
        "inverse_depth".into(),
        mlxcel_core::from_slice_f32(&inverse, &shape),
    );
    let mut meta = Map::new();
    meta.insert("focallength_px".into(), json!(focal.f_px));
    meta.insert(
        "focal_source".into(),
        Value::String(
            if focal.angles.is_some() {
                "estimated"
            } else {
                "f_px"
            }
            .into(),
        ),
    );
    if let Some(angles) = &focal.angles {
        meta.insert("fov_degrees".into(), json!(angles));
    }
    meta.insert("units".into(), Value::String("metres".into()));
    meta.insert("frames".into(), json!(frames));
    if is_video {
        meta.insert("mode".into(), Value::String(options.mode.as_str().into()));
        meta.insert("window".into(), json!(options.window));
        meta.insert("overlap".into(), json!(options.overlap));
    }
    Ok(DenseOutput {
        tensors,
        meta,
        ..Default::default()
    })
}

impl DensePredictor for DepthPro2Predictor {
    fn family(&self) -> &'static str {
        "depth_pro_2"
    }
    fn tasks(&self) -> &[&'static str] {
        TASKS
    }
    fn predict(&self, input: &DenseInput, opts: &Map<String, Value>) -> Result<DenseOutput> {
        let options = PredictOptions::parse(opts)?;
        self.infer(input, &options)
    }
}

#[cfg(test)]
#[path = "predictor_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "real_tests.rs"]
mod real_tests;
