// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

//! Depth Pro 2 checkpoint configuration and `--opts` parsing.
//!
//! Field names, defaults, presets and validation messages follow mlx-vlm's
//! `mlx_vlm/models/depth_pro_2/config.py` and `generate.py`.

use std::path::PathBuf;

use anyhow::{Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Map, Value};

/// DINOv3 patch edge in pixels.
pub const PATCH_SIZE: usize = 16;
/// One class token and four register tokens precede the patch tokens.
pub const PREFIX_TOKENS: usize = 5;
/// Inputs are edge-padded to this multiple, so the patch grid is always even.
pub const INPUT_MULTIPLE: usize = PATCH_SIZE * 2;
/// Upstream `DEFAULT_WINDOW` and `DEFAULT_OVERLAP` for video.
pub const DEFAULT_WINDOW: usize = 16;
pub const DEFAULT_OVERLAP: usize = 4;

/// Width, depth, attention heads, and whether the MLP is SwiGLU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Backbone {
    pub dim: usize,
    pub depth: usize,
    pub heads: usize,
    pub gated: bool,
}

impl Backbone {
    pub fn head_dim(&self) -> usize {
        self.dim / self.heads
    }
}

/// The four DINOv3 trunks upstream's `BACKBONES` table names.
pub fn backbone(preset: &str) -> Option<Backbone> {
    let (dim, depth, heads, gated) = match preset {
        "vit_small_patch16_dinov3" => (384, 12, 6, false),
        "vit_base_patch16_dinov3" => (768, 12, 12, false),
        "vit_large_patch16_dinov3.lvd1689m" => (1024, 24, 16, false),
        "vit_huge_plus_patch16_dinov3" => (1280, 32, 20, true),
        _ => return None,
    };
    Some(Backbone {
        dim,
        depth,
        heads,
        gated,
    })
}

/// `config.json` of a Depth Pro 2 checkpoint. Missing fields take upstream's
/// `ModelConfig` defaults, which is what the PyTorch-layout `apple/DepthPro2-*`
/// configs rely on (they carry no `model_type`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct DepthPro2Config {
    pub model_type: String,
    pub backbone_preset: String,
    pub reassembled_blocks: Vec<usize>,
    pub cross_frame_blocks: Vec<usize>,
    pub dims_reassemble: Vec<usize>,
    pub dim_decoder: usize,
    /// Whether the focal-length estimator is bundled under `fov.*`.
    pub fov: bool,
}

impl Default for DepthPro2Config {
    fn default() -> Self {
        Self {
            model_type: "depth_pro_2".into(),
            backbone_preset: "vit_small_patch16_dinov3".into(),
            reassembled_blocks: vec![2, 5, 8, 11],
            cross_frame_blocks: vec![5, 7, 9, 11],
            dims_reassemble: vec![48, 96, 192, 384],
            dim_decoder: 64,
            fov: false,
        }
    }
}

impl DepthPro2Config {
    /// Upstream `ModelConfig.__post_init__`, with its messages.
    pub fn validate(&self) -> Result<Backbone> {
        let Some(backbone) = backbone(&self.backbone_preset) else {
            bail!("Unknown Depth Pro 2 backbone: {}", self.backbone_preset);
        };
        let taps = &self.reassembled_blocks;
        let ordered = taps.windows(2).all(|pair| pair[0] < pair[1]);
        ensure!(
            taps.len() == 4 && ordered && taps[3] < backbone.depth,
            "Depth Pro 2 requires four ordered feature taps within the backbone"
        );
        ensure!(
            self.cross_frame_blocks
                .iter()
                .all(|&block| block < backbone.depth),
            "Depth Pro 2 cross-frame blocks must be within the backbone"
        );
        ensure!(
            self.dims_reassemble.len() == 4 && self.dims_reassemble.iter().all(|&dim| dim >= 1),
            "Depth Pro 2 requires four positive feature widths"
        );
        ensure!(
            self.dim_decoder >= 2,
            "Depth Pro 2 decoder width must be at least 2"
        );
        Ok(backbone)
    }
}

/// How video frames are grouped, upstream `DepthStream(mode=...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamMode {
    /// Overlapping clips attended jointly, crossfaded on the overlap.
    Buffered,
    /// One frame at a time through a ring of the last `window` frames.
    Unbuffered,
}

impl StreamMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Buffered => "buffered",
            Self::Unbuffered => "unbuffered",
        }
    }
}

/// Parsed `--opts` for the `depth` task.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictOptions {
    pub f_px: Option<f32>,
    pub window: usize,
    /// Effective overlap: always 0 in unbuffered mode, as upstream sets it.
    pub overlap: usize,
    pub mode: StreamMode,
    pub focal_checkpoint: Option<PathBuf>,
}

const OPTION_KEYS: &str = "f_px, window, overlap, mode, focal_checkpoint";

fn count_option(opts: &Map<String, Value>, key: &str, default: usize) -> Result<usize> {
    match opts.get(key) {
        None => Ok(default),
        Some(value) => value
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| {
                anyhow::anyhow!("Depth Pro 2 option `{key}` must be a nonnegative integer")
            }),
    }
}

impl PredictOptions {
    pub fn parse(opts: &Map<String, Value>) -> Result<Self> {
        for (key, value) in opts {
            match key.as_str() {
                "f_px" | "window" | "overlap" | "mode" | "focal_checkpoint" => {}
                "task" => ensure!(
                    value.as_str() == Some("depth"),
                    "Depth Pro 2 supports only the `depth` task"
                ),
                _ => bail!("unknown Depth Pro 2 option `{key}`; expected one of {OPTION_KEYS}"),
            }
        }
        let f_px = match opts.get("f_px") {
            None | Some(Value::Null) => None,
            Some(value) => {
                let focal = value.as_f64().map(|value| value as f32);
                match focal {
                    Some(focal) if focal.is_finite() && focal > 0.0 => Some(focal),
                    _ => bail!(
                        "Depth Pro 2 option `f_px` must be a positive finite focal length in pixels"
                    ),
                }
            }
        };
        let mode = match opts.get("mode") {
            None => StreamMode::Buffered,
            Some(value) => match value.as_str() {
                Some("buffered") => StreamMode::Buffered,
                Some("unbuffered") => StreamMode::Unbuffered,
                _ => bail!("Depth Pro 2 option `mode` must be 'buffered' or 'unbuffered'"),
            },
        };
        let window = count_option(opts, "window", DEFAULT_WINDOW)?;
        ensure!(
            window >= 1,
            "Depth Pro 2 option `window` must contain at least one frame"
        );
        let overlap = count_option(opts, "overlap", DEFAULT_OVERLAP)?;
        let overlap = match mode {
            StreamMode::Buffered => {
                ensure!(
                    overlap < window,
                    "Depth Pro 2 option `overlap` ({overlap}) must be smaller than `window` \
                     ({window}); they default to {DEFAULT_OVERLAP} and {DEFAULT_WINDOW}"
                );
                overlap
            }
            StreamMode::Unbuffered => 0,
        };
        let focal_checkpoint = match opts.get("focal_checkpoint") {
            None | Some(Value::Null) => None,
            Some(Value::String(path)) if !path.is_empty() => Some(PathBuf::from(path)),
            Some(_) => bail!("Depth Pro 2 option `focal_checkpoint` must be a directory path"),
        };
        Ok(Self {
            f_px,
            window,
            overlap,
            mode,
            focal_checkpoint,
        })
    }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
