// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

//! Depth Pro 2 metric depth for still images and video clips.
//!
//! Ported from mlx-vlm's `mlx_vlm/models/depth_pro_2` (Blaizzy/mlx-vlm#2777,
//! MIT License), which follows Apple's reference implementation
//! (apple-aiml-research/ml-depth-pro-2). See `NOTICE` for both.
//!
//! The network is a DINOv3 ViT whose cross-frame blocks attend jointly over a
//! clip, a DPT decoder, and Apple's focal-length estimator. It predicts
//! focal-normalized inverse depth; metric depth is `f_px / (W * inverse)`.

mod config;
mod focal;
mod model;
mod predictor;
mod stream;
mod trunk;
mod weights;

use std::path::Path;

use anyhow::Result;

use super::DensePredictor;

pub use config::{DepthPro2Config, PredictOptions, StreamMode, backbone};
pub use predictor::DepthPro2Predictor;

pub fn load(path: &Path) -> Result<Box<dyn DensePredictor>> {
    DepthPro2Predictor::load(path)
}
