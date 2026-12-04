// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! SAM 3D Body's body-only monocular human mesh predictor.
pub(in crate::vision::dense) mod backbone;
mod camera;
pub(in crate::vision::dense) mod config;
mod decoder;
mod layers;
mod mhr_body;
mod mhr_head;
mod mhr_utils;
mod model;
mod ops;
mod predictor;
mod preprocess;
mod prompt_encoder;
// Depth Pro 2 shares `rope::apply_rope` with this backbone.
pub(in crate::vision::dense) mod rope;
mod sanitize;
pub use predictor::load;
