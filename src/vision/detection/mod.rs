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

//! Config-dispatched object-detection vision models.
//!
//! Detection models output bounding boxes rather than a token stream, so they
//! sit outside the text/VLM generation flow and are exposed through the
//! `detect` CLI subcommand.

use std::io::Read;
use std::path::Path;

pub mod pp_doclayout_v3;
pub mod rfdetr;
pub mod rt_detr_v2;
pub mod yolo11;

pub use pp_doclayout_v3::{PpDocLayoutV3Config, PpDocLayoutV3Model, PpDocLayoutV3Predictor};
pub use rfdetr::{RfDetrConfig, RfDetrModel, RfDetrPredictor};
pub use rt_detr_v2::{RtDetrV2Config, RtDetrV2Model, RtDetrV2Predictor};
pub use yolo11::{Yolo11Config, Yolo11Predictor};

const MAX_DETECTOR_METADATA_BYTES: usize = 1024 * 1024;

pub(crate) fn read_bounded_metadata(path: &Path) -> Result<String, String> {
    let file = std::fs::File::open(path)
        .map_err(|error| format!("failed to open {}: {error}", path.display()))?;
    let length = file
        .metadata()
        .map_err(|error| format!("failed to inspect {}: {error}", path.display()))?
        .len();
    if length > MAX_DETECTOR_METADATA_BYTES as u64 {
        return Err(format!(
            "{} exceeds the {MAX_DETECTOR_METADATA_BYTES} byte detector metadata limit",
            path.display()
        ));
    }
    let mut bytes = Vec::with_capacity(length as usize);
    file.take(MAX_DETECTOR_METADATA_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
    if bytes.len() > MAX_DETECTOR_METADATA_BYTES {
        return Err(format!(
            "{} exceeds the {MAX_DETECTOR_METADATA_BYTES} byte detector metadata limit",
            path.display()
        ));
    }
    String::from_utf8(bytes)
        .map_err(|error| format!("{} is not valid UTF-8: {error}", path.display()))
}

/// One detected box.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    /// `(left, top, right, bottom)` in original-image pixel coordinates.
    pub bbox: [f32; 4],
    /// Confidence in `[0, 1]`.
    pub score: f32,
    /// Integer class id. Repeated class names still retain distinct ids.
    pub label: usize,
    /// Human-readable class name.
    pub class_name: String,
    /// One-based model reading order. Detectors without an order head use
    /// `None`; callers must then derive their own geometric order.
    pub reading_order: Option<u32>,
    /// Optional binary instance mask in original-image coordinates.
    pub mask: Option<image::GrayImage>,
}

/// All detections for one image.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DetectionResult {
    pub detections: Vec<Detection>,
}

/// Config-dispatched detector used by the `detect` command.
pub trait Detector {
    /// Detect objects in one image file.
    fn predict_path(&self, path: &Path) -> Result<DetectionResult, String>;

    /// Detect objects while requesting optional instance-mask materialization.
    /// Detection-only families ignore `include_masks`; the CLI rejects a mask
    /// request for them before loading weights.
    fn predict_path_with_masks(
        &self,
        path: &Path,
        include_masks: bool,
    ) -> Result<DetectionResult, String> {
        let _ = include_masks;
        self.predict_path(path)
    }

    /// Detect objects with per-call options. Detectors that resize to a fixed
    /// size or have no NMS ignore the fields they do not use; the CLI warns
    /// before reaching this point when the checkpoint cannot honor them.
    fn predict_path_with_options(
        &self,
        path: &Path,
        options: DetectorOptions,
    ) -> Result<DetectionResult, String> {
        let _ = options;
        self.predict_path(path)
    }

    /// Stable family name used in diagnostics.
    fn name(&self) -> &'static str;

    /// Whether this checkpoint emits instance masks.
    fn supports_masks(&self) -> bool {
        false
    }
}

/// Options `mlxcel detect` can pass to a detector.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DetectorOptions {
    /// Longest-side resize target before inference; `None` keeps the native
    /// resolution.
    pub size: Option<usize>,
    /// NMS IoU threshold; `None` keeps the detector default.
    pub iou: Option<f32>,
}

/// Lightweight detector metadata used for CLI validation before runtime setup.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectorInfo {
    pub model_type: String,
    pub default_threshold: f32,
    pub supports_masks: bool,
}

/// Read detector family metadata without loading weights or initializing MLX.
pub fn detector_info(dir: &Path) -> Result<DetectorInfo, String> {
    let config_path = dir.join("config.json");
    let text = read_bounded_metadata(&config_path)?;
    let text = crate::models::sanitize_config_json(&text);
    let value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|error| format!("failed to parse {}: {error}", config_path.display()))?;
    let model_type = value
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            format!(
                "{} does not contain a string model_type",
                config_path.display()
            )
        })?;
    match model_type {
        "rt_detr_v2" => Ok(DetectorInfo {
            model_type: model_type.into(),
            default_threshold: rt_detr_v2::DEFAULT_THRESHOLD,
            supports_masks: false,
        }),
        "pp_doclayout_v3" => Ok(DetectorInfo {
            model_type: model_type.into(),
            default_threshold: pp_doclayout_v3::DEFAULT_THRESHOLD,
            supports_masks: false,
        }),
        "rf-detr" | "rfdetr" => {
            let config = RfDetrConfig::from_json_str(&text)?;
            Ok(DetectorInfo {
                model_type: model_type.into(),
                default_threshold: config.default_threshold(),
                supports_masks: config.supports_masks(),
            })
        }
        "yolo11" => {
            Yolo11Config::from_json_str(&text)?;
            Ok(DetectorInfo {
                model_type: model_type.into(),
                default_threshold: yolo11::DEFAULT_THRESHOLD,
                supports_masks: false,
            })
        }
        other => Err(format!("unsupported detector model_type '{other}'")),
    }
}

/// Load the detector declared by `config.json`'s exact `model_type`.
///
/// `threshold` is unset by default, in which case the family's own default is
/// used (RT-DETRv2 0.3, PP-DocLayoutV3 0.3, RF-DETR 0.5, YOLO11 0.05).
pub fn load_detector(dir: &Path, threshold: Option<f32>) -> Result<Box<dyn Detector>, String> {
    if let Some(explicit) = threshold
        && (!explicit.is_finite() || !(0.0..=1.0).contains(&explicit))
    {
        return Err(format!(
            "detector confidence threshold must be finite and in [0, 1], got {explicit}"
        ));
    }
    let info = detector_info(dir)?;
    let threshold = threshold.unwrap_or(info.default_threshold);
    match info.model_type.as_str() {
        "rt_detr_v2" => RtDetrV2Predictor::from_pretrained(dir, threshold)
            .map(|predictor| Box::new(predictor) as Box<dyn Detector>)
            .map_err(|error| format!("failed to load rt_detr_v2 detector: {error}")),
        "pp_doclayout_v3" => PpDocLayoutV3Predictor::from_pretrained(dir, threshold)
            .map(|predictor| Box::new(predictor) as Box<dyn Detector>)
            .map_err(|error| format!("failed to load pp_doclayout_v3 detector: {error}")),
        "rf-detr" | "rfdetr" => RfDetrPredictor::from_pretrained(dir, threshold)
            .map(|predictor| Box::new(predictor) as Box<dyn Detector>)
            .map_err(|error| format!("failed to load RF-DETR detector: {error}")),
        "yolo11" => Yolo11Predictor::from_pretrained(dir, threshold)
            .map(|predictor| Box::new(predictor) as Box<dyn Detector>)
            .map_err(|error| format!("failed to load YOLO11 detector: {error}")),
        _ => unreachable!("detector_info accepted an unsupported family"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_loader_rejects_invalid_threshold_before_dispatch() {
        for threshold in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 1.1] {
            let error = load_detector(Path::new("missing-detector"), Some(threshold))
                .err()
                .expect("invalid threshold must fail before model dispatch");
            assert!(error.contains("threshold"), "{threshold}: {error}");
        }
    }

    #[test]
    fn detector_metadata_is_bounded_before_json_parsing() {
        let root = std::env::temp_dir().join(format!(
            "mlxcel-detector-metadata-cap-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(
            root.join("config.json"),
            vec![b' '; MAX_DETECTOR_METADATA_BYTES + 1],
        )
        .unwrap();
        let error = detector_info(&root).unwrap_err();
        assert!(error.contains("metadata limit"), "{error}");
        std::fs::remove_dir_all(root).unwrap();
    }
}
