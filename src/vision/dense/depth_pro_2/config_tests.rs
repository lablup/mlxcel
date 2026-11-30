// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

use serde_json::json;

use super::*;

fn config(value: Value) -> DepthPro2Config {
    serde_json::from_value(value).unwrap()
}

fn error(value: Value) -> String {
    config(value).validate().unwrap_err().to_string()
}

fn options(value: Value) -> Result<PredictOptions> {
    PredictOptions::parse(value.as_object().unwrap())
}

#[test]
fn published_configs_parse_and_select_their_presets() {
    // `config.json` of the four nativ-community conversions and the
    // PyTorch-layout apple/DepthPro2-S, which has no `model_type`.
    let cases = [
        (
            json!({"backbone_preset": "vit_small_patch16_dinov3", "cross_frame_blocks": [5, 7, 9, 11],
                   "dim_decoder": 64, "dims_reassemble": [48, 96, 192, 384], "fov": true,
                   "model_type": "depth_pro_2", "reassembled_blocks": [2, 5, 8, 11]}),
            (384, 12, 6, false),
            true,
        ),
        (
            json!({"backbone_preset": "vit_base_patch16_dinov3", "cross_frame_blocks": [5, 7, 9, 11],
                   "dim_decoder": 128, "dims_reassemble": [96, 192, 384, 768], "fov": true,
                   "model_type": "depth_pro_2", "reassembled_blocks": [2, 5, 8, 11]}),
            (768, 12, 12, false),
            true,
        ),
        (
            json!({"backbone_preset": "vit_large_patch16_dinov3.lvd1689m",
                   "cross_frame_blocks": [9, 11, 13, 15, 17, 19, 21, 23], "dim_decoder": 256,
                   "dims_reassemble": [256, 512, 1024, 1024], "fov": true,
                   "model_type": "depth_pro_2", "reassembled_blocks": [5, 11, 17, 23]}),
            (1024, 24, 16, false),
            true,
        ),
        (
            json!({"backbone_preset": "vit_huge_plus_patch16_dinov3",
                   "cross_frame_blocks": [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31],
                   "dim_decoder": 256, "dims_reassemble": [256, 512, 1024, 1024], "fov": true,
                   "model_type": "depth_pro_2", "reassembled_blocks": [7, 15, 23, 31]}),
            (1280, 32, 20, true),
            true,
        ),
        (
            json!({"backbone_preset": "vit_small_patch16_dinov3", "cross_frame_blocks": [5, 7, 9, 11],
                   "dim_decoder": 64, "dims_reassemble": [48, 96, 192, 384], "fov": false,
                   "reassembled_blocks": [2, 5, 8, 11]}),
            (384, 12, 6, false),
            false,
        ),
    ];
    for (value, (dim, depth, heads, gated), fov) in cases {
        let config = config(value);
        let backbone = config.validate().unwrap();
        assert_eq!(
            backbone,
            Backbone {
                dim,
                depth,
                heads,
                gated
            }
        );
        assert_eq!(backbone.head_dim(), 64);
        assert_eq!(config.fov, fov);
        assert_eq!(config.model_type, "depth_pro_2");
    }
}

#[test]
fn defaults_are_upstream_model_config_defaults() {
    let config = config(json!({}));
    assert_eq!(config.backbone_preset, "vit_small_patch16_dinov3");
    assert_eq!(config.reassembled_blocks, [2, 5, 8, 11]);
    assert_eq!(config.cross_frame_blocks, [5, 7, 9, 11]);
    assert_eq!(config.dims_reassemble, [48, 96, 192, 384]);
    assert_eq!(config.dim_decoder, 64);
    assert!(!config.fov);
    config.validate().unwrap();
}

#[test]
fn every_validation_error_uses_upstream_message() {
    assert_eq!(
        error(json!({"backbone_preset": "vit_giant"})),
        "Unknown Depth Pro 2 backbone: vit_giant"
    );
    let taps = "Depth Pro 2 requires four ordered feature taps within the backbone";
    for bad in [
        json!([2, 5, 8]),
        json!([2, 5, 8, 11, 11]),
        json!([5, 2, 8, 11]),
        json!([2, 5, 5, 11]),
        json!([2, 5, 8, 12]),
    ] {
        assert_eq!(error(json!({"reassembled_blocks": bad})), taps, "{bad}");
    }
    assert_eq!(
        error(json!({"cross_frame_blocks": [5, 12]})),
        "Depth Pro 2 cross-frame blocks must be within the backbone"
    );
    let widths = "Depth Pro 2 requires four positive feature widths";
    assert_eq!(error(json!({"dims_reassemble": [48, 96, 192]})), widths);
    assert_eq!(error(json!({"dims_reassemble": [48, 0, 192, 384]})), widths);
    for width in [0, 1] {
        assert_eq!(
            error(json!({"dim_decoder": width})),
            "Depth Pro 2 decoder width must be at least 2"
        );
    }
    // Negative block indices cannot even be represented.
    assert!(
        serde_json::from_value::<DepthPro2Config>(json!({"cross_frame_blocks": [-1]})).is_err()
    );
}

#[test]
fn validation_accepts_its_boundaries() {
    // First block as a tap, the last block as a tap, no cross-frame blocks,
    // and the smallest decoder width.
    config(
        json!({"reassembled_blocks": [0, 1, 2, 11], "cross_frame_blocks": [], "dim_decoder": 2}),
    )
    .validate()
    .unwrap();
    config(json!({"backbone_preset": "vit_huge_plus_patch16_dinov3",
                  "reassembled_blocks": [0, 1, 30, 31], "cross_frame_blocks": [0, 31]}))
    .validate()
    .unwrap();
}

#[test]
fn options_default_to_upstream_video_settings() {
    let parsed = options(json!({"task": "depth"})).unwrap();
    assert_eq!(
        parsed,
        PredictOptions {
            f_px: None,
            window: 16,
            overlap: 4,
            mode: StreamMode::Buffered,
            focal_checkpoint: None,
        }
    );
}

#[test]
fn options_accept_their_boundaries() {
    let parsed = options(json!({"f_px": 1200, "window": 1, "overlap": 0})).unwrap();
    assert_eq!(
        (parsed.f_px, parsed.window, parsed.overlap),
        (Some(1200.0), 1, 0)
    );
    let parsed = options(json!({"window": 4, "overlap": 3, "f_px": 1e-3})).unwrap();
    assert_eq!((parsed.window, parsed.overlap), (4, 3));
    // Unbuffered streaming has no overlap; upstream ignores the argument.
    let parsed = options(json!({"mode": "unbuffered", "window": 2, "overlap": 9})).unwrap();
    assert_eq!((parsed.mode, parsed.overlap), (StreamMode::Unbuffered, 0));
    let parsed = options(json!({"focal_checkpoint": "/models/DepthPro2-focal"})).unwrap();
    assert_eq!(
        parsed.focal_checkpoint.as_deref(),
        Some(std::path::Path::new("/models/DepthPro2-focal"))
    );
}

#[test]
fn invalid_options_name_their_key() {
    for (value, key) in [
        (json!({"f_px": 0}), "`f_px`"),
        (json!({"f_px": -5.0}), "`f_px`"),
        (json!({"f_px": 1e39}), "`f_px`"),
        (json!({"f_px": "1200"}), "`f_px`"),
        (json!({"window": 0}), "`window`"),
        (json!({"window": -1}), "`window`"),
        (json!({"window": 4.5}), "`window`"),
        (json!({"overlap": 16}), "`overlap`"),
        (json!({"window": 4, "overlap": 4}), "`overlap`"),
        (json!({"overlap": -1}), "`overlap`"),
        (json!({"mode": "live"}), "`mode`"),
        (json!({"focal_checkpoint": 3}), "`focal_checkpoint`"),
        (json!({"focal_checkpoint": ""}), "`focal_checkpoint`"),
        (json!({"windows": 4}), "`windows`"),
    ] {
        let message = options(value.clone()).unwrap_err().to_string();
        assert!(message.contains(key), "{value}: {message}");
    }
    let message = options(json!({"task": "normal"})).unwrap_err().to_string();
    assert!(message.contains("depth"), "{message}");
    // A window below the default overlap names the default it collides with.
    let message = options(json!({"window": 2})).unwrap_err().to_string();
    assert!(
        message.contains("`overlap` (4)") && message.contains("`window` (2)"),
        "{message}"
    );
    assert!(message.contains("default to 4 and 16"), "{message}");
}
