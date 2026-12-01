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

//! Unit tests for the LFM3-Omni processor's span, timestamp and feature rules.

use super::*;
use crate::vision::processors::lfm3_vl::group_seconds as vl_group_seconds;

#[test]
fn wrap_media_wraps_each_placeholder_once() {
    let unwrapped = "see <|image|> and hear <|audio|>, watch <|video|>";
    let wrapped = wrap_media(unwrapped);
    assert_eq!(
        wrapped,
        "see <|vision_start|><|image|><|vision_end|> and hear \
         <|vision_start|><|audio|><|vision_end|>, watch \
         <|vision_start|><|video|><|vision_end|>"
    );
}

#[test]
fn wrap_media_does_not_double_wrap_an_existing_pair() {
    let templated = "look <|vision_start|><|image|><|vision_end|>";
    assert_eq!(wrap_media(templated), templated);

    let mixed = "<|vision_start|><|image|><|vision_end|> then <|audio|>";
    assert_eq!(
        wrap_media(mixed),
        "<|vision_start|><|image|><|vision_end|> then \
         <|vision_start|><|audio|><|vision_end|>"
    );
}

#[test]
fn wrap_media_tokens_matches_the_string_rule() {
    let (start, end, image, video, audio) = (1, 2, 10, 11, 12);
    let media = [image, video, audio];

    // A lone image is wrapped.
    assert_eq!(
        wrap_media_tokens(vec![5, image, 6], start, end, &media),
        vec![5, start, image, end, 6]
    );
    // An already-wrapped triple is left alone.
    assert_eq!(
        wrap_media_tokens(vec![5, start, image, end, 6], start, end, &media),
        vec![5, start, image, end, 6]
    );
    // Two placeholders each get their own pair.
    assert_eq!(
        wrap_media_tokens(vec![image, image], start, end, &media),
        vec![start, image, end, start, image, end]
    );
}

#[test]
fn omni_timestamps_use_the_index_sum_rule() {
    // `[0, 1]` at 2 fps: `(0 + 1) / (2 * 2)`.
    assert_eq!(group_seconds(&[0, 1], 2.0, 2), vec![0.25]);
}

#[test]
fn omni_timestamps_differ_from_lfm3_vl_at_an_x_dot_x5_boundary() {
    // `[1, 2]` at 10 fps is 0.15 s. The index-sum rule computes the exact
    // 0.15 (prints "0.1"); the per-frame rule accumulates float error
    // (0.15000000000000002, prints "0.2").
    let omni = group_seconds(&[1, 2], 10.0, 2);
    let vl = vl_group_seconds(&[1, 2], 10.0, 2);
    assert_eq!(format!("{:.1}", omni[0]), "0.1");
    assert_eq!(format!("{:.1}", vl[0]), "0.2");
}

#[test]
fn omni_timestamps_pad_an_odd_group() {
    // Three frames pad to four by repeating the last index, so the second
    // group is `[2, 2]` and its timestamp is `(2 + 2) / (2 * 2) = 1.0`.
    assert_eq!(group_seconds(&[0, 1, 2], 2.0, 2), vec![0.25, 1.0]);
}

#[test]
fn feature_extractor_accepts_the_published_values() {
    let settings = serde_json::json!({
        "sampling_rate": 16000,
        "n_fft": 400,
        "win_length": 400,
        "hop_length": 160,
        "feature_size": 128,
        "log_floor": -12.0,
        "normalization_offset": 4.0,
        "normalization_divisor": 4.0,
        "encoder_stride": 8,
        "padding_side": "right"
    });
    assert!(validate_feature_extractor(Some(&settings)).is_ok());
    // A missing key takes its expected value, as the reference check does.
    assert!(validate_feature_extractor(Some(&serde_json::json!({}))).is_ok());
    assert!(validate_feature_extractor(None).is_ok());
}

#[test]
fn feature_extractor_rejection_names_every_differing_key() {
    let settings = serde_json::json!({
        "sampling_rate": 8000,
        "n_fft": 400,
        "win_length": 400,
        "hop_length": 160,
        "feature_size": 80,
        "log_floor": -12.0,
        "normalization_offset": 4.0,
        "normalization_divisor": 4.0,
        "encoder_stride": 8,
        "padding_side": "left"
    });
    let error = validate_feature_extractor(Some(&settings)).expect_err("expected a rejection");
    assert!(error.contains("sampling_rate"), "{error}");
    assert!(error.contains("feature_size"), "{error}");
    assert!(error.contains("padding_side"), "{error}");
    assert!(!error.contains("n_fft"), "{error}");
}

#[test]
fn processor_config_reads_the_nested_feature_extractor() {
    let config = serde_json::json!({
        "feature_extractor": {"sampling_rate": 16000},
        "image_processor": {}
    });
    assert!(validate_processor_config(Some(&config)).is_ok());
    let bad = serde_json::json!({"feature_extractor": {"hop_length": 80}});
    assert!(validate_processor_config(Some(&bad)).is_err());
}
