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

//! Unit tests for Gemma 4 Unified mask/token-type derivation.

use crate::models::gemma4::overlay_block_bidirectional;

use super::{
    UnifiedTokenIds, compute_vision_block_ids, derive_mm_token_type_ids, token_type,
    vision_block_ids_array,
};

const IDS: UnifiedTokenIds = UnifiedTokenIds {
    image: 258_880,
    video: 258_884,
    audio: 258_881,
};

#[test]
fn mm_token_type_ids_classifies_each_modality() {
    // text BOI image image EOI text audio video
    let input = vec![1, 255_999, 258_880, 258_880, 258_882, 7, 258_881, 258_884];
    let types = derive_mm_token_type_ids(&input, IDS);
    assert_eq!(
        types,
        vec![
            token_type::TEXT,  // 1
            token_type::TEXT,  // BOI (255999) is not a soft token
            token_type::IMAGE, // 258880
            token_type::IMAGE, // 258880
            token_type::TEXT,  // EOI (258882)
            token_type::TEXT,  // 7
            token_type::AUDIO, // 258881
            token_type::VIDEO, // 258884
        ]
    );
}

#[test]
fn block_ids_image_only_are_bidirectional_intra_block() {
    // Two separate image spans → two distinct block ids; text gets -1.
    // text img img text img img img text
    let input = vec![1, 258_880, 258_880, 5, 258_880, 258_880, 258_880, 9];
    let block = compute_vision_block_ids(&input, IDS, true).expect("vision present, no audio");
    assert_eq!(block, vec![-1, 0, 0, -1, 1, 1, 1, -1]);
}

#[test]
fn block_ids_video_counts_as_vision() {
    // A contiguous video span forms one bidirectional block.
    let input = vec![1, 258_884, 258_884, 258_884, 9];
    let block = compute_vision_block_ids(&input, IDS, true).expect("video present");
    assert_eq!(block, vec![-1, 0, 0, 0, -1]);
}

#[test]
fn block_ids_video_frames_separated_by_eoi_boi_are_distinct() {
    // Two video frames, each framed as BOI video* EOI (the unified video
    // expansion). The EOI/BOI between frames break the vision run, so each
    // frame's video span is its own bidirectional block. Mirrors the per-frame
    // boi/eoi framing produced by `expand_gemma4_unified_video_tokens`.
    // BOI vid vid EOI BOI vid vid EOI
    let input = vec![
        255_999, 258_884, 258_884, 258_882, 255_999, 258_884, 258_884, 258_882,
    ];
    let block = compute_vision_block_ids(&input, IDS, true).expect("video present, no audio");
    assert_eq!(block, vec![-1, 0, 0, -1, -1, 1, 1, -1]);
}

#[test]
fn block_ids_survive_audio_tokens() {
    // image + audio keeps the vision block; audio stays outside all blocks.
    let input = vec![1, 258_880, 258_880, 258_881, 9];
    let block = compute_vision_block_ids(&input, IDS, true).expect("vision block survives audio");
    assert_eq!(block, vec![-1, 0, 0, -1, -1]);
}

#[test]
fn block_ids_none_for_text_only() {
    let input = vec![1, 2, 3, 4, 5];
    assert!(compute_vision_block_ids(&input, IDS, true).is_none());
}

#[test]
fn block_ids_none_on_decode_single_token() {
    // seq_len == 1 (decode) → no overlay.
    let input = vec![258_880];
    assert!(compute_vision_block_ids(&input, IDS, true).is_none());
}

#[test]
fn block_ids_none_when_bidirectional_disabled() {
    // A checkpoint without use_bidirectional_attention == "vision" never builds
    // the overlay even with vision tokens present.
    let input = vec![1, 258_880, 258_880, 9];
    assert!(compute_vision_block_ids(&input, IDS, false).is_none());
}

#[test]
fn block_ids_adjacent_spans_separated_by_eoi_boi_are_distinct() {
    // ...img img EOI BOI img img... — the EOI/BOI between spans break the run
    // so the two image groups get separate block ids.
    let input = vec![258_880, 258_880, 258_882, 255_999, 258_880, 258_880];
    let block = compute_vision_block_ids(&input, IDS, true).unwrap();
    assert_eq!(block, vec![0, 0, -1, -1, 1, 1]);
}

#[test]
fn mask_overlay_with_audio_matches_image_only() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // BOI, image, image, EOI, audio, audio, text
    let input = vec![255_999, 258_880, 258_880, 258_882, 258_881, 258_881, 9];
    let block_ids = compute_vision_block_ids(&input, IDS, true).expect("vision block present");
    let len = block_ids.len() as i32;

    let base = mlxcel_core::utils::create_causal_mask(len, 0);
    let ids = mlxcel_core::from_slice_i32(&block_ids, &[len]);
    let overlaid = overlay_block_bidirectional(&base, &ids);
    mlxcel_core::eval(&overlaid);

    let at = |q: i32, k: i32| -> f32 {
        let scalar = mlxcel_core::slice(&overlaid, &[q, k], &[q + 1, k + 1]);
        mlxcel_core::item_f32(&scalar)
    };
    let blocked = |v: f32| v.is_infinite() && v < 0.0;

    assert_eq!(
        at(1, 2),
        0.0,
        "image token attends forward within its block"
    );
    assert!(
        blocked(at(4, 5)),
        "audio token keeps the causal mask to later audio tokens",
    );
}

#[test]
fn vision_block_ids_array_matches_the_host_derivation() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // text img img text video text (video is one contiguous block)
    let ids = vec![1, 258_880, 258_880, 5, 258_884, 9];
    let host = compute_vision_block_ids(&ids, IDS, true).expect("vision present");
    let tensor = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
    let array = vision_block_ids_array(&tensor, IDS.image, IDS.video, true)
        .expect("vision present on the tensor path");
    mlxcel_core::eval(&array);
    let got: Vec<i32> = (0..ids.len() as i32)
        .map(|i| {
            let scalar = mlxcel_core::slice(&array, &[i], &[i + 1]);
            mlxcel_core::item_i32(&scalar)
        })
        .collect();
    assert_eq!(got, host);
    assert_eq!(got, vec![-1, 0, 0, -1, 1, -1]);
}

#[test]
fn vision_block_ids_array_declines_when_the_overlay_is_off_or_text_only() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let ids = vec![1, 258_880, 258_880, 5];
    let tensor = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
    assert!(
        vision_block_ids_array(&tensor, IDS.image, IDS.video, false).is_none(),
        "a checkpoint without use_bidirectional_attention == \"vision\" never builds block ids"
    );
    let text_only = mlxcel_core::from_slice_i32(&[1, 2, 3], &[1, 3]);
    assert!(vision_block_ids_array(&text_only, IDS.image, IDS.video, true).is_none());
    let single = mlxcel_core::from_slice_i32(&[258_880], &[1, 1]);
    assert!(
        vision_block_ids_array(&single, IDS.image, IDS.video, true).is_none(),
        "decode (seq_len == 1) never builds block ids"
    );
}
