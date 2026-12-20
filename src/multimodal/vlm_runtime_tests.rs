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

use super::{
    InklingAudioPromptLayout, InklingAudioTokenIds, InklingPromptTokenIds,
    InklingVideoPromptLayout, QwenMediaOrdinal, QwenVideoTimestamps, QwenVisualGrid,
    QwenVisualKind, VlmPreparationSummary, expand_gemma3n_audio_tokens,
    expand_gemma4_audio_tokens_for_server, expand_gemma4_unified_video_tokens,
    expand_gemma4_video_tokens, expand_inkling_audio_prompt,
    expand_nemotron_h_nano_omni_audio_tokens_for_server, format_molmo_v1_prompt_for_processor,
    insert_inkling_video_prompt, prepared_embedding_refs, qwen_media_order_from_prompt,
    qwen_request_cache_key, qwen_video_group_prefixes, resolve_per_image_keys,
    shift_molmo_v1_image_input_idx_for_bos, should_prepare_vlm_embeddings, split_jina_vlm_prompt,
};
use crate::vlm_prompt::{ImageTokenBlockInfo, apply_image_token_blocks};

#[test]
fn inkling_plain_cli_video_prompt_orders_stills_timestamps_then_question() {
    const IMAGE: i32 = 200_054;
    let mut prompt = vec![1, 7, 8, 9];
    insert_inkling_video_prompt(
        &mut prompt,
        IMAGE,
        1,
        &[vec![0.0, 1.5]],
        InklingVideoPromptLayout::Plain,
        |text, add_special| {
            assert!(!add_special);
            let token = match text {
                "Here is a video as a sequence of frames in chronological order.\n" => 101,
                "frame at t=0.0s:\n" => 102,
                "frame at t=1.5s:\n" => 103,
                other => panic!("unexpected Inkling prompt part {other:?}"),
            };
            Ok(vec![token])
        },
    )
    .unwrap();
    assert_eq!(prompt, vec![1, IMAGE, 101, 102, IMAGE, 103, IMAGE, 7, 8, 9]);
}

#[test]
fn inkling_server_video_parts_stay_inside_current_user_turn_with_history() {
    const USER: i32 = 10;
    const TEXT: i32 = 11;
    const IMAGE_PART: i32 = 12;
    const END: i32 = 13;
    const MODEL: i32 = 14;
    const SYSTEM: i32 = 15;
    const IMAGE: i32 = 200_054;
    let ids = InklingPromptTokenIds {
        message_user: USER,
        content_text: TEXT,
        content_image: IMAGE_PART,
        end_message: END,
    };
    let mut prompt = vec![
        1, SYSTEM, TEXT, 50, END, USER, TEXT, 60, END, MODEL, TEXT, 70, END, USER, IMAGE_PART,
        IMAGE, END, USER, TEXT, 80, END, MODEL, 99,
    ];
    insert_inkling_video_prompt(
        &mut prompt,
        IMAGE,
        1,
        &[vec![0.0], vec![0.0, 1.5]],
        InklingVideoPromptLayout::Structured(ids),
        |text, add_special| {
            assert!(!add_special);
            let token = match text {
                "Here is a video as a sequence of frames in chronological order." => 101,
                "frame at t=0.0s:" => 102,
                "frame at t=1.5s:" => 103,
                other => panic!("unexpected Inkling prompt part {other:?}"),
            };
            Ok(vec![token])
        },
    )
    .unwrap();
    let current_question = prompt
        .windows(4)
        .position(|window| window == [USER, TEXT, 80, END])
        .unwrap();
    let first_video_intro = prompt
        .windows(4)
        .position(|window| window == [USER, TEXT, 101, END])
        .unwrap();
    let history_answer = prompt
        .windows(4)
        .position(|window| window == [MODEL, TEXT, 70, END])
        .unwrap();
    assert!(history_answer < first_video_intro);
    assert!(first_video_intro < current_question);
    assert_eq!(prompt.last(), Some(&99));
    assert_eq!(prompt.iter().filter(|&&token| token == IMAGE).count(), 4);
    assert_eq!(prompt.iter().filter(|&&token| token == 101).count(), 2);
}

#[test]
fn inkling_video_prompt_rejects_untrusted_placeholder_cardinality() {
    const IMAGE: i32 = 200_054;
    let ids = InklingPromptTokenIds {
        message_user: 10,
        content_text: 11,
        content_image: 12,
        end_message: 13,
    };
    let mut prompt = vec![1, 10, 12, IMAGE, 13, 10, 12, IMAGE, 13, 10, 11, 9, 13];
    let error = insert_inkling_video_prompt(
        &mut prompt,
        IMAGE,
        1,
        &[vec![0.0]],
        InklingVideoPromptLayout::Structured(ids),
        |_, _| Ok(vec![]),
    )
    .unwrap_err();
    assert!(error.to_string().contains("2 image placeholder(s)"));
}

#[test]
fn inkling_audio_wrappers_stay_in_current_user_turn_with_history() {
    const USER: i32 = 10;
    const TEXT: i32 = 11;
    const IMAGE_PART: i32 = 12;
    const END: i32 = 13;
    const MODEL: i32 = 14;
    const AUDIO: i32 = 200_053;
    let ids = InklingPromptTokenIds {
        message_user: USER,
        content_text: TEXT,
        content_image: IMAGE_PART,
        end_message: END,
    };
    let mut prompt = vec![
        1, USER, TEXT, 60, END, MODEL, TEXT, 70, END, USER, IMAGE_PART, 200_054, END, USER, TEXT,
        80, END, MODEL, 99,
    ];
    let frames = expand_inkling_audio_prompt(
        &mut prompt,
        AUDIO,
        InklingAudioTokenIds {
            audio_bos: 20,
            audio_end: 21,
        },
        &[2, 1],
        InklingAudioPromptLayout::Structured(ids),
    )
    .unwrap();
    assert_eq!(frames, 3);
    assert_eq!(
        prompt,
        vec![
            1, USER, TEXT, 60, END, MODEL, TEXT, 70, END, USER, IMAGE_PART, 200_054, END, USER,
            TEXT, 80, 20, AUDIO, AUDIO, 21, 20, AUDIO, 21, END, MODEL, 99,
        ]
    );
}

#[test]
fn inkling_audio_expands_template_placeholders_without_reordering_parts() {
    const AUDIO: i32 = 200_053;
    let ids = InklingPromptTokenIds {
        message_user: 10,
        content_text: 11,
        content_image: 12,
        end_message: 13,
    };
    let mut prompt = vec![1, 10, 11, 50, 20, AUDIO, 21, 13, 14, 99];
    expand_inkling_audio_prompt(
        &mut prompt,
        AUDIO,
        InklingAudioTokenIds {
            audio_bos: 20,
            audio_end: 21,
        },
        &[3],
        InklingAudioPromptLayout::Structured(ids),
    )
    .unwrap();
    assert_eq!(
        prompt,
        vec![1, 10, 11, 50, 20, AUDIO, AUDIO, AUDIO, 21, 13, 14, 99]
    );
}

#[test]
fn inkling_ordered_audio_never_synthesizes_a_missing_placeholder() {
    let mut prompt = vec![1, 10, 11, 50, 13, 14, 99];
    let error = expand_inkling_audio_prompt(
        &mut prompt,
        200_053,
        InklingAudioTokenIds {
            audio_bos: 20,
            audio_end: 21,
        },
        &[3],
        InklingAudioPromptLayout::Ordered,
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("lost its required audio placeholders")
    );
    assert_eq!(prompt, vec![1, 10, 11, 50, 13, 14, 99]);
}

#[test]
fn gemma3n_audio_expands_multiple_placeholders_in_order() {
    const AUDIO: i32 = 262_273;
    let mut prompt = vec![10, AUDIO, 20, AUDIO, 106];
    expand_gemma3n_audio_tokens(
        &mut prompt,
        AUDIO,
        256_000,
        262_272,
        2,
        3,
        &[108],
        Some(106),
    )
    .unwrap();
    assert_eq!(
        prompt,
        vec![
            10, 108, 256_000, AUDIO, AUDIO, AUDIO, 262_272, 108, 20, 108, 256_000, AUDIO, AUDIO,
            AUDIO, 262_272, 108, 106,
        ]
    );
}

#[test]
fn gemma3n_audio_inserts_all_clips_inside_user_turn() {
    const AUDIO: i32 = 262_273;
    let mut prompt = vec![1, 2, 106, 3];
    expand_gemma3n_audio_tokens(&mut prompt, AUDIO, 256_000, 262_272, 2, 2, &[], Some(106))
        .unwrap();
    assert_eq!(
        prompt,
        vec![
            1, 2, 256_000, AUDIO, AUDIO, 262_272, 256_000, AUDIO, AUDIO, 262_272, 106, 3,
        ]
    );
}

#[test]
fn gemma3n_audio_rejects_placeholder_clip_mismatch() {
    let mut prompt = vec![1, 262_273, 2];
    let error =
        expand_gemma3n_audio_tokens(&mut prompt, 262_273, 256_000, 262_272, 2, 188, &[], None)
            .unwrap_err();
    assert!(error.to_string().contains("placeholder mismatch"));
}

#[test]
fn gemma3n_mixed_media_preserves_image_then_audio_order() {
    const IMAGE: i32 = 262_145;
    const AUDIO: i32 = 262_273;
    let mut prompt = vec![2, IMAGE, 9, AUDIO, 106];
    apply_image_token_blocks(
        &mut prompt,
        ImageTokenBlockInfo {
            use_boi_eoi: true,
            image_token_id: IMAGE,
            mm_tokens_per_image: 2,
            boi_token_id: 255_999,
            eoi_token_id: 262_144,
            has_bos: true,
            separator_token_id: None,
            suffix_tokens: Vec::new(),
            block_prefix_tokens: Vec::new(),
            block_suffix_tokens: Vec::new(),
        },
        1,
    )
    .unwrap();
    expand_gemma3n_audio_tokens(
        &mut prompt,
        AUDIO,
        256_000,
        262_272,
        1,
        2,
        &[108],
        Some(106),
    )
    .unwrap();
    assert_eq!(
        prompt,
        vec![
            2, 255_999, IMAGE, IMAGE, 262_144, 9, 108, 256_000, AUDIO, AUDIO, 262_272, 108, 106,
        ]
    );
}
use crate::vision::merge::InputEmbeddings;
use crate::vlm_prompt::{ImageTokenBlockAction, ImageTokenBlockStats};
use mlxcel_core::{self, UniquePtr, dtype};

#[test]
fn should_prepare_vlm_embeddings_rejects_non_vlm_image_requests() {
    let err = should_prepare_vlm_embeddings(1, false)
        .unwrap_err()
        .to_string();
    assert!(err.contains("Images provided but model is not a vision-language model"));
}

#[test]
fn should_prepare_vlm_embeddings_accepts_vlm_image_requests() {
    assert!(should_prepare_vlm_embeddings(2, true).unwrap());
    assert!(!should_prepare_vlm_embeddings(0, true).unwrap());
}

#[test]
fn image_block_summary_preserves_stats_shape() {
    let summary = VlmPreparationSummary::ImageBlocks(ImageTokenBlockStats {
        action: ImageTokenBlockAction::Inserted { image_blocks: 2 },
        tokens_per_image: 256,
    });

    assert_eq!(
        summary,
        VlmPreparationSummary::ImageBlocks(ImageTokenBlockStats {
            action: ImageTokenBlockAction::Inserted { image_blocks: 2 },
            tokens_per_image: 256,
        })
    );
}

#[test]
fn qwen_media_order_from_prompt_preserves_rendered_mixed_order() {
    const IMAGE: i32 = 151_655;
    const VIDEO: i32 = 151_656;
    let prompt = vec![1, VIDEO, 2, IMAGE, IMAGE, 3, VIDEO, VIDEO, 4];

    let order = qwen_media_order_from_prompt(&prompt, IMAGE, VIDEO, 1, 2).unwrap();

    assert_eq!(
        order,
        vec![
            QwenMediaOrdinal::Video(0),
            QwenMediaOrdinal::Image(0),
            QwenMediaOrdinal::Video(1),
        ]
    );
}

#[test]
fn qwen_media_order_from_prompt_rejects_missing_video_placeholder() {
    const IMAGE: i32 = 151_655;
    const VIDEO: i32 = 151_656;
    let prompt = vec![1, IMAGE, 2];

    let err = qwen_media_order_from_prompt(&prompt, IMAGE, VIDEO, 1, 1).unwrap_err();

    assert!(err.to_string().contains("prompt/media mismatch"));
}

/// Mixed request: one image followed by one two-group video.
fn mixed_image_then_video() -> (Vec<QwenMediaOrdinal>, Vec<QwenVisualGrid>) {
    (
        vec![QwenMediaOrdinal::Image(0), QwenMediaOrdinal::Video(0)],
        vec![
            QwenVisualGrid {
                kind: QwenVisualKind::Image,
                grid_thw: (1, 4, 4),
            },
            QwenVisualGrid {
                kind: QwenVisualKind::Video,
                grid_thw: (2, 4, 4),
            },
        ],
    )
}

/// Encoder that maps each marker to its byte values, so the tests can see
/// exactly which text reached the tokenizer.
fn byte_encoder(text: &str) -> anyhow::Result<Vec<i32>> {
    Ok(text.bytes().map(i32::from).collect())
}

#[test]
fn qwen_video_group_prefixes_encode_one_marker_per_group() {
    let (order, grids) = mixed_image_then_video();
    let seconds = vec![vec![0.26_f64, 1.5]];
    let timing = QwenVideoTimestamps {
        group_seconds: &seconds,
        encode_text: &byte_encoder,
    };

    let prefixes = qwen_video_group_prefixes(true, &order, &grids, 1, Some(&timing))
        .unwrap()
        .expect("a timestamp family with a video renders markers");

    assert_eq!(prefixes.len(), 1);
    assert_eq!(prefixes[0].len(), 2);
    assert_eq!(
        prefixes[0][0],
        byte_encoder("<0.3 seconds>").unwrap(),
        "markers use one decimal place"
    );
    assert_eq!(prefixes[0][1], byte_encoder("<1.5 seconds>").unwrap());
}

#[test]
fn qwen_video_group_prefixes_keep_flat_layout_for_non_timestamp_families() {
    let (order, grids) = mixed_image_then_video();
    // Timing is supplied but a family without timestamps must ignore it, and
    // must not even require it.
    let seconds = vec![vec![0.0_f64, 1.0]];
    let timing = QwenVideoTimestamps {
        group_seconds: &seconds,
        encode_text: &byte_encoder,
    };

    assert!(
        qwen_video_group_prefixes(false, &order, &grids, 1, Some(&timing))
            .unwrap()
            .is_none()
    );
    assert!(
        qwen_video_group_prefixes(false, &order, &grids, 1, None)
            .unwrap()
            .is_none()
    );
}

#[test]
fn qwen_video_group_prefixes_ignore_image_only_requests() {
    let order = vec![QwenMediaOrdinal::Image(0)];
    let grids = vec![QwenVisualGrid {
        kind: QwenVisualKind::Image,
        grid_thw: (1, 4, 4),
    }];

    assert!(
        qwen_video_group_prefixes(true, &order, &grids, 0, None)
            .unwrap()
            .is_none()
    );
}

#[test]
fn qwen_video_group_prefixes_reject_missing_timing_for_timestamp_family() {
    let (order, grids) = mixed_image_then_video();

    let err = qwen_video_group_prefixes(true, &order, &grids, 1, None).unwrap_err();

    assert!(err.to_string().contains("no video timing was provided"));
}

#[test]
fn qwen_video_group_prefixes_reject_video_count_mismatch() {
    let (order, grids) = mixed_image_then_video();
    let seconds = vec![vec![0.0_f64, 1.0], vec![0.0_f64, 1.0]];
    let timing = QwenVideoTimestamps {
        group_seconds: &seconds,
        encode_text: &byte_encoder,
    };

    let err = qwen_video_group_prefixes(true, &order, &grids, 1, Some(&timing)).unwrap_err();

    assert!(
        err.to_string()
            .contains("covers 2 video(s), but request has 1")
    );
}

#[test]
fn qwen_video_group_prefixes_reject_group_count_mismatch() {
    let (order, grids) = mixed_image_then_video();
    // The processor derived two temporal groups, but timing has three.
    let seconds = vec![vec![0.0_f64, 1.0, 2.0]];
    let timing = QwenVideoTimestamps {
        group_seconds: &seconds,
        encode_text: &byte_encoder,
    };

    let err = qwen_video_group_prefixes(true, &order, &grids, 1, Some(&timing)).unwrap_err();

    assert!(
        err.to_string()
            .contains("has 2 temporal group(s), but 3 timestamp(s)")
    );
}

#[test]
fn qwen_video_group_prefixes_propagate_tokenizer_errors() {
    let (order, grids) = mixed_image_then_video();
    let seconds = vec![vec![0.0_f64, 1.0]];
    let failing = |_: &str| -> anyhow::Result<Vec<i32>> { anyhow::bail!("tokenizer exploded") };
    let timing = QwenVideoTimestamps {
        group_seconds: &seconds,
        encode_text: &failing,
    };

    let err = qwen_video_group_prefixes(true, &order, &grids, 1, Some(&timing)).unwrap_err();

    assert!(err.to_string().contains("tokenizer exploded"));
}

#[test]
fn prepared_embedding_refs_requires_input_embeddings() {
    let embeddings = InputEmbeddings {
        inputs_embeds: UniquePtr::null(),
        attention_mask_4d: None,
    };

    let err = match prepared_embedding_refs(&embeddings) {
        Ok(_) => panic!("expected missing input embeddings to fail"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("missing input embeddings"));
}

#[test]
fn prepared_embedding_refs_rejects_null_attention_masks() {
    let embeddings = InputEmbeddings {
        inputs_embeds: mlxcel_core::ones(&[1, 2], dtype::FLOAT32),
        attention_mask_4d: Some(UniquePtr::null()),
    };

    let err = match prepared_embedding_refs(&embeddings) {
        Ok(_) => panic!("expected null attention mask to fail"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("null 4D attention mask"));
}

#[test]
fn molmo_v1_prompt_matches_model_processor_role_format() {
    assert_eq!(
        format_molmo_v1_prompt_for_processor("What is in this image?"),
        " User: What is in this image? Assistant:"
    );
}

#[test]
fn molmo_v1_prompt_does_not_double_wrap_chat_template_output() {
    assert_eq!(
        format_molmo_v1_prompt_for_processor("User: What is in this image? Assistant:"),
        " User: What is in this image? Assistant:"
    );
}

#[test]
fn molmo_v1_prompt_strips_image_placeholder() {
    assert_eq!(
        format_molmo_v1_prompt_for_processor("<|image|> What is in this image?"),
        " User: What is in this image? Assistant:"
    );
}

#[test]
fn molmo_v1_image_input_idx_shifts_only_valid_positions_for_bos() {
    assert_eq!(
        shift_molmo_v1_image_input_idx_for_bos(&[-100, -1, 0, 12, 313]),
        vec![-100, -1, 1, 13, 314]
    );
}

// -- Gemma 4 video token expansion ----------------------

#[test]
fn expand_gemma4_video_tokens_replaces_explicit_placeholder() {
    // BOS + video_token + suffix
    let mut prompt = vec![1, 100, 7];
    let frames = vec![vec![3, 3]]; // one video, two frames, 3 soft tokens each
    expand_gemma4_video_tokens(&mut prompt, 100, 200, 201, 202, &frames).unwrap();
    // Expected:
    //   BOS=1
    //   <boi>=201, image=200,200,200, <eoi>=202   (frame 1)
    //   <boi>=201, image=200,200,200, <eoi>=202   (frame 2)
    //   suffix=7
    assert_eq!(
        prompt,
        vec![1, 201, 200, 200, 200, 202, 201, 200, 200, 200, 202, 7]
    );
}

#[test]
fn expand_gemma4_video_tokens_inserts_after_bos_when_no_placeholder() {
    let mut prompt = vec![1, 7, 8];
    let frames = vec![vec![2]]; // one video, one frame, 2 soft tokens
    expand_gemma4_video_tokens(&mut prompt, 100, 200, 201, 202, &frames).unwrap();
    // BOS=1, <boi>=201, image=200,200, <eoi>=202, suffix=7,8
    assert_eq!(prompt, vec![1, 201, 200, 200, 202, 7, 8]);
}

#[test]
fn expand_gemma4_video_tokens_handles_multiple_videos() {
    let mut prompt = vec![1, 100, 100, 7];
    // Two videos: 1 frame x 2 tokens, 2 frames x 1 token each.
    let frames = vec![vec![2], vec![1, 1]];
    expand_gemma4_video_tokens(&mut prompt, 100, 200, 201, 202, &frames).unwrap();
    assert_eq!(
        prompt,
        vec![
            1, // BOS
            201, 200, 200, 202, // video 1 frame 1
            201, 200, 202, // video 2 frame 1
            201, 200, 202, // video 2 frame 2
            7,
        ]
    );
}

#[test]
fn expand_gemma4_video_tokens_errors_on_count_mismatch() {
    let mut prompt = vec![1, 100, 100, 7];
    let frames = vec![vec![2]]; // only one video for two placeholders
    let err = expand_gemma4_video_tokens(&mut prompt, 100, 200, 201, 202, &frames).unwrap_err();
    assert!(err.to_string().contains("video placeholder"));
}

#[test]
fn expand_gemma4_video_tokens_no_op_when_videos_empty() {
    let mut prompt = vec![1, 7, 8];
    let original = prompt.clone();
    expand_gemma4_video_tokens(&mut prompt, 100, 200, 201, 202, &[]).unwrap();
    assert_eq!(prompt, original);
}

// ── Gemma 4 Unified video token expansion (issue #164) ────────────────────────
// Per-frame soft tokens are the VIDEO token id (not the image token id), framed
// BOI video* EOI per frame. video_token_id = 100, boi = 201, eoi = 202.

#[test]
fn expand_gemma4_unified_video_tokens_splices_after_bos_when_no_placeholder() {
    // CLI path: no <|video|> placeholder in the prompt, two frames of 2 soft
    // tokens each spliced after BOS.
    let mut prompt = vec![1, 7, 8];
    let frames = vec![vec![2, 2]]; // one video, two frames
    expand_gemma4_unified_video_tokens(&mut prompt, 100, 201, 202, &frames).unwrap();
    assert_eq!(
        prompt,
        vec![
            1, // BOS
            201, 100, 100, 202, // frame 1: BOI video video EOI
            201, 100, 100, 202, // frame 2: BOI video video EOI
            7, 8,
        ]
    );
}

#[test]
fn expand_gemma4_unified_video_tokens_replaces_placeholder() {
    // Server/chat-template path: a single <|video|> (video_token_id=100)
    // placeholder is replaced by its video's per-frame runs. The replacement
    // scan does not re-expand the video tokens it just inserted.
    let mut prompt = vec![1, 100, 7];
    let frames = vec![vec![3]]; // one video, one frame of 3 soft tokens
    expand_gemma4_unified_video_tokens(&mut prompt, 100, 201, 202, &frames).unwrap();
    assert_eq!(prompt, vec![1, 201, 100, 100, 100, 202, 7]);
}

#[test]
fn expand_gemma4_unified_video_tokens_errors_on_count_mismatch() {
    let mut prompt = vec![1, 100, 100, 7]; // two placeholders
    let frames = vec![vec![2]]; // only one video
    let err = expand_gemma4_unified_video_tokens(&mut prompt, 100, 201, 202, &frames).unwrap_err();
    assert!(err.to_string().contains("video placeholder"));
}

#[test]
fn expand_gemma4_unified_video_tokens_no_op_when_videos_empty() {
    let mut prompt = vec![1, 7, 8];
    let original = prompt.clone();
    expand_gemma4_unified_video_tokens(&mut prompt, 100, 201, 202, &[]).unwrap();
    assert_eq!(prompt, original);
}

// Audio token ids used across the audio-placement tests below.
const AUDIO: i32 = 50; // audio_token_id
const BOA: i32 = 51; // boa_token_id
const EOA: i32 = 52; // eoa_token_id
const EOT: i32 = 106; // <end_of_turn>
const SOT: i32 = 105; // <start_of_turn>

#[test]
fn server_audio_wraps_rendered_placeholder_in_place() {
    // A rendered `<|audio|>` (AUDIO) already sits in the user turn: wrap the
    // first occurrence as BOA + AUDIO*N + EOA in place, leaving the turn
    // structure intact.
    // [BOS, <sot>, user_text, AUDIO, <eot>, <sot>, model]
    let mut prompt = vec![2, SOT, 7, AUDIO, EOT, SOT, 8];
    expand_gemma4_audio_tokens_for_server(&mut prompt, AUDIO, BOA, EOA, 3, Some(EOT));
    assert_eq!(
        prompt,
        vec![2, SOT, 7, BOA, AUDIO, AUDIO, AUDIO, EOA, EOT, SOT, 8]
    );
}

#[test]
fn server_audio_inserts_inside_last_user_turn() {
    // Text-only server render: no AUDIO placeholder. The block must land
    // before the user turn's closing `<end_of_turn>` so it stays in the user
    // turn, not the model turn (issue #437).
    // [BOS, <sot>, user, text, <eot>, <sot>, model]
    let mut prompt = vec![2, SOT, 11, 7, EOT, SOT, 8];
    expand_gemma4_audio_tokens_for_server(&mut prompt, AUDIO, BOA, EOA, 3, Some(EOT));
    // Block spliced before the EOT at index 4, i.e. after the user text.
    assert_eq!(
        prompt,
        vec![2, SOT, 11, 7, BOA, AUDIO, AUDIO, AUDIO, EOA, EOT, SOT, 8]
    );
    // The audio block precedes the (only) `<end_of_turn>`, never the trailing
    // `<start_of_turn>model` generation prompt.
    let eot_pos = prompt.iter().position(|&t| t == EOT).unwrap();
    let eoa_pos = prompt.iter().position(|&t| t == EOA).unwrap();
    assert!(eoa_pos < eot_pos);
}

#[test]
fn server_audio_targets_the_last_user_turn_in_multi_turn() {
    // Multi-turn prompt: user / model / user, then the generation prompt. The
    // block must go before the LAST `<end_of_turn>` (closing the latest user
    // turn), not an earlier one.
    // idx: 0   1    2   3    4    5   6    7    8   9    10   11
    //     [BOS,<sot>,u1, EOT,<sot>,m1, EOT,<sot>,u2, EOT,<sot>,model]
    let mut prompt = vec![2, SOT, 21, EOT, SOT, 31, EOT, SOT, 22, EOT, SOT, 8];
    expand_gemma4_audio_tokens_for_server(&mut prompt, AUDIO, BOA, EOA, 2, Some(EOT));
    assert_eq!(
        prompt,
        vec![
            2, SOT, 21, EOT, SOT, 31, EOT, SOT, 22, BOA, AUDIO, AUDIO, EOA, EOT, SOT, 8
        ]
    );
    // The first two `<end_of_turn>` markers stay adjacent to their turn text;
    // only the final user turn gains the audio block.
    assert_eq!(prompt[3], EOT);
    assert_eq!(prompt[6], EOT);
}

#[test]
fn server_audio_falls_back_before_last_token_without_end_of_turn() {
    // No placeholder and no `<end_of_turn>` id (e.g. --no-chat-template): keep
    // the historical "before the final token" insertion as a last resort.
    let mut prompt = vec![2, 11, 8];
    expand_gemma4_audio_tokens_for_server(&mut prompt, AUDIO, BOA, EOA, 2, None);
    assert_eq!(prompt, vec![2, 11, BOA, AUDIO, AUDIO, EOA, 8]);
}

// ── Gemma 4 Unified video + audio in one prompt (issue #1349) ────────────────
//
// The two expansions address disjoint placeholder ids and disjoint insertion
// points: the video runs splice in after BOS, the audio run before the LAST
// `<end_of_turn>`. Composing them is only safe if that stays true, so pin it.

#[test]
fn server_video_then_audio_expansion_keeps_both_runs_inside_the_user_turn() {
    // Gemma-shaped generation prompt with no media placeholders, which is what
    // the server's text-only render produces:
    // [BOS, <sot>, user, text, <eot>, <sot>, model]
    let mut prompt = vec![2, SOT, 11, 7, EOT, SOT, 8];

    // Video first, exactly as `prepare_gemma4_unified_video_and_audio_embeddings`
    // orders it: one clip of two frames, two soft tokens each.
    expand_gemma4_unified_video_tokens(&mut prompt, 100, 201, 202, &[vec![2, 2]]).unwrap();
    // Then audio: one run of three soft tokens.
    expand_gemma4_audio_tokens_for_server(&mut prompt, AUDIO, BOA, EOA, 3, Some(EOT));

    assert_eq!(
        prompt,
        vec![
            2, // BOS
            201, 100, 100, 202, // video frame 1
            201, 100, 100, 202, // video frame 2
            SOT, 11, 7, // user turn text
            BOA, AUDIO, AUDIO, AUDIO, EOA, // audio run, still inside the user turn
            EOT, SOT, 8,
        ]
    );

    // Exactly one audio run, and it is not split by the video expansion.
    assert_eq!(prompt.iter().filter(|&&t| t == BOA).count(), 1);
    assert_eq!(prompt.iter().filter(|&&t| t == EOA).count(), 1);
    assert_eq!(prompt.iter().filter(|&&t| t == AUDIO).count(), 3);
    // Every video soft token survived, and the frame framing is intact.
    assert_eq!(prompt.iter().filter(|&&t| t == 100).count(), 4);
    assert_eq!(prompt.iter().filter(|&&t| t == 201).count(), 2);

    // Order: the video runs precede the audio run, and the audio run precedes
    // the turn terminator.
    let last_video = prompt.iter().rposition(|&t| t == 100).unwrap();
    let boa_pos = prompt.iter().position(|&t| t == BOA).unwrap();
    let eot_pos = prompt.iter().rposition(|&t| t == EOT).unwrap();
    assert!(last_video < boa_pos);
    assert!(boa_pos < eot_pos);
}

#[test]
fn server_video_expansion_does_not_disturb_an_already_placed_audio_run() {
    // The reverse order is safe too: the audio run is placed first, then the
    // video splice at index 1 shifts it without breaking it. Pinned so a future
    // reordering of the worker dispatch cannot silently corrupt the prompt.
    let mut prompt = vec![2, SOT, 11, 7, EOT, SOT, 8];
    expand_gemma4_audio_tokens_for_server(&mut prompt, AUDIO, BOA, EOA, 3, Some(EOT));
    expand_gemma4_unified_video_tokens(&mut prompt, 100, 201, 202, &[vec![2, 2]]).unwrap();

    assert_eq!(
        prompt,
        vec![
            2, 201, 100, 100, 202, 201, 100, 100, 202, SOT, 11, 7, BOA, AUDIO, AUDIO, AUDIO, EOA,
            EOT, SOT, 8,
        ]
    );
}

#[test]
fn server_video_and_audio_placeholders_expand_independently() {
    // Template-rendered path: both a `<|video|>` and an `<|audio|>` marker are
    // present. Each expansion must consume only its own id.
    let mut prompt = vec![2, SOT, 100, AUDIO, EOT, SOT, 8];
    expand_gemma4_unified_video_tokens(&mut prompt, 100, 201, 202, &[vec![3]]).unwrap();
    expand_gemma4_audio_tokens_for_server(&mut prompt, AUDIO, BOA, EOA, 2, Some(EOT));

    assert_eq!(
        prompt,
        vec![
            2, SOT, 201, 100, 100, 100, 202, BOA, AUDIO, AUDIO, EOA, EOT, SOT, 8,
        ]
    );
}

#[test]
fn server_audio_falls_back_when_end_of_turn_absent_from_prompt() {
    // `<end_of_turn>` id is known but the prompt does not contain it: the
    // last-resort fallback still fires rather than dropping the audio block.
    let mut prompt = vec![2, 11, 8];
    expand_gemma4_audio_tokens_for_server(&mut prompt, AUDIO, BOA, EOA, 2, Some(EOT));
    assert_eq!(prompt, vec![2, 11, BOA, AUDIO, AUDIO, EOA, 8]);
}

// -- Nemotron H Nano Omni server audio token placement -----------------------
//
// Token ids mirror the released `nemotron-3-nano-omni-30b-a3b-reasoning-4bit`
// checkpoint: `<so_embedding>` (sound_context) = 27, `<|im_start|>` = 10,
// `<|im_end|>` = 11. The released checkpoint surfaces no sound framing tokens,
// so sound_start / sound_end default to 0 (no framing token in the stream).
const SO_CTX: i32 = 27; // sound_context_token_id (<so_embedding>)
const IM_START: i32 = 10; // <|im_start|>
const IM_END: i32 = 11; // <|im_end|> (Nemotron ChatML end-of-turn)

#[test]
fn nemotron_server_audio_inserts_inside_last_user_turn() {
    // ChatML prompt with no rendered `<so_embedding>` (server flattens chat to
    // text-only). The block must land before the user turn's closing
    // `<|im_end|>`, not after the open assistant generation prompt, or the
    // model EOSes at prefill (issue #437 class).
    // [<|im_start|>, "user", text, <|im_end|>, <|im_start|>, "assistant", <think>]
    let mut prompt = vec![IM_START, 100, 7, IM_END, IM_START, 101, 102];
    expand_nemotron_h_nano_omni_audio_tokens_for_server(&mut prompt, SO_CTX, 0, 0, 3, Some(IM_END));
    // No framing tokens (start/end == 0); three sound-context placeholders are
    // spliced before the user-closing `<|im_end|>` at index 3.
    assert_eq!(
        prompt,
        vec![
            IM_START, 100, 7, SO_CTX, SO_CTX, SO_CTX, IM_END, IM_START, 101, 102
        ]
    );
    // The block sits inside the user turn: every placeholder precedes the only
    // `<|im_end|>`, and the assistant generation prefix is untouched at the end.
    let im_end_pos = prompt.iter().position(|&t| t == IM_END).unwrap();
    let last_ctx_pos = prompt.iter().rposition(|&t| t == SO_CTX).unwrap();
    assert!(last_ctx_pos < im_end_pos);
    assert_eq!(&prompt[prompt.len() - 3..], &[IM_START, 101, 102]);
}

#[test]
fn nemotron_server_audio_targets_the_last_user_turn_in_multi_turn() {
    // system / user1 / assistant1 / user2, then the assistant generation
    // prompt. The block must go before the LAST `<|im_end|>` (closing user2).
    // idx: 0       1   2     3       4   5     6       7   8     9       10  11   12
    //     [im_st, sys, im_e, im_st, u1, im_e, im_st, a1, im_e, im_st, u2, im_e, im_st(gen)]
    let mut prompt = vec![
        IM_START, 200, IM_END, IM_START, 201, IM_END, IM_START, 202, IM_END, IM_START, 203, IM_END,
        IM_START,
    ];
    expand_nemotron_h_nano_omni_audio_tokens_for_server(&mut prompt, SO_CTX, 0, 0, 2, Some(IM_END));
    // The block is spliced before the last `<|im_end|>` (index 11), i.e. after
    // user2's text (203), leaving every earlier turn boundary intact.
    assert_eq!(
        prompt,
        vec![
            IM_START, 200, IM_END, IM_START, 201, IM_END, IM_START, 202, IM_END, IM_START, 203,
            SO_CTX, SO_CTX, IM_END, IM_START
        ]
    );
}

#[test]
fn nemotron_server_audio_wraps_rendered_placeholder_in_place() {
    // If a `<so_embedding>` marker is already rendered into the prompt (a chat
    // template that preserved the audio part), the first occurrence is expanded
    // in place into N placeholders, leaving the turn structure intact.
    let mut prompt = vec![IM_START, 100, SO_CTX, IM_END, IM_START, 101];
    expand_nemotron_h_nano_omni_audio_tokens_for_server(&mut prompt, SO_CTX, 0, 0, 3, Some(IM_END));
    assert_eq!(
        prompt,
        vec![IM_START, 100, SO_CTX, SO_CTX, SO_CTX, IM_END, IM_START, 101]
    );
}

#[test]
fn nemotron_server_audio_emits_framing_tokens_when_nonzero() {
    // A hypothetical checkpoint that surfaces sound_start / sound_end framing
    // tokens wraps the placeholder run, matching the CLI expander's optional
    // framing behaviour.
    let mut prompt = vec![IM_START, 100, IM_END, IM_START, 101];
    expand_nemotron_h_nano_omni_audio_tokens_for_server(
        &mut prompt,
        SO_CTX,
        90,
        91,
        2,
        Some(IM_END),
    );
    assert_eq!(
        prompt,
        vec![IM_START, 100, 90, SO_CTX, SO_CTX, 91, IM_END, IM_START, 101]
    );
}

#[test]
fn nemotron_server_audio_falls_back_before_last_token_without_end_of_turn() {
    // No placeholder and no end-of-turn id resolved (non-ChatML tokenizer):
    // keep the historical "before the final token" insertion as a last resort
    // rather than dropping the audio block.
    let mut prompt = vec![2, 100, 8];
    expand_nemotron_h_nano_omni_audio_tokens_for_server(&mut prompt, SO_CTX, 0, 0, 2, None);
    assert_eq!(prompt, vec![2, 100, SO_CTX, SO_CTX, 8]);
}

// Jina VLM prompt segmentation.
//
// The checkpoint's `chat_template.jinja` renders one turn as
// `" <Role>: " + parts + "Assistant:"` and emits `<|image|>` per image part,
// with the leading space on the first turn gated by `always_start_with_space`.
// Image block `i` is spliced between segment `i` and segment `i + 1`, the way
// the reference `_interleave_text_and_image_tokens` replaces each marker.

#[test]
fn the_jina_vlm_template_wraps_a_bare_prompt_in_one_user_turn() {
    let segments = split_jina_vlm_prompt("Describe the image.", 1, true);
    assert_eq!(segments, [" User: ", "Describe the image. Assistant:"]);
}

#[test]
fn always_start_with_space_controls_only_the_leading_space() {
    let segments = split_jina_vlm_prompt("Describe the image.", 1, false);
    assert_eq!(segments, ["User: ", "Describe the image. Assistant:"]);
}

#[test]
fn an_inline_image_placeholder_becomes_the_split_point() {
    let segments = split_jina_vlm_prompt("<|image|>What is this?", 1, true);
    assert_eq!(segments, [" User: ", "What is this? Assistant:"]);
    assert!(segments.iter().all(|s| !s.contains("<|image|>")));
}

#[test]
fn an_already_templated_prompt_is_passed_through() {
    let segments = split_jina_vlm_prompt("User: Read the sign. Assistant:", 1, true);
    assert_eq!(segments, [" User: ", "Read the sign. Assistant:"]);
}

#[test]
fn a_prompt_that_only_looks_templated_still_gets_the_generation_marker() {
    let segments = split_jina_vlm_prompt("User: what now?", 1, true);
    assert_eq!(segments, [" User: ", "User: what now? Assistant:"]);
}

#[test]
fn a_template_rendered_prompt_splits_exactly_where_the_marker_sits() {
    // The server renders this; the CLI reaches the same segments from the bare
    // prompt above, which is what keeps the two prompts byte-identical.
    let segments = split_jina_vlm_prompt(" User: <|image|>Describe the image. Assistant:", 1, true);
    assert_eq!(segments, [" User: ", "Describe the image. Assistant:"]);
}

#[test]
fn text_placed_before_the_image_keeps_its_position() {
    let segments = split_jina_vlm_prompt(" User: Look at <|image|> closely. Assistant:", 1, true);
    assert_eq!(segments, [" User: Look at ", " closely. Assistant:"]);
}

#[test]
fn a_system_led_conversation_is_preserved_without_a_second_generation_marker() {
    let segments = split_jina_vlm_prompt(
        " System: Be brief.  User: <|image|>What is this? Assistant:",
        1,
        true,
    );
    assert_eq!(
        segments,
        [" System: Be brief.  User: ", "What is this? Assistant:"]
    );
    assert!(
        segments
            .iter()
            .all(|s| !s.contains("Assistant: Assistant:")),
        "got {segments:?}"
    );
}

#[test]
fn two_images_split_the_prompt_into_three_segments_in_marker_order() {
    let segments = split_jina_vlm_prompt(
        " User: first <|image|> then <|image|> done. Assistant:",
        2,
        true,
    );
    assert_eq!(segments, [" User: first ", " then ", " done. Assistant:"]);
}

#[test]
fn a_surplus_marker_with_no_image_behind_it_is_spliced_out() {
    // A second marker would otherwise open a block with no features behind it.
    let segments = split_jina_vlm_prompt(" User: <|image|>a<|image|>b Assistant:", 1, true);
    assert_eq!(segments, [" User: ", "ab Assistant:"]);
    assert!(segments.iter().all(|s| !s.contains("<|image|>")));
}

#[test]
fn qwen_video_group_prefixes_reject_non_finite_and_negative_seconds() {
    let (order, grids) = mixed_image_then_video();
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1] {
        let seconds = vec![vec![0.0, invalid]];
        let timing = QwenVideoTimestamps {
            group_seconds: &seconds,
            encode_text: &byte_encoder,
        };
        let err = qwen_video_group_prefixes(true, &order, &grids, 1, Some(&timing)).unwrap_err();
        assert!(err.to_string().contains("finite non-negative seconds"));
    }
}

/// Qwen-VL caches the vision output of the whole request (every image of the
/// request concatenated) under one key, so that key must be a function of
/// every image's key, in order (#3265). A key taken from the first image alone
/// lets `[A, C]` be served the features stored for `[A]` or `[A, B]`.
#[test]
fn qwen_vl_cache_key_covers_every_image() {
    use crate::vision::feature_cache::{CacheKey, image_hash_from_bytes};

    let k = |bytes: &[u8]| Some(CacheKey::from_hash(image_hash_from_bytes(bytes)));
    let grid = [(1, 4, 4)];
    let request_key =
        |keys: &[Option<CacheKey>]| qwen_request_cache_key(Some(keys), keys.len(), &grid);

    let a_c = request_key(&[k(b"A"), k(b"C")]);
    let a_b = request_key(&[k(b"A"), k(b"B")]);
    let a = request_key(&[k(b"A")]);
    assert!(a_c.is_some() && a_b.is_some() && a.is_some());
    assert_ne!(a_c, a_b, "[A, C] and [A, B] must not share a request key");
    assert_ne!(a, a_c, "[A] and [A, C] must not share a request key");
    assert_ne!(a, a_b, "[A] and [A, B] must not share a request key");
    // Order matters: the features are concatenated in request order.
    assert_ne!(request_key(&[k(b"C"), k(b"A")]), a_c);
    // Same images in the same order: the same entry, so a repeated request
    // still hits.
    assert_eq!(request_key(&[k(b"A"), k(b"C")]), a_c);
}

/// When any image lacks an explicit key, no request key is derived from the
/// partial list; the caller falls back to hashing the whole pixel tensor.
#[test]
fn qwen_vl_cache_key_needs_every_image_key() {
    use crate::vision::feature_cache::{CacheKey, image_hash_from_bytes};

    let a = Some(CacheKey::from_hash(image_hash_from_bytes(b"A")));
    let grid = [(1, 4, 4), (1, 4, 4)];
    assert_eq!(
        qwen_request_cache_key(Some(&[a.clone(), None]), 2, &grid),
        None
    );
    assert_eq!(
        qwen_request_cache_key(Some(&[None, a.clone()]), 2, &grid),
        None
    );
    assert_eq!(qwen_request_cache_key(Some(&[]), 0, &[]), None);
    assert_eq!(qwen_request_cache_key(None, 2, &grid), None);
    // A key list that does not name every image of the request would key the
    // whole request's features on a subset of its images.
    assert_eq!(qwen_request_cache_key(Some(&[a]), 2, &grid), None);
}

/// The same image keys (or the same flattened patch bytes) encoded at another
/// patch grid produce different features, so they must not share an entry
/// (Neywa-Labs/mlx-vlm#2529, `processed_image_key`).
#[test]
fn qwen_vl_cache_key_covers_grid_layout() {
    use crate::vision::feature_cache::{CacheKey, hash_with_grid_layout, image_hash_from_bytes};

    let a = Some(CacheKey::from_hash(image_hash_from_bytes(b"A")));
    let keys = [a];
    let wide = qwen_request_cache_key(Some(&keys), 1, &[(1, 2, 4)]);
    let tall = qwen_request_cache_key(Some(&keys), 1, &[(1, 4, 2)]);
    assert!(wide.is_some());
    assert_ne!(
        wide, tall,
        "one image key at two grids must not share an entry"
    );
    assert_eq!(wide, qwen_request_cache_key(Some(&keys), 1, &[(1, 2, 4)]));

    // The pixel-hash fallback: identical flattened bytes, one 4x4 grid versus
    // two 2x4 grids.
    let pixels = [7u8; 32];
    assert_ne!(
        hash_with_grid_layout(&pixels, &[(1, 4, 4)]),
        hash_with_grid_layout(&pixels, &[(1, 2, 4), (1, 2, 4)])
    );
    assert_ne!(
        hash_with_grid_layout(&pixels, &[(1, 2, 4)]),
        hash_with_grid_layout(&pixels, &[(1, 4, 2)])
    );
}

/// Per-image keys (Gemma 4, LFM2-VL) are partitioned by the request's
/// `cache_salt` seed whether they came from the caller or from the pixel-hash
/// fallback (issue #4155); unsalted keys pass through unchanged.
#[test]
fn per_image_keys_are_partitioned_by_the_cache_salt_seed() {
    use crate::server::prompt_cache::CacheSalt;
    use crate::vision::feature_cache::CacheKey;

    let seed = |salt: &str| Some(CacheSalt::parse(salt).unwrap().unwrap().seed());
    let explicit = [Some(CacheKey::from_hash([1u8; 32])), None];
    let fallback = |idx: usize| (idx == 1).then_some([2u8; 32]);

    let unsalted = resolve_per_image_keys(Some(&explicit), 2, None, fallback);
    assert_eq!(unsalted[0], Some(CacheKey::from_hash([1u8; 32])));
    assert_eq!(unsalted[1], Some(CacheKey::from_hash([2u8; 32])));

    let a = resolve_per_image_keys(Some(&explicit), 2, seed("org-a"), fallback);
    let b = resolve_per_image_keys(Some(&explicit), 2, seed("org-b"), fallback);
    for idx in 0..2 {
        assert_ne!(
            a[idx], unsalted[idx],
            "explicit and fallback keys are salted"
        );
        assert_ne!(a[idx], b[idx]);
    }
    assert_eq!(
        a,
        resolve_per_image_keys(Some(&explicit), 2, seed("org-a"), fallback)
    );
}
