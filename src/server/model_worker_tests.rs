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

use std::io::Cursor;

use image::{DynamicImage, ImageBuffer, ImageFormat, Rgb};

use super::{
    StreamingDecodeState, build_generation_result, decode_request_images,
    decode_request_images_with_limits, encode_ordered_media_prompt,
    materialize_phi4mm_ordered_prompt, merge_config_stop_tokens, preprocess_server_audio,
    require_single_server_audio_clip, resolve_end_of_turn_token_id,
    resolve_worker_effective_max_kv_size, resolve_xtc_newline_token_ids,
    tokenize_inkling_ordered_media_prompt, vision_cache_keys,
};
use crate::SamplingConfig;
use crate::audio::AudioFamilyPolicy;
use crate::server::batch::BatchObservability;
use crate::server::media::ImageInputLimits;
use crate::server::types::request::{ordered_audio_sentinel, ordered_image_sentinel};
use crate::tokenizer::MlxcelTokenizer;
use crate::vlm_prompt::{ImageTokenBlockInfo, apply_image_token_blocks};
use crate::worker_failfast::run_core_thread_or_abort;

fn encode_png_bytes() -> Vec<u8> {
    let image = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(1, 1, Rgb([0, 0, 0])));
    let mut cursor = Cursor::new(Vec::new());
    image.write_to(&mut cursor, ImageFormat::Png).unwrap();
    cursor.into_inner()
}

fn wav_pcm16(samples: &[i16]) -> Vec<u8> {
    let data_len = samples.len() * 2;
    let mut wav = Vec::with_capacity(44 + data_len);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36u32 + data_len as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&16_000u32.to_le_bytes());
    wav.extend_from_slice(&32_000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data_len as u32).to_le_bytes());
    for sample in samples {
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

fn encode_test_text(text: &str, add_special: bool) -> anyhow::Result<Vec<i32>> {
    let mut tokens = Vec::with_capacity(text.len() + usize::from(add_special));
    if add_special {
        tokens.push(1);
    }
    tokens.extend(text.bytes().map(i32::from));
    Ok(tokens)
}

#[test]
fn non_batching_clamp_restores_split_context_cap_to_total_window() {
    assert_eq!(
        resolve_worker_effective_max_kv_size(Some(5120), 20_480, None, 4, 1, false),
        Some(20_480)
    );
}

#[test]
fn non_batching_clamp_preserves_explicit_lower_max_kv_size() {
    assert_eq!(
        resolve_worker_effective_max_kv_size(Some(4096), 20_480, Some(4096), 4, 1, false),
        Some(4096)
    );
}

#[test]
fn unified_context_keeps_startup_cap_after_worker_clamp() {
    assert_eq!(
        resolve_worker_effective_max_kv_size(Some(20_480), 20_480, None, 4, 1, true),
        Some(20_480)
    );
}

/// Issue #3362: the CLI renders the Phi4MM user turn through a template with no
/// media branch, so the prompt carries no ordered markers. It must pass through
/// and get the audio tag at the start of the user turn, the normalization the
/// OpenXLA CLI path applies to the same prompt.
#[test]
fn phi4mm_cli_prompt_without_ordered_markers_falls_back_to_normalization() {
    let prompt = "<|user|>Hi<|end|><|assistant|>";
    let materialized = materialize_phi4mm_ordered_prompt(prompt, 0, 1).unwrap();
    assert_eq!(materialized, prompt);

    let prepared = crate::phi4mm_prompt::prepare_phi4mm_prompt_tokens(
        &materialized,
        0,
        1,
        |text, add_special| encode_test_text(text, add_special).unwrap(),
    )
    .unwrap();
    let mut expected = vec![1];
    expected.extend("<|user|>".bytes().map(i32::from));
    expected.push(crate::phi4mm_prompt::PHI4MM_AUDIO_TOKEN_ID);
    expected.extend("Hi<|end|><|assistant|>".bytes().map(i32::from));
    assert_eq!(prepared.tokens, expected);
    assert_eq!((prepared.image_slots, prepared.audio_slots), (0, 1));

    // Explicit template tags still have to match the request's clip count.
    let tagged = "<|user|><|audio_1|>Hi<|end|><|assistant|>";
    let materialized = materialize_phi4mm_ordered_prompt(tagged, 0, 2).unwrap();
    assert!(
        crate::phi4mm_prompt::prepare_phi4mm_prompt_tokens(
            &materialized,
            0,
            2,
            |text, add_special| encode_test_text(text, add_special).unwrap(),
        )
        .is_err(),
        "a pre-rendered tag count that disagrees with the request must fail"
    );
}

#[test]
fn phi4mm_ordered_prompt_keeps_exact_mixed_media_positions() {
    let prompt = format!(
        "A{}B{}C{}D",
        ordered_audio_sentinel(1),
        ordered_image_sentinel(1),
        ordered_audio_sentinel(2)
    );
    let materialized = materialize_phi4mm_ordered_prompt(&prompt, 1, 2).unwrap();
    assert_eq!(materialized, "A<|audio_1|>B<|image_1|>C<|audio_2|>D");

    let prepared = crate::phi4mm_prompt::prepare_phi4mm_prompt_tokens(
        &materialized,
        1,
        2,
        |text, add_special| encode_test_text(text, add_special).unwrap(),
    )
    .unwrap();
    assert_eq!(
        prepared.tokens,
        vec![
            1,
            i32::from(b'A'),
            crate::phi4mm_prompt::PHI4MM_AUDIO_TOKEN_ID,
            i32::from(b'B'),
            crate::phi4_siglip_prompt::PHI4_SIGLIP_IMAGE_TOKEN_INDEX,
            i32::from(b'C'),
            crate::phi4mm_prompt::PHI4MM_AUDIO_TOKEN_ID,
            i32::from(b'D'),
        ]
    );
}

#[test]
fn gemma3n_ordered_prompt_expands_media_in_place_without_clustering() {
    const IMAGE: i32 = 800;
    const IMAGE_BEGIN: i32 = 801;
    const IMAGE_END: i32 = 802;
    const AUDIO: i32 = 900;
    const AUDIO_BEGIN: i32 = 901;
    const AUDIO_END: i32 = 902;
    const WRAPPER: i32 = 10;
    let prompt = format!(
        "{}A{}B{}C",
        ordered_audio_sentinel(1),
        ordered_image_sentinel(1),
        ordered_audio_sentinel(2)
    );
    let mut tokens =
        encode_ordered_media_prompt(&prompt, false, IMAGE, AUDIO, 1, 2, encode_test_text)
            .unwrap()
            .unwrap();
    assert_eq!(
        tokens,
        vec![
            1,
            AUDIO,
            i32::from(b'A'),
            IMAGE,
            i32::from(b'B'),
            AUDIO,
            i32::from(b'C')
        ],
        "a leading media part must still follow BOS and retain its exact turn position"
    );

    apply_image_token_blocks(
        &mut tokens,
        ImageTokenBlockInfo {
            use_boi_eoi: true,
            image_token_id: IMAGE,
            mm_tokens_per_image: 2,
            boi_token_id: IMAGE_BEGIN,
            eoi_token_id: IMAGE_END,
            has_bos: true,
            separator_token_id: None,
            suffix_tokens: Vec::new(),
            block_prefix_tokens: Vec::new(),
            block_suffix_tokens: Vec::new(),
        },
        1,
    )
    .unwrap();
    crate::vlm_runtime::expand_gemma3n_audio_tokens(
        &mut tokens,
        AUDIO,
        AUDIO_BEGIN,
        AUDIO_END,
        2,
        2,
        &[WRAPPER],
        None,
    )
    .unwrap();
    assert_eq!(
        tokens,
        vec![
            1,
            WRAPPER,
            AUDIO_BEGIN,
            AUDIO,
            AUDIO,
            AUDIO_END,
            WRAPPER,
            i32::from(b'A'),
            IMAGE_BEGIN,
            IMAGE,
            IMAGE,
            IMAGE_END,
            i32::from(b'B'),
            WRAPPER,
            AUDIO_BEGIN,
            AUDIO,
            AUDIO,
            AUDIO_END,
            WRAPPER,
            i32::from(b'C'),
        ]
    );
}

#[test]
fn inkling_ordered_prompt_preserves_history_and_mixed_part_order() {
    const BOS: i32 = 1;
    const SYSTEM: i32 = 40;
    const USER: i32 = 41;
    const MODEL: i32 = 42;
    const TEXT: i32 = 43;
    const CONTENT_IMAGE: i32 = 44;
    const END: i32 = 45;
    const AUDIO_BOS: i32 = 46;
    const AUDIO_END: i32 = 47;
    const IMAGE: i32 = 800;
    const AUDIO: i32 = 900;
    let prompt_ids = crate::vlm_runtime::InklingPromptTokenIds {
        message_user: USER,
        content_text: TEXT,
        content_image: CONTENT_IMAGE,
        end_message: END,
    };
    let audio_ids = crate::vlm_runtime::InklingAudioTokenIds {
        audio_bos: AUDIO_BOS,
        audio_end: AUDIO_END,
    };
    let prompt = format!(
        "!{{policy}}[{{old{}after}}#{{answer}}[{{now{}mid{}end}}#",
        ordered_audio_sentinel(1),
        ordered_image_sentinel(1),
        ordered_audio_sentinel(2),
    );
    let encode = |text: &str, add_special: bool| {
        let mut tokens = Vec::new();
        if add_special {
            tokens.push(BOS);
        }
        tokens.extend(text.chars().map(|character| match character {
            '!' => SYSTEM,
            '[' => USER,
            '#' => MODEL,
            '{' => TEXT,
            '}' => END,
            other => other as i32,
        }));
        Ok(tokens)
    };
    let tokens = tokenize_inkling_ordered_media_prompt(
        &prompt, false, prompt_ids, audio_ids, IMAGE, AUDIO, 1, 2, encode,
    )
    .unwrap();

    let media_parts = tokens
        .windows(5)
        .filter_map(|window| match window {
            [USER, AUDIO_BOS, AUDIO, AUDIO_END, END] => Some(AUDIO),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(media_parts, vec![AUDIO, AUDIO]);
    assert_eq!(
        tokens
            .windows(4)
            .filter(|window| *window == [USER, CONTENT_IMAGE, IMAGE, END])
            .count(),
        1
    );

    let historical_audio = tokens
        .windows(5)
        .position(|window| window == [USER, AUDIO_BOS, AUDIO, AUDIO_END, END])
        .unwrap();
    let history_answer = tokens.iter().position(|&token| token == MODEL).unwrap();
    let image = tokens
        .windows(4)
        .position(|window| window == [USER, CONTENT_IMAGE, IMAGE, END])
        .unwrap();
    let current_audio = tokens
        .windows(5)
        .rposition(|window| window == [USER, AUDIO_BOS, AUDIO, AUDIO_END, END])
        .unwrap();
    assert!(historical_audio < history_answer);
    assert!(history_answer < image);
    assert!(image < current_audio);
    assert_eq!(tokens.first(), Some(&BOS));
    assert_eq!(tokens.last(), Some(&MODEL));

    let mut expanded = tokens;
    let audio_frames = crate::vlm_runtime::expand_inkling_audio_prompt(
        &mut expanded,
        AUDIO,
        audio_ids,
        &[2, 3],
        crate::vlm_runtime::InklingAudioPromptLayout::Ordered,
    )
    .unwrap();
    let image_stats =
        crate::vlm_prompt::expand_inkling_image_tokens(&mut expanded, IMAGE, &[2]).unwrap();
    assert_eq!(audio_frames, 5);
    assert_eq!(expanded.iter().filter(|&&token| token == AUDIO).count(), 5);
    assert_eq!(image_stats.total_image_tokens, 2);
    assert_eq!(expanded.iter().filter(|&&token| token == IMAGE).count(), 2);
    assert_eq!(
        expanded.iter().filter(|&&token| token == AUDIO_BOS).count(),
        2
    );
    assert_eq!(
        expanded.iter().filter(|&&token| token == AUDIO_END).count(),
        2
    );
    let first_audio = expanded.iter().position(|&token| token == AUDIO).unwrap();
    let image = expanded.iter().position(|&token| token == IMAGE).unwrap();
    let last_audio = expanded.iter().rposition(|&token| token == AUDIO).unwrap();
    assert!(first_audio < image);
    assert!(image < last_audio);
}

#[test]
fn inkling_ordered_prompt_rejects_raw_reserved_media_tokens() {
    const IMAGE: i32 = 800;
    const AUDIO: i32 = 900;
    let prompt_ids = crate::vlm_runtime::InklingPromptTokenIds {
        message_user: 41,
        content_text: 43,
        content_image: 44,
        end_message: 45,
    };
    let audio_ids = crate::vlm_runtime::InklingAudioTokenIds {
        audio_bos: 46,
        audio_end: 47,
    };
    for reserved in [IMAGE, AUDIO] {
        let prompt = format!("[{{raw{}}}", ordered_audio_sentinel(1));
        let error = tokenize_inkling_ordered_media_prompt(
            &prompt,
            false,
            prompt_ids,
            audio_ids,
            IMAGE,
            AUDIO,
            0,
            1,
            |text, add_special| {
                let mut tokens = Vec::new();
                if add_special {
                    tokens.push(1);
                }
                tokens.extend(text.chars().map(|character| match character {
                    '[' => 41,
                    '{' => 43,
                    '}' => 45,
                    _ => reserved,
                }));
                Ok(tokens)
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("reserved image/audio"));
    }
}

#[test]
fn legacy_server_audio_paths_reject_multi_clip_instead_of_using_first() {
    let clips = vec![vec![1_u8], vec![2_u8]];
    for family in [
        "Gemma4",
        "Gemma4 Unified",
        "Qwen3-Omni",
        "Nemotron H Nano Omni",
    ] {
        let error = require_single_server_audio_clip(family, &clips).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!(
                "{family} server audio path requires exactly one audio clip per request; received 2"
            )
        );
    }

    assert_eq!(
        require_single_server_audio_clip("Gemma4", &clips[..1]).unwrap(),
        &[1]
    );
}

#[test]
fn mlx_server_audio_metrics_are_live_nonzero_and_counted_once() {
    let observability = BatchObservability::new();
    let cancelled = std::sync::atomic::AtomicBool::new(false);
    let waveform = preprocess_server_audio(
        &[wav_pcm16(&vec![1; 800])],
        AudioFamilyPolicy::gemma3n(),
        &cancelled,
        &observability,
    )
    .unwrap();
    observability.record_audio_effective_prefill(123);

    assert_eq!(waveform.total_source_samples, 800);
    let snapshot = observability.snapshot();
    assert_eq!(snapshot.audio_source_samples, 800);
    assert_eq!(snapshot.audio_normalized_samples, 800);
    assert_eq!(snapshot.audio_source_duration_micros, 50_000);
    assert_eq!(snapshot.audio_feature_frames, 3);
    assert_eq!(snapshot.audio_effective_tokens, 188);
    assert_eq!(snapshot.audio_effective_prefill_tokens, 123);
    assert!(snapshot.audio_preprocess_latency_micros > 0);
    assert_eq!(snapshot.audio_preprocess_rejections, 0);
    assert_eq!(snapshot.audio_preprocess_cancelled, 0);
}

#[test]
fn mlx_server_cancelled_audio_counts_once_without_rejection_or_work_metrics() {
    let observability = BatchObservability::new();
    let cancelled = std::sync::atomic::AtomicBool::new(true);
    let error = preprocess_server_audio(
        &[wav_pcm16(&vec![1; 800])],
        AudioFamilyPolicy::gemma3n(),
        &cancelled,
        &observability,
    )
    .unwrap_err();

    assert!(matches!(
        error,
        crate::audio::AudioPreprocessError::Cancelled { .. }
    ));
    let snapshot = observability.snapshot();
    assert_eq!(snapshot.audio_preprocess_cancelled, 1);
    assert_eq!(snapshot.audio_preprocess_rejections, 0);
    assert_eq!(snapshot.audio_source_samples, 0);
    assert_eq!(snapshot.audio_normalized_samples, 0);
    assert!(snapshot.audio_preprocess_latency_micros > 0);
}

fn png_chunk(name: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(name);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(name, data).to_be_bytes());
    out
}

fn crc32(name: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in name.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn synthetic_png_bomb_header(width: u32, height: u32) -> Vec<u8> {
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);

    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    png.extend_from_slice(&png_chunk(b"IEND", &[]));
    png
}

#[test]
fn merge_config_stop_tokens_appends_only_missing_ids() {
    let sampling = SamplingConfig {
        stop_token_ids: vec![2, 3],
        ..SamplingConfig::greedy()
    };

    let merged = merge_config_stop_tokens(sampling, &[3, 4, 5]);
    assert_eq!(merged.stop_token_ids, vec![2, 3, 4, 5]);
}

#[test]
fn decode_request_images_keeps_valid_images_and_rejects_all_invalid_input() {
    let decoded = decode_request_images(&[encode_png_bytes(), vec![1, 2, 3]]).unwrap();
    assert_eq!(decoded.len(), 1);

    let err = decode_request_images(&[vec![1, 2, 3]]).unwrap_err();
    assert!(err.to_string().contains("Failed to decode any images"));
}

#[test]
fn decode_request_images_turns_a_picture_upright_by_its_exif_orientation() {
    use crate::multimodal::image_orientation::test_pictures::{
        distinct_pixels, jpeg_with_orientation, png_with_orientation, stored_for,
    };

    // A portrait photo as a phone stores it: the sensor's rows, and tag 6.
    let upright = distinct_pixels();
    let stored = stored_for(6, &upright);
    assert_eq!(stored.dimensions(), (4, 6));
    let decoded = decode_request_images(&[
        png_with_orientation(&stored, 6),
        png_with_orientation(&upright, 1),
        jpeg_with_orientation(&stored, 6),
    ])
    .unwrap();
    assert_eq!(decoded.len(), 3);
    assert_eq!(decoded[0].to_rgb8(), upright);
    assert_eq!(decoded[1].to_rgb8(), upright);
    assert_eq!((decoded[2].width(), decoded[2].height()), (6, 4));
}

#[test]
fn decode_request_images_rejects_decompression_bomb_header() {
    let limits = ImageInputLimits {
        max_width: 4096,
        max_height: 4096,
        max_decode_alloc_bytes: 32 * 1024 * 1024,
        ..ImageInputLimits::default()
    };
    let err =
        decode_request_images_with_limits(&[synthetic_png_bomb_header(100_000, 100_000)], limits)
            .unwrap_err();

    assert!(
        err.to_string()
            .contains("Image decode rejected by configured limits"),
        "{err}"
    );
}

#[test]
fn build_generation_result_computes_finish_reason_and_generation_split() {
    let stop = build_generation_result("ok".to_string(), 10, 3, 120, 40, 8);
    assert_eq!(stop.finish_reason, "stop");
    assert_eq!(stop.generation_only_ms, 80);
    // The first of the 3 tokens came out of prefill, before the 80ms window
    // opened, so the window holds 2 (issue #2938).
    assert_eq!(stop.decode_window_tokens, Some(2));
    // The EOS-or-length split this function makes carries into `stop_kind`
    // (issue #1466); only the scheduler can know about a stop-word match, and it
    // overrides the value through `finish_stopped_by_word`.
    assert_eq!(stop.stop_kind, crate::server::model_provider::StopKind::Eos);

    let length = build_generation_result("ok".to_string(), 10, 8, 50, 60, 8);
    assert_eq!(length.finish_reason, "length");
    assert_eq!(length.generation_only_ms, 0);
    assert_eq!(length.decode_window_tokens, Some(7));

    // Nothing generated (EOS at prefill): an empty window, not a negative one.
    let empty = build_generation_result(String::new(), 10, 0, 30, 30, 8);
    assert_eq!(empty.decode_window_tokens, Some(0));
    assert_eq!(
        length.stop_kind,
        crate::server::model_provider::StopKind::Limit
    );
}

/// `finish_stopped_by_word` truncates the accumulated text to the bytes that
/// actually reached the client and stamps the finish as a stop-word match, even
/// when the budget was exhausted on the same token (issue #1466). Reporting
/// `"length"` there would tell an OpenAI client to ask for a continuation of a
/// request its own stop string ended.
#[test]
fn finish_stopped_by_word_truncates_and_overrides_the_finish_reason() {
    use std::time::Instant;

    let tokenizer = stub_all_byte_fallback();
    let mut state = StreamingDecodeState::new(&tokenizer, &[]);
    let ids = byte_fallback_ids("abcXYZ");
    for id in &ids {
        let _ = state.on_token(*id, &tokenizer);
    }
    let _ = state.flush(&tokenizer);

    // Budget equals the token count, so the underlying builder would say
    // "length" on its own.
    let result = state.finish_stopped_by_word(
        "XYZ".to_string(),
        "abc".len(),
        Instant::now(),
        0,
        ids.len(),
        0,
    );
    assert_eq!(result.text, "abc");
    assert_eq!(result.finish_reason, "stop");
    assert_eq!(
        result.stop_kind,
        crate::server::model_provider::StopKind::Word("XYZ".to_string())
    );
    assert_eq!(result.completion_tokens, ids.len());
}

/// A `keep_bytes` that lands inside a multi-byte character is floored to the
/// nearest boundary rather than panicking. The matcher only ever reports whole
/// emitted pieces, so this is defence in depth.
#[test]
fn finish_truncated_floors_a_keep_length_inside_a_character() {
    use std::time::Instant;

    let tokenizer = stub_all_byte_fallback();
    let mut state = StreamingDecodeState::new(&tokenizer, &[]);
    for id in byte_fallback_ids("가나다") {
        let _ = state.on_token(id, &tokenizer);
    }
    let _ = state.flush(&tokenizer);

    // 4 bytes lands one byte into the second character (each is 3 bytes).
    let result = state.finish_truncated_with_cache(4, Instant::now(), 0, 99, 0);
    assert_eq!(result.text, "가");
}

// ── Byte-fallback streaming regression tests ───────────────────

/// Helper: simulate streaming a sequence of tokens and collect the emitted
/// chunks. Returns (chunks, final_text_from_finish).
///
/// `flush()` is called at the end to simulate end-of-stream, and the final
/// text is obtained via `finish_with_cache()` which is the same method the
/// batch scheduler uses in production.
fn simulate_byte_fallback_stream(
    tokenizer: &MlxcelTokenizer,
    prompt_ids: &[i32],
    gen_ids: &[i32],
) -> (Vec<String>, String) {
    use std::time::Instant;
    let mut state = StreamingDecodeState::new(tokenizer, prompt_ids);
    let mut chunks = Vec::new();
    for &tok in gen_ids {
        if let Some(chunk) = state.on_token(tok, tokenizer) {
            chunks.push(chunk);
        }
    }
    // Model a correct streaming client: the end-of-stream flush can carry real
    // text the last token held back (complete text plus a trailing incomplete
    // byte), so its return is part of the streamed output, not dropped.
    if let Some(tail) = state.flush(tokenizer) {
        chunks.push(tail);
    }
    let start = Instant::now();
    let result = state.finish_with_cache(start, prompt_ids.len(), usize::MAX, 0);
    (chunks, result.text)
}

/// The all-byte-fallback stub tokenizer, which lets these tests drive the
/// incremental detokenizer with the exact byte sequence of any UTF-8 string.
/// Lives on `MlxcelTokenizer` beside the other test stubs so the stop-sequence
/// tests (#1466) can drive the same byte-level stream.
fn stub_all_byte_fallback() -> MlxcelTokenizer {
    MlxcelTokenizer::stub_all_byte_fallback()
}

/// The `<0xXX>` token ids for the UTF-8 bytes of `s` in [`stub_all_byte_fallback`]
/// (token id == byte value).
fn byte_fallback_ids(s: &str) -> Vec<i32> {
    s.bytes().map(|b| b as i32).collect()
}

/// Core byte-exactness invariant for the incremental detokenizer: streaming a
/// token sequence one token at a time and concatenating the emitted chunks (plus
/// the end-of-stream flush) must reproduce a one-shot `tokenizer.decode` of the
/// whole sequence exactly. `prompt_ids` are treated as already-emitted context
/// and excluded from the streamed output, matching production use.
fn assert_stream_matches_oneshot(tokenizer: &MlxcelTokenizer, prompt_ids: &[i32], gen_ids: &[i32]) {
    let mut all_ids: Vec<u32> = prompt_ids.iter().map(|&x| x as u32).collect();
    all_ids.extend(gen_ids.iter().map(|&x| x as u32));
    let full = tokenizer.decode(&all_ids, false).unwrap_or_default();
    let prompt_decoded = tokenizer
        .decode(
            &prompt_ids.iter().map(|&x| x as u32).collect::<Vec<_>>(),
            false,
        )
        .unwrap_or_default();
    let expected = &full[prompt_decoded.len()..];

    let (chunks, generated) = simulate_byte_fallback_stream(tokenizer, prompt_ids, gen_ids);
    let concatenated: String = chunks.concat();

    assert_eq!(
        concatenated, generated,
        "streamed chunks must equal the finished text"
    );
    assert_eq!(
        generated,
        expected,
        "incremental detokenization must be byte-identical to a one-shot decode \
         (prompt_ids={prompt_ids:?}, gen_ids len={})",
        gen_ids.len()
    );
}

/// Korean (Hangul, 3 bytes/char) streamed byte-by-byte must reconstruct exactly
/// and match a one-shot decode; no chunk may contain a partial (U+FFFD) char.
#[test]
fn incremental_detok_korean_matches_oneshot() {
    let tokenizer = stub_all_byte_fallback();
    let text = "안녕하세요 세계";
    let gen_ids = byte_fallback_ids(text);
    assert_stream_matches_oneshot(&tokenizer, &[], &gen_ids);

    let (chunks, generated) = simulate_byte_fallback_stream(&tokenizer, &[], &gen_ids);
    assert_eq!(generated, text);
    for chunk in &chunks {
        assert!(
            !chunk.contains('\u{FFFD}'),
            "no streamed chunk may contain a replacement char: {chunk:?}"
        );
    }
}

/// Mixed ASCII, CJK, emoji, and Korean streamed byte-by-byte must be
/// byte-identical to a one-shot decode.
#[test]
fn incremental_detok_mixed_scripts_match_oneshot() {
    let tokenizer = stub_all_byte_fallback();
    let text = "ab叫cd😀ef 안녕 gh€ij";
    assert_stream_matches_oneshot(&tokenizer, &[], &byte_fallback_ids(text));
}

/// A regular word piece adjacent to multibyte byte-fallback runs (the common
/// real-model shape) streams byte-exactly.
#[test]
fn incremental_detok_regular_piece_then_multibyte_matches_oneshot() {
    let tokenizer = stub_all_byte_fallback();
    // "Hello" (id 256), "world" (id 257), then a CJK char and an emoji as bytes.
    let mut gen_ids = vec![256, 257];
    gen_ids.extend(byte_fallback_ids("叫😀"));
    assert_stream_matches_oneshot(&tokenizer, &[], &gen_ids);
}

/// A non-empty prompt is treated as already-emitted context: the streamed
/// output starts after the prompt boundary and stays byte-exact across the
/// prompt/generation seam even when the generation begins with a multibyte char.
#[test]
fn incremental_detok_with_prompt_context_matches_oneshot() {
    let tokenizer = stub_all_byte_fallback();
    let prompt_ids = byte_fallback_ids("prompt: ");
    let gen_ids = byte_fallback_ids("안녕 world 叫");
    assert_stream_matches_oneshot(&tokenizer, &prompt_ids, &gen_ids);
}

/// Stopping the stream mid-multibyte (as a stop-string truncation would) must
/// never leave a partial character in the streamed chunks; the incomplete tail
/// only surfaces (as U+FFFD) after the end-of-stream flush, matching a one-shot
/// decode of the truncated ids.
#[test]
fn incremental_detok_truncated_mid_multibyte_holds_partial() {
    let tokenizer = stub_all_byte_fallback();
    // A regular word piece "Hello" (id 256, the shape real text takes) followed
    // by the first two of the three bytes of "가" (EA B0 80) — i.e. a stop-string
    // truncation that lands in the middle of a multibyte character.
    let mut truncated = vec![256];
    truncated.extend_from_slice(&byte_fallback_ids("가")[..2]);

    let mut state = StreamingDecodeState::new(&tokenizer, &[]);
    let mut chunks = Vec::new();
    for &tok in &truncated {
        if let Some(chunk) = state.on_token(tok, &tokenizer) {
            chunks.push(chunk);
        }
    }
    // Before flush, only the complete "Hello" may have been emitted; the
    // incomplete "가" bytes must be held back — never streamed as a partial char.
    let streamed: String = chunks.concat();
    assert_eq!(streamed, "Hello", "partial multibyte must not be streamed");
    for chunk in &chunks {
        assert!(
            !chunk.contains('\u{FFFD}'),
            "no streamed chunk may contain a replacement char: {chunk:?}"
        );
    }

    // After flush the held partial surfaces as replacement char(s). The flush
    // return is part of the stream, so a correct client accumulates it; the full
    // streamed text and the non-streaming result.text are both byte-identical to
    // a one-shot decode of exactly the truncated ids.
    let flushed = state.flush(&tokenizer);
    let full_streamed = format!("{streamed}{}", flushed.clone().unwrap_or_default());
    let result = state.finish_with_cache(std::time::Instant::now(), 0, usize::MAX, 0);
    let expected = tokenizer
        .decode(
            &truncated.iter().map(|&x| x as u32).collect::<Vec<_>>(),
            false,
        )
        .unwrap_or_default();
    assert!(result.text.starts_with("Hello"));
    assert_eq!(result.text, expected);
    assert_eq!(
        full_streamed, result.text,
        "streamed deltas plus the flush return must equal the non-streaming text"
    );
}

/// GPT-2/ByteLevel byte -> visible-char map (the map the ByteLevel decoder
/// inverts). Lets a test build a vocab token whose decoded bytes end in the
/// middle of a multibyte UTF-8 character. Unlike byte-fallback tokenizers, a
/// ByteLevel tokenizer (Qwen, GPT-2, ...) can carry complete text plus an
/// incomplete trailing byte inside a single token.
fn bytelevel_byte_to_char() -> [char; 256] {
    let mut is_direct = [false; 256];
    let mut map = ['\0'; 256];
    for (lo, hi) in [(0x21u32, 0x7E), (0xA1, 0xAC), (0xAE, 0xFF)] {
        for b in lo..=hi {
            is_direct[b as usize] = true;
            map[b as usize] = char::from_u32(b).unwrap();
        }
    }
    let mut n = 0u32;
    for b in 0..256usize {
        if !is_direct[b] {
            map[b] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    map
}

fn bytelevel_token(bytes: &[u8], map: &[char; 256]) -> String {
    bytes.iter().map(|&b| map[b as usize]).collect()
}

/// A HuggingFace ByteLevel tokenizer whose token 0 decodes to "abc" plus the
/// first byte of the 3-byte character "가" (i.e. a single token carrying
/// complete text and an incomplete UTF-8 tail), and tokens 1/2 are the two
/// remaining bytes of "가". This is the token shape that produces the
/// "complete text held on a trailing incomplete byte" case the flush-return
/// path must recover.
fn stub_bytelevel_split_char() -> MlxcelTokenizer {
    let map = bytelevel_byte_to_char();
    let ga = "가".as_bytes(); // [0xEA, 0xB0, 0x80]
    let t0 = bytelevel_token(&[b'a', b'b', b'c', ga[0]], &map);
    let t1 = bytelevel_token(&[ga[1]], &map);
    let t2 = bytelevel_token(&[ga[2]], &map);
    let json = format!(
        r#"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}},
            "post_processor": null,
            "decoder": {{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}},
            "model": {{
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {{"{t0}": 0, "{t1}": 1, "{t2}": 2}},
                "merges": []
            }}
        }}"#
    );
    let tokenizer = tokenizers::Tokenizer::from_bytes(json.as_bytes())
        .expect("failed to build ByteLevel split-char stub tokenizer");
    MlxcelTokenizer::HuggingFace(tokenizer)
}

/// Regression for the flush-drop bug (PR #713 review): a single final token
/// decodes to complete text ("abc") plus a trailing incomplete UTF-8 byte, then
/// generation stops. `on_token` correctly holds the whole window (it ends in
/// U+FFFD), so the complete "abc" is only recoverable from the `flush` return.
/// A streaming client that ignores the return would lose "abc" while the
/// non-streaming `result.text` keeps it. The streamed deltas plus the flush
/// return must equal both `result.text` and a one-shot decode.
#[test]
fn incremental_detok_flush_returns_held_complete_text() {
    let tokenizer = stub_bytelevel_split_char();
    // Precondition: the stub really produces "complete + incomplete tail".
    assert_eq!(
        tokenizer.decode(&[0], false).unwrap_or_default(),
        "abc\u{FFFD}",
        "ByteLevel stub token 0 must decode to 'abc' + one replacement char"
    );

    let mut state = StreamingDecodeState::new(&tokenizer, &[]);
    let held = state.on_token(0, &tokenizer);
    assert!(
        held.is_none(),
        "a window ending in an incomplete byte must be held, not streamed: {held:?}"
    );

    // Generation stops here; flush must return the held text so it is streamed.
    let flushed = state.flush(&tokenizer);
    assert_eq!(
        flushed.as_deref(),
        Some("abc\u{FFFD}"),
        "flush must return the held complete text plus the U+FFFD tail"
    );

    let streamed: String = flushed.unwrap_or_default();
    let result = state.finish_with_cache(std::time::Instant::now(), 0, usize::MAX, 0);
    assert_eq!(
        streamed, result.text,
        "streamed text must equal result.text"
    );
    assert_eq!(
        result.text,
        tokenizer.decode(&[0], false).unwrap_or_default(),
        "result.text must equal a one-shot decode"
    );
}

/// The mixed complete-plus-incomplete token followed by the completing bytes:
/// mid-stream (generation continues) the completed text is emitted by `on_token`
/// and `flush` has nothing to add. Byte-exact against a one-shot decode.
#[test]
fn incremental_detok_bytelevel_split_char_completes_mid_stream() {
    let tokenizer = stub_bytelevel_split_char();
    assert_eq!(
        tokenizer.decode(&[0, 1, 2], false).unwrap_or_default(),
        "abc가",
        "ByteLevel stub tokens [0,1,2] must decode to 'abc가'"
    );

    let mut state = StreamingDecodeState::new(&tokenizer, &[]);
    let mut chunks = Vec::new();
    for tok in [0, 1, 2] {
        if let Some(c) = state.on_token(tok, &tokenizer) {
            chunks.push(c);
        }
    }
    if let Some(tail) = state.flush(&tokenizer) {
        chunks.push(tail);
    }
    let concatenated: String = chunks.concat();
    let result = state.finish_with_cache(std::time::Instant::now(), 0, usize::MAX, 0);
    assert_eq!(concatenated, "abc가");
    assert_eq!(result.text, "abc가");
    for chunk in &chunks {
        assert!(
            !chunk.contains('\u{FFFD}'),
            "no chunk may contain a replacement char once the char completes: {chunk:?}"
        );
    }
}

/// Fuzz: many random valid UTF-8 strings streamed byte-by-byte must each be
/// byte-identical to a one-shot decode. Uses a deterministic xorshift PRNG so
/// failures reproduce.
#[test]
fn incremental_detok_fuzz_matches_oneshot() {
    let tokenizer = stub_all_byte_fallback();
    // A pool of characters spanning 1/2/3/4-byte UTF-8 lengths plus ASCII
    // whitespace so pieces land on and off char boundaries.
    let pool: Vec<char> = "aZ9 \n.叫가한€😀🎉ßé中".chars().collect();

    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        // xorshift64
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for _ in 0..300 {
        let len = (next() % 40) as usize;
        let mut s = String::new();
        for _ in 0..len {
            let c = pool[(next() as usize) % pool.len()];
            s.push(c);
        }
        assert_stream_matches_oneshot(&tokenizer, &[], &byte_fallback_ids(&s));
    }
}

/// A stream of three byte-fallback tokens [<0xE5>, <0x8F>, <0xAB>] that
/// together encode the CJK character "叫" (U+53EB) must:
/// 1. Produce no chunks for the first two tokens (incomplete UTF-8).
/// 2. Emit exactly "叫" when the third token arrives.
/// 3. Concatenated chunks == non-streaming decode of the same token sequence.
#[test]
fn byte_fallback_cjk_streams_only_complete_sequences() {
    // In the stub tokenizer: 5=<0xE5>, 6=<0x8F>, 7=<0xAB>
    // "叫" = 0xE5 0x8F 0xAB
    let tokenizer = MlxcelTokenizer::stub_with_byte_fallback();
    let prompt_ids: &[i32] = &[0]; // <BOS>
    let gen_ids: &[i32] = &[5, 6, 7]; // <0xE5>, <0x8F>, <0xAB>

    let (chunks, generated) = simulate_byte_fallback_stream(&tokenizer, prompt_ids, gen_ids);

    // The character must appear exactly once, emitted as a single chunk.
    assert_eq!(generated, "\u{53EB}", "generated text must be '叫'");

    // All streaming chunks must contain only valid complete characters.
    let concatenated: String = chunks.iter().cloned().collect();
    assert_eq!(
        concatenated, generated,
        "streamed chunks must equal non-streaming result"
    );

    // No individual chunk must contain U+FFFD (premature replacement char).
    for chunk in &chunks {
        assert!(
            !chunk.contains('\u{FFFD}'),
            "streamed chunk must not contain replacement characters: {chunk:?}"
        );
    }
}

/// A stream of four byte-fallback tokens encoding the emoji "😀" (U+1F600,
/// UTF-8: F0 9F 98 80) must hold all four bytes until the last arrives and
/// then emit the emoji as a single valid chunk.
#[test]
fn byte_fallback_emoji_streams_only_complete_sequences() {
    // In the stub tokenizer: 8=<0xF0>, 9=<0x9F>, 10=<0x98>, 11=<0x80>
    let tokenizer = MlxcelTokenizer::stub_with_byte_fallback();
    let prompt_ids: &[i32] = &[0]; // <BOS>
    let gen_ids: &[i32] = &[8, 9, 10, 11];

    let (chunks, generated) = simulate_byte_fallback_stream(&tokenizer, prompt_ids, gen_ids);

    assert_eq!(generated, "\u{1F600}", "generated text must be '😀'");
    let concatenated: String = chunks.iter().cloned().collect();
    assert_eq!(concatenated, generated);
    for chunk in &chunks {
        assert!(
            !chunk.contains('\u{FFFD}'),
            "streamed chunk must not contain replacement characters: {chunk:?}"
        );
    }
}

/// A stream of regular tokens followed by byte-fallback tokens for "叫" must
/// emit the regular tokens immediately and then the CJK character only once
/// the full byte sequence is received.
#[test]
fn byte_fallback_mixed_regular_and_cjk_streams_correctly() {
    // Token 2 = "Hello", tokens 5/6/7 = "叫"
    let tokenizer = MlxcelTokenizer::stub_with_byte_fallback();
    let prompt_ids: &[i32] = &[0]; // <BOS>
    let gen_ids: &[i32] = &[2, 5, 6, 7]; // "Hello" + 叫

    let (chunks, generated) = simulate_byte_fallback_stream(&tokenizer, prompt_ids, gen_ids);

    // Full output must equal "Hello叫".
    assert_eq!(generated, "Hello\u{53EB}");

    // Concatenated chunks must equal the generated text.
    let concatenated: String = chunks.iter().cloned().collect();
    assert_eq!(concatenated, generated);

    // No chunk must contain U+FFFD.
    for chunk in &chunks {
        assert!(
            !chunk.contains('\u{FFFD}'),
            "streamed chunk must not contain replacement characters: {chunk:?}"
        );
    }
}

/// A single-byte byte-fallback token `<0x61>` (= 'a') must be emitted
/// immediately since it forms a valid one-byte UTF-8 sequence on its own.
#[test]
fn byte_fallback_single_byte_ascii_emits_immediately() {
    // Token 12 = <0x61> = 'a'
    let tokenizer = MlxcelTokenizer::stub_with_byte_fallback();
    let prompt_ids: &[i32] = &[0]; // <BOS>
    let gen_ids: &[i32] = &[12]; // <0x61>

    let (chunks, generated) = simulate_byte_fallback_stream(&tokenizer, prompt_ids, gen_ids);

    assert_eq!(generated, "a");
    let concatenated: String = chunks.iter().cloned().collect();
    assert_eq!(concatenated, "a");
}

/// Incomplete byte-fallback sequences at end-of-stream must be flushed by
/// `flush()` as replacement characters, matching the ByteFallback decoder's
/// own behaviour for invalid byte sequences.
///
/// The U+FFFD tail is streamed exactly once, as the `flush` return (the final
/// end-of-stream delta), never as a mid-stream `on_token` chunk. A streaming
/// client that accumulates deltas therefore ends up byte-identical to the
/// non-streaming `result.text` (issue #633 flush-return fix).
#[test]
fn byte_fallback_incomplete_sequence_flushed_at_end_of_stream() {
    // Token 5 = <0xE5>: alone, this is an incomplete UTF-8 sequence.
    let tokenizer = MlxcelTokenizer::stub_with_byte_fallback();
    let prompt_ids: &[i32] = &[0]; // <BOS>
    let gen_ids: &[i32] = &[5]; // <0xE5> alone (incomplete)

    // Stream without the flush merged, to inspect the mid-stream on_token chunks
    // separately from the final flush delta.
    let mut state = StreamingDecodeState::new(&tokenizer, prompt_ids);
    let mut on_token_chunks = Vec::new();
    for &tok in gen_ids {
        if let Some(c) = state.on_token(tok, &tokenizer) {
            on_token_chunks.push(c);
        }
    }
    // Mid-stream, an incomplete sequence yields no chunk (nothing is emitted
    // prematurely with a replacement char).
    assert!(
        on_token_chunks.is_empty(),
        "incomplete byte-fallback must not emit a mid-stream chunk: {on_token_chunks:?}"
    );

    // The flush return carries the U+FFFD tail exactly once, so a streaming
    // client receives it (previously it was appended to result.text but never
    // streamed, dropping it from the client's accumulated text).
    let flushed = state.flush(&tokenizer);
    assert_eq!(flushed.as_deref(), Some("\u{FFFD}"));
    let result =
        state.finish_with_cache(std::time::Instant::now(), prompt_ids.len(), usize::MAX, 0);
    assert_eq!(result.text, "\u{FFFD}");
    assert_eq!(
        flushed.unwrap_or_default(),
        result.text,
        "the streamed flush delta must equal the non-streaming result text"
    );
}

/// An incomplete byte-fallback sequence immediately followed by a regular token
/// must emit the replacement character(s) for the invalid bytes AND the regular
/// token text, without dropping either.
///
/// Regression for the F1 bug where `flush_byte_fallback_buffer()` re-synced
/// `prev_decoded_len` via `safe_emit_boundary(full_text)`, which advanced past
/// the trailing regular-token text and caused `emit_regular_token()` to see
/// `safe_len <= prev_decoded_len` and return None, silently dropping it.
#[test]
fn byte_fallback_incomplete_then_regular_token_does_not_lose_text() {
    // Token 5 = <0xE5> (first byte of a 3-byte CJK sequence, alone = incomplete)
    // Token 2 = "Hello"
    let tokenizer = MlxcelTokenizer::stub_with_byte_fallback();
    let prompt_ids: &[i32] = &[0]; // <BOS>
    let gen_ids: &[i32] = &[5, 2]; // <0xE5> (incomplete) + "Hello"

    let (chunks, generated) = simulate_byte_fallback_stream(&tokenizer, prompt_ids, gen_ids);

    assert_eq!(
        generated, "\u{FFFD}Hello",
        "incomplete byte-fallback followed by a regular token must emit the regular text"
    );
    let concat: String = chunks.iter().cloned().collect();
    assert_eq!(
        concat, generated,
        "concatenated streaming chunks must equal the final generated text"
    );
}

/// Verify that `token_piece` correctly identifies byte-fallback tokens and
/// returns `None` for regular tokens in the stub tokenizer.
#[test]
fn token_piece_identifies_byte_fallback_tokens() {
    let tokenizer = MlxcelTokenizer::stub_with_byte_fallback();

    // Byte-fallback tokens must return their piece strings.
    assert_eq!(tokenizer.token_piece(5), Some("<0xE5>".to_string()));
    assert_eq!(tokenizer.token_piece(6), Some("<0x8F>".to_string()));
    assert_eq!(tokenizer.token_piece(7), Some("<0xAB>".to_string()));
    assert_eq!(tokenizer.token_piece(12), Some("<0x61>".to_string()));

    // Regular tokens return their piece strings (not None).
    assert_eq!(tokenizer.token_piece(2), Some("Hello".to_string()));

    // Out-of-vocabulary ID returns None.
    assert_eq!(tokenizer.token_piece(9999), None);
}

/// `run_core_thread_or_abort` runs a non-panicking body to completion and lets
/// it observe its side effects, behaving as a transparent wrapper on the happy
/// path (issue #375).
///
/// The abort path (a panicking body calls `std::process::abort()`) cannot be
/// exercised in-process: `abort` terminates the whole test runner, so a panic
/// test here would kill every other test. It is verified manually instead, by
/// forcing a panic on a core worker thread in a release build and observing the
/// process exit with the "aborting to preserve fail-fast" log line rather than
/// a hung server. A subprocess re-exec harness could assert the abort, but the
/// added flakiness is not worth it for a one-line `process::abort`.
#[test]
fn run_core_thread_or_abort_runs_body_to_completion() {
    use std::cell::Cell;

    let ran = Cell::new(false);
    let mut returned = 0u32;
    run_core_thread_or_abort("test-core-thread", || {
        ran.set(true);
        returned = 7;
    });

    assert!(ran.get(), "the non-panicking body must run to completion");
    assert_eq!(
        returned, 7,
        "side effects of the body must be observable after the wrapper returns"
    );
}

/// A body that returns a recoverable `Err` must not abort: the value is
/// forwarded unchanged to the caller. Only a panic triggers the abort; a
/// normal return, including `Err`, is not a panic.
#[test]
fn run_core_thread_or_abort_forwards_err_without_aborting() {
    let result: Result<(), &str> = run_core_thread_or_abort("test-err-fwd", || Err("recoverable"));
    assert_eq!(
        result,
        Err("recoverable"),
        "a recoverable Err return must be forwarded, not treated as a panic"
    );
}

// ── resolve_end_of_turn_token_id tests ───────────────────────────────────────

/// Build a minimal HuggingFace tokenizer stub that has exactly one added
/// special token acting as the end-of-turn marker.  The model vocabulary
/// intentionally contains only ASCII letter tokens so that encoding either
/// Gemma EOT candidate through the BPE path always produces multiple (or
/// zero) pieces, preventing a false-positive from the SentencePiece/Tiktoken
/// fallback branch.
fn stub_eot_tokenizer(eot_content: &str, eot_id: u32) -> MlxcelTokenizer {
    let json = format!(
        r#"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {{"id": {eot_id}, "content": "{eot_content}", "single_word": false,
                  "lstrip": false, "rstrip": false, "normalized": false, "special": true}}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {{
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {{"a": 0, "b": 1, "{eot_content}": {eot_id}}},
                "merges": []
            }}
        }}"#
    );
    let tokenizer = tokenizers::Tokenizer::from_bytes(json.as_bytes())
        .expect("failed to build stub EOT tokenizer");
    MlxcelTokenizer::HuggingFace(tokenizer)
}

/// Build a minimal HuggingFace tokenizer stub with no EOT-style added tokens
/// and a small ASCII vocabulary.  Used to exercise the `None` path in
/// `resolve_end_of_turn_token_id` for models whose tokenizer carries neither
/// `<end_of_turn>` nor `<turn|>`.
fn stub_tokenizer_no_eot() -> MlxcelTokenizer {
    let json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": {"a": 0, "b": 1},
            "merges": []
        }
    }"#;
    let tokenizer = tokenizers::Tokenizer::from_bytes(json.as_bytes())
        .expect("failed to build stub no-EOT tokenizer");
    MlxcelTokenizer::HuggingFace(tokenizer)
}

/// Gemma 4 uses `"<turn|>"` (id 106) as its end-of-turn marker instead of
/// `"<end_of_turn>"`.  Before PR #440 `resolve_end_of_turn_token_id` only
/// looked up `"<end_of_turn>"` and returned `None` for Gemma 4 tokenizers,
/// causing the audio block to fall back to a model-turn insertion and
/// producing 0 output tokens.  This test guards that regression: a tokenizer
/// that has `"<turn|>"` but not `"<end_of_turn>"` must return `Some(106)`.
#[test]
fn resolve_end_of_turn_id_handles_gemma4_turn_marker() {
    // Gemma 4 tokenizer: "<turn|>" = id 106, no "<end_of_turn>" anywhere.
    let tokenizer = stub_eot_tokenizer("<turn|>", 106);
    assert_eq!(
        resolve_end_of_turn_token_id(&tokenizer),
        Some(106),
        "Gemma 4 tokenizer must resolve <turn|> (id 106) as the end-of-turn id"
    );
}

/// Gemma 2 and Gemma 3 tokenizers carry `"<end_of_turn>"` as the EOT marker.
/// `resolve_end_of_turn_token_id` must find it via `token_to_id` before even
/// reaching the `"<turn|>"` candidate, so the returned id matches the token's
/// entry in the added-tokens table.
#[test]
fn resolve_end_of_turn_id_handles_gemma23_end_of_turn_marker() {
    // Gemma 2/3 tokenizer: "<end_of_turn>" = id 107.
    let tokenizer = stub_eot_tokenizer("<end_of_turn>", 107);
    assert_eq!(
        resolve_end_of_turn_token_id(&tokenizer),
        Some(107),
        "Gemma 2/3 tokenizer must resolve <end_of_turn> (id 107) as the end-of-turn id"
    );
}

/// For models whose tokenizer contains neither `"<end_of_turn>"` nor
/// `"<turn|>"` as a registered token, `resolve_end_of_turn_token_id` must
/// return `None`.  The caller keeps its own fallback (insert before the last
/// token) in that case.
#[test]
fn resolve_end_of_turn_id_returns_none_when_no_marker_present() {
    // Minimal tokenizer with no EOT-style tokens: neither candidate is in the
    // vocabulary or added-tokens table, and encoding either marker through the
    // BPE path produces zero or multiple pieces, so the fallback also yields None.
    let tokenizer = stub_tokenizer_no_eot();
    assert_eq!(
        resolve_end_of_turn_token_id(&tokenizer),
        None,
        "a tokenizer without <end_of_turn> or <turn|> must return None"
    );
}

/// Nemotron-H Nano Omni uses a ChatML template that closes every turn with
/// `"<|im_end|>"` (id 151 in the released 30B checkpoint).  A tokenizer that
/// registers only `"<|im_end|>"` and no Gemma marker must resolve to that id,
/// because `"<|im_end|>"` is the last candidate in `EOT_CANDIDATES` and is
/// reached after both Gemma entries return `None`.
#[test]
fn resolve_end_of_turn_id_handles_chatml_im_end_marker() {
    // Nemotron tokenizer stub: "<|im_end|>" = id 151, no Gemma markers.
    let tokenizer = stub_eot_tokenizer("<|im_end|>", 151);
    assert_eq!(
        resolve_end_of_turn_token_id(&tokenizer),
        Some(151),
        "Nemotron tokenizer must resolve <|im_end|> (id 151) as the end-of-turn id"
    );
}

/// Build a minimal HuggingFace tokenizer stub with exactly two added special
/// tokens.  Used to verify candidate ordering in
/// `resolve_end_of_turn_token_id`: when the vocabulary contains both a Gemma
/// marker and `"<|im_end|>"`, the function must return the first match in
/// `EOT_CANDIDATES`, which is the Gemma one.
fn stub_two_eot_tokenizer(
    first_content: &str,
    first_id: u32,
    second_content: &str,
    second_id: u32,
) -> MlxcelTokenizer {
    let json = format!(
        r#"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {{"id": {first_id}, "content": "{first_content}", "single_word": false,
                  "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
                {{"id": {second_id}, "content": "{second_content}", "single_word": false,
                  "lstrip": false, "rstrip": false, "normalized": false, "special": true}}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {{
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {{"a": 0, "b": 1, "{first_content}": {first_id}, "{second_content}": {second_id}}},
                "merges": []
            }}
        }}"#
    );
    let tokenizer = tokenizers::Tokenizer::from_bytes(json.as_bytes())
        .expect("failed to build stub two-token EOT tokenizer");
    MlxcelTokenizer::HuggingFace(tokenizer)
}

/// When a tokenizer contains both `"<end_of_turn>"` (Gemma) and `"<|im_end|>"`
/// (ChatML), `resolve_end_of_turn_token_id` must return the Gemma marker
/// because it appears first in `EOT_CANDIDATES`.  This guards against a future
/// ordering change that would regress the Gemma audio path on any tokenizer
/// that also happens to define `"<|im_end|>"`.
#[test]
fn resolve_end_of_turn_id_prefers_gemma_over_chatml() {
    // Tokenizer with both markers: Gemma "<end_of_turn>" = id 107, ChatML "<|im_end|>" = id 151.
    let tokenizer = stub_two_eot_tokenizer("<end_of_turn>", 107, "<|im_end|>", 151);
    assert_eq!(
        resolve_end_of_turn_token_id(&tokenizer),
        Some(107),
        "<end_of_turn> must win over <|im_end|> when both are present (candidate order)"
    );
}

// -- resolve_xtc_newline_token_ids (XTC special-token allowlist) --

/// Minimal HF tokenizer stub whose vocab is the same ASCII `"a"`/`"b"` pair as
/// [`stub_tokenizer_no_eot`] plus a literal single-character newline entry.
/// Used to exercise the single-token case of `resolve_xtc_newline_token_ids`.
fn stub_tokenizer_with_newline() -> MlxcelTokenizer {
    let json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": {"a": 0, "b": 1, "\n": 2},
            "merges": []
        }
    }"#;
    let tokenizer = tokenizers::Tokenizer::from_bytes(json.as_bytes())
        .expect("failed to build stub newline tokenizer");
    MlxcelTokenizer::HuggingFace(tokenizer)
}

/// A byte-level BPE tokenizer whose vocabulary contains the bare `"\n"`
/// character resolves it to that single id, mirroring how most
/// production tokenizers (GPT-2/Llama-style) represent a newline as one
/// token.
#[test]
fn resolve_xtc_newline_token_ids_finds_single_token_newline() {
    let tokenizer = stub_tokenizer_with_newline();
    assert_eq!(resolve_xtc_newline_token_ids(&tokenizer), vec![2]);
}

/// A tokenizer whose vocabulary has no entry for `"\n"` (and no `unk_token`
/// fallback) must contribute nothing to the XTC allowlist rather than
/// panicking or aborting model load.
#[test]
fn resolve_xtc_newline_token_ids_empty_when_newline_not_in_vocab() {
    let tokenizer = stub_tokenizer_no_eot();
    assert_eq!(resolve_xtc_newline_token_ids(&tokenizer), Vec::<i32>::new());
}

// -- Qwen-VL video timing hand-off (#3234) -----------------------------------

/// A `QwenVlRuntime` that records the per-video timing the shared media helper
/// hands it and returns a placeholder embedding. `video_timestamps` selects
/// the family layout the way the real runtimes do: `false` is the flat run of
/// Qwen2.5-VL, `true` the per-group timestamped runs of Qwen3-VL.
struct TimingRecordingQwenRuntime {
    processor: crate::vision::processors::qwen2_vl::Qwen2VLProcessor,
    video_timestamps: bool,
    seen_second_per_grid: std::cell::RefCell<Vec<Vec<f32>>>,
}

impl TimingRecordingQwenRuntime {
    fn new(video_timestamps: bool) -> Self {
        Self {
            processor: crate::vision::processors::qwen2_vl::Qwen2VLProcessor::new(14, 2, 2),
            video_timestamps,
            seen_second_per_grid: std::cell::RefCell::new(Vec::new()),
        }
    }
}

impl crate::qwen_vl::QwenVlRuntime for TimingRecordingQwenRuntime {
    fn prompt_info(&self) -> crate::qwen_vl::QwenVlmPromptInfo<'_> {
        crate::qwen_vl::QwenVlmPromptInfo {
            processor: &self.processor,
            spatial_merge_size: 2,
            vision_start_token_id: 28,
            image_token_id: 29,
            video_token_id: 30,
            video_timestamps: self.video_timestamps,
        }
    }

    fn input_embeddings(
        &self,
        _input_ids: &mlxcel_core::MlxArray,
        _pixel_values: &mlxcel_core::MlxArray,
        _grid_thw: &[(i32, i32, i32)],
    ) -> crate::vision::merge::InputEmbeddings {
        crate::vision::merge::InputEmbeddings {
            inputs_embeds: mlxcel_core::from_slice_f32(&[0.0], &[1, 1, 1]),
            attention_mask_4d: None,
        }
    }

    fn input_embeddings_with_video_timing(
        &self,
        input_ids: &mlxcel_core::MlxArray,
        pixel_values: &mlxcel_core::MlxArray,
        grid_thw: &[(i32, i32, i32)],
        video_second_per_grid: &[f32],
        _cache_key: Option<&crate::vision::feature_cache::CacheKey>,
        _caches: Option<&crate::vision::feature_cache::ModelVisionCaches>,
    ) -> anyhow::Result<crate::vision::merge::InputEmbeddings> {
        self.seen_second_per_grid
            .borrow_mut()
            .push(video_second_per_grid.to_vec());
        Ok(self.input_embeddings(input_ids, pixel_values, grid_thw))
    }

    fn clear_pending_media_state(&self) {}
}

/// `sampled_frames` frames kept, evenly spaced, from a `total_frames` clip.
fn sampled_clip(
    sampled_frames: usize,
    total_frames: usize,
    source_fps: f64,
) -> crate::multimodal::video::SampledVideo {
    let step = total_frames / sampled_frames;
    crate::multimodal::video::SampledVideo {
        frames: (0..sampled_frames)
            .map(|_| DynamicImage::new_rgb8(56, 56))
            .collect(),
        frame_indices: (0..sampled_frames).map(|frame| frame * step).collect(),
        source_fps,
        total_frames,
    }
}

/// `second_per_grid` is `temporal_patch_size / sampled fps`, from the rate the
/// sampler achieved. A family with per-group timestamps gets none.
#[test]
fn qwen_vl_video_second_per_grid_uses_the_sampled_rate() {
    // 8 of 120 frames at 30 fps is 2 fps, so one 2-frame grid spans 1 s; 16 of
    // the same clip (a `num_frames` request) is 4 fps and 0.5 s.
    let clips = [sampled_clip(8, 120, 30.0), sampled_clip(16, 120, 30.0)];
    assert_eq!(
        super::qwen_vl_video_second_per_grid(false, 2, &clips).unwrap(),
        Some(vec![1.0, 0.5])
    );
    assert_eq!(
        super::qwen_vl_video_second_per_grid(true, 2, &clips).unwrap(),
        None
    );

    // A clip with no usable rate is an error for the timed family only.
    let unusable = [sampled_clip(8, 120, 0.0)];
    let error = super::qwen_vl_video_second_per_grid(false, 2, &unusable)
        .unwrap_err()
        .to_string();
    assert!(error.contains("Qwen-VL video 0"), "got: {error}");
    assert_eq!(
        super::qwen_vl_video_second_per_grid(true, 2, &unusable).unwrap(),
        None
    );
}

/// The video path both `mlxcel generate --video` and a server `video_url`
/// request take (`prepare_qwen_vl_video_embeddings`, past the ffmpeg decode)
/// hands the runtime one `second_per_grid` per clip for the flat Qwen2.5-VL
/// layout and none for the timestamped Qwen3-VL layout.
#[test]
fn prepare_qwen_vl_video_embeddings_passes_timing_for_qwen25_and_none_for_qwen3() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let tokenizer = MlxcelTokenizer::stub_with_byte_fallback();

    // Qwen2.5-VL layout: two clips sampled at 2 fps and 4 fps.
    let qwen25 = TimingRecordingQwenRuntime::new(false);
    let mut prompt_tokens = vec![1, 2, 3];
    super::qwen_vl_embeddings_from_sampled_videos(
        &qwen25,
        &tokenizer,
        &mut prompt_tokens,
        &[],
        vec![sampled_clip(8, 120, 30.0), sampled_clip(16, 120, 30.0)],
    )
    .expect("the flat layout prepares");
    assert_eq!(
        *qwen25.seen_second_per_grid.borrow(),
        vec![vec![1.0_f32, 0.5]],
        "Qwen2.5-VL must receive temporal_patch_size / sampled fps per clip"
    );
    assert!(
        prompt_tokens.iter().filter(|&&token| token == 30).count() > 2,
        "the video placeholders were expanded, got {prompt_tokens:?}"
    );

    // Qwen3-VL layout: time is in the `<t seconds>` markers, not the positions.
    let qwen3 = TimingRecordingQwenRuntime::new(true);
    let mut prompt_tokens = vec![1, 2, 3];
    super::qwen_vl_embeddings_from_sampled_videos(
        &qwen3,
        &tokenizer,
        &mut prompt_tokens,
        &[],
        vec![sampled_clip(8, 120, 30.0)],
    )
    .expect("the timestamped layout prepares");
    assert_eq!(
        *qwen3.seen_second_per_grid.borrow(),
        vec![Vec::<f32>::new()],
        "a timestamped family must not receive positional video timing"
    );
}

/// The request-to-key path for the vision feature cache (#3265): the per-image
/// key the server hands the runtime must partition on the request's
/// soft-token budget, and that budget is what `detail` resolves to. The
/// hash-level partition is pinned in `feature_cache.rs`; this pins the path
/// from the request's `detail` through `resolve_request_image_soft_tokens`.
#[test]
fn vision_cache_keys_partition_on_detail() {
    use crate::server::types::request::{ImageUrl, resolve_request_image_soft_tokens};

    let image = encode_png_bytes();
    let key_for = |detail: Option<&str>| {
        let mut part = ImageUrl::new("data:image/png;base64,AAAA");
        part.detail = detail.map(str::to_string);
        let budget = resolve_request_image_soft_tokens(&[part]).expect("valid detail");
        let keys = vision_cache_keys(std::slice::from_ref(&image), budget);
        assert_eq!(keys.len(), 1);
        keys.into_iter()
            .next()
            .unwrap()
            .expect("server keys are explicit")
    };

    let low = key_for(Some("low"));
    let high = key_for(Some("high"));
    let none = key_for(None);
    assert_ne!(
        low, high,
        "detail low and high must not share a cache entry"
    );
    assert_ne!(
        low, none,
        "detail low and no detail must not share a cache entry"
    );
    assert_ne!(
        high, none,
        "detail high and no detail must not share a cache entry"
    );
    // `auto` asks for the checkpoint default, which is what no detail means.
    assert_eq!(key_for(Some("auto")), none);
    // The key is a function of the image bytes too.
    let other = vision_cache_keys(&[b"other".to_vec()], None);
    assert_ne!(other[0].clone().unwrap(), none);
}

#[test]
fn budget_above_the_default_model_context_warns_once_per_worker() {
    use std::sync::atomic::AtomicBool;

    use super::warn_budget_above_model_context_once;

    let warned = AtomicBool::new(false);
    assert!(!warn_budget_above_model_context_once(
        &warned,
        Some(4097),
        1024,
        Some(1024),
        4
    ));
    assert!(!warn_budget_above_model_context_once(
        &warned,
        Some(4096),
        0,
        Some(1024),
        4
    ));
    assert!(!warn_budget_above_model_context_once(
        &warned,
        Some(4097),
        0,
        None,
        4
    ));
    assert!(warn_budget_above_model_context_once(
        &warned,
        Some(4097),
        0,
        Some(1024),
        4
    ));
    assert!(!warn_budget_above_model_context_once(
        &warned,
        Some(4097),
        0,
        Some(1024),
        4
    ));
    assert!(warn_budget_above_model_context_once(
        &AtomicBool::new(false),
        Some(4097),
        0,
        Some(1024),
        4
    ));
}

/// Unified budgeting shares one context across the slots, so the startup plan
/// sizes slabs for the total divided by the batch. Planned per slot at the
/// whole window, `--kv-unified --parallel 64 --ctx-size 131072` asked 408 GiB
/// of slabs on a B200 and the worker refused to start.
#[test]
fn unified_budgeting_plans_the_shared_context_once() {
    use super::unified_plan_ctx;
    assert_eq!(unified_plan_ctx(true, Some(131_072), 64), Some(2048));
    assert_eq!(unified_plan_ctx(true, Some(1000), 3), Some(334));
    assert_eq!(unified_plan_ctx(true, None, 64), None);
    // Split windows already carry the per-slot cap.
    assert_eq!(unified_plan_ctx(false, Some(2048), 64), Some(2048));
    assert_eq!(unified_plan_ctx(false, None, 64), None);
}

#[test]
fn model_context_window_is_read_once_across_idle_wakes() {
    use std::sync::atomic::{AtomicBool, Ordering};
    for context in [Some(1024), None] {
        let warned = AtomicBool::new(false);
        let window = std::cell::OnceCell::new();
        let mut reads = 0;
        for _ in 0..3 {
            super::check_worker_budget(
                &window,
                || {
                    reads += 1;
                    context
                },
                &warned,
                Some(4096),
                0,
                4,
            );
        }
        assert_eq!(reads, 1);
        assert!(!warned.load(Ordering::Relaxed));
    }
}

/// A server follows a precision entry only where every forward of the target
/// can (issue #4593).
#[test]
fn a_worker_that_cannot_always_follow_a_precision_entry_never_starts_one() {
    use super::super::super::speculative_dispatch::SpeculativeDispatch;
    use super::precision_blocker;
    use crate::cli::draft_block_policy::BlockSizeSource;
    let dflash = SpeculativeDispatch::DFlash {
        draft_model_path: "/tmp/d".into(),
        block_size: 4,
        block_size_source: BlockSizeSource::Override,
        user_requested_explicit_kind: false,
    };
    let mtp = SpeculativeDispatch::Mtp {
        draft_model_path: "/tmp/d".into(),
        block_size: 4,
        block_size_source: BlockSizeSource::Override,
        user_requested_explicit_kind: false,
    };
    let lookup = SpeculativeDispatch::PromptLookup {
        config: Default::default(),
        max_batch: 1,
    };
    let full = SpeculativeDispatch::FullModel {
        draft_model_path: "/tmp/d".into(),
        block_size: 4,
        block_size_source: BlockSizeSource::Override,
        user_requested_explicit_kind: false,
        max_batch: 1,
    };
    assert!(precision_blocker(false, false, &full).is_some());
    let none = SpeculativeDispatch::Disabled;
    assert_eq!(precision_blocker(false, false, &none), None);
    assert_eq!(precision_blocker(false, false, &lookup), None);
    assert!(precision_blocker(true, false, &none).is_some());
    assert!(precision_blocker(false, true, &none).is_some());
    assert!(precision_blocker(false, false, &mtp).is_some());
    assert!(precision_blocker(false, false, &dflash).is_some());
}

/// A selection looked up with fp8 KV goes exactly when the worker then settles
/// on fp16 (issue #4593).
#[test]
fn an_fp8_selection_goes_when_the_worker_settles_on_other_kv() {
    use crate::cli::kv_fp8::decide_paged_fp8;
    use mlxcel_core::autotune::precision::KvStorage;
    use mlxcel_core::cache::KVCacheMode;
    let fp8 = KVCacheMode::Fp8E4m3;
    for in_pool in [false, true] {
        let settled = decide_paged_fp8(true, in_pool, false, false, None, 4);
        assert_eq!(super::fp8_kv_declined(fp8, false, in_pool), !settled.apply);
        // Any other storage is what the lookup already named.
        assert!(!super::fp8_kv_declined(fp8, true, in_pool));
        assert!(!super::fp8_kv_declined(KVCacheMode::Fp16, false, in_pool));
    }
    assert_ne!(
        KvStorage::resolve(fp8, &Default::default()),
        KvStorage::resolve(KVCacheMode::Fp16, &Default::default())
    );
}

/// The lookup sees the adapters exactly as the load fuses them.
#[test]
fn precision_lookup_names_the_adapters_the_load_fuses() {
    use crate::lora::LoraAdapterSpec;
    let spec = |path: &str, scale, apply| LoraAdapterSpec {
        path: path.into(),
        scale,
        apply,
    };
    let specs = [
        spec("b", 0.5, true),
        spec("off", 1.0, false),
        spec("a", 2.0, true),
    ];
    let seen = |adapter: Option<&str>, specs: &[LoraAdapterSpec]| -> Vec<(String, f32)> {
        super::fused_adapters(adapter.map(std::path::Path::new), specs)
            .into_iter()
            .map(|a| (a.path.display().to_string(), a.scale))
            .collect()
    };
    assert_eq!(
        seen(None, &specs),
        [("b".to_string(), 0.5), ("a".to_string(), 2.0)]
    );
    // The single-adapter channel wins, as in the load.
    assert_eq!(seen(Some("one"), &specs), [("one".to_string(), 1.0)]);
    assert!(seen(None, &[]).is_empty());
}
