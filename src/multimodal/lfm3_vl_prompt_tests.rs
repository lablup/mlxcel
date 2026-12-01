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

use super::*;

// Token ids from the checkpoint's own `tokenizer.json`
// (dependencies of the released `LiquidAI/LFM3-VL-2B` a.k.a. the -MLX-8bit
// conversion; identical vocabulary). Committed so the expansion is checked
// against real tokenizer output, not a hand-made map.
const VISION_START: i32 = 125_009;
const VISION_END: i32 = 125_010;
const VIDEO: i32 = 125_029;
const IMAGE: i32 = 125_030;
const TIMESTAMP_0_0: [i32; 6] = [36, 24, 22, 24, 11943, 38];
const TIMESTAMP_0_2: [i32; 6] = [36, 24, 22, 26, 11943, 38];

fn tokenizer_encode(text: &str) -> Result<Vec<i32>> {
    let ids = match text {
        "<0.0 seconds>" => TIMESTAMP_0_0.to_vec(),
        "<0.2 seconds>" => TIMESTAMP_0_2.to_vec(),
        other => bail!("unexpected timestamp text {other:?} in test"),
    };
    Ok(ids)
}

#[test]
fn one_image_prompt_matches_the_checkpoint_tokenizer_fixture() {
    // The template emits `<|vision_start|><|image|><|vision_end|>`; a 4x4
    // patch grid with merge size 2 expands the single placeholder to 4 rows.
    let mut tokens = vec![VISION_START, IMAGE, VISION_END];
    let stats = expand_lfm3_vl_image_tokens(&mut tokens, IMAGE, &[(1, 4, 4)], 2).unwrap();
    assert_eq!(stats.image_blocks, 1);
    assert_eq!(stats.total_image_tokens, 4);
    assert_eq!(
        tokens,
        vec![VISION_START, IMAGE, IMAGE, IMAGE, IMAGE, VISION_END]
    );
}

#[test]
fn one_video_prompt_matches_the_checkpoint_tokenizer_fixture() {
    let mut tokens = vec![VISION_START, VIDEO, VISION_END];
    let seconds = vec![vec![1.0 / 30.0, 5.0 / 30.0]];
    let stats = expand_lfm3_vl_video_tokens(
        &mut tokens,
        VIDEO,
        VISION_START,
        VISION_END,
        2,
        &[(2, 4, 4)],
        &seconds,
        tokenizer_encode,
    )
    .unwrap();
    assert_eq!(stats.video_blocks, 1);
    assert_eq!(stats.total_video_tokens, 8);
    let mut expected = vec![VISION_START];
    expected.extend(TIMESTAMP_0_0);
    expected.push(VISION_START);
    expected.extend([VIDEO; 4]);
    expected.push(VISION_END);
    expected.extend(TIMESTAMP_0_2);
    expected.push(VISION_START);
    expected.extend([VIDEO; 4]);
    expected.push(VISION_END);
    expected.push(VISION_END);
    assert_eq!(tokens, expected);
}

#[test]
fn image_placeholder_count_mismatches_name_both_counts() {
    let mut too_many = vec![IMAGE, IMAGE];
    let err = expand_lfm3_vl_image_tokens(&mut too_many, IMAGE, &[(1, 4, 4)], 2).unwrap_err();
    assert!(
        err.to_string().contains("more <|image|> placeholders"),
        "{err}"
    );
    let mut too_few = vec![IMAGE];
    let err =
        expand_lfm3_vl_image_tokens(&mut too_few, IMAGE, &[(1, 4, 4), (1, 4, 4)], 2).unwrap_err();
    let message = err.to_string();
    assert!(message.contains("placeholder(s)"), "{message}");
    assert!(message.contains("2 image(s)"), "{message}");
}

#[test]
fn video_placeholder_count_and_timing_mismatches_are_errors() {
    let mut too_few = vec![VIDEO];
    let err = expand_lfm3_vl_video_tokens(
        &mut too_few,
        VIDEO,
        VISION_START,
        VISION_END,
        2,
        &[(2, 4, 4), (2, 4, 4)],
        &[vec![0.0, 0.2], vec![0.0, 0.2]],
        tokenizer_encode,
    )
    .unwrap_err();
    assert!(err.to_string().contains("2 video(s)"), "{err}");

    let mut tokens = vec![VIDEO];
    let err = expand_lfm3_vl_video_tokens(
        &mut tokens,
        VIDEO,
        VISION_START,
        VISION_END,
        2,
        &[(2, 4, 4)],
        &[vec![0.0]],
        tokenizer_encode,
    )
    .unwrap_err();
    assert!(err.to_string().contains("temporal group"), "{err}");
}

#[test]
fn timestamp_text_uses_one_decimal_place() {
    assert_eq!(lfm3_video_timestamp_text(0.0), "<0.0 seconds>");
    assert_eq!(lfm3_video_timestamp_text(0.166_666_666), "<0.2 seconds>");
    assert_eq!(lfm3_video_timestamp_text(1.5), "<1.5 seconds>");
}
