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

use super::{DeepSeekV41PromptError, insert_deepseek_v41_image_tokens};

#[test]
fn expands_each_placeholder_to_its_own_span_length() {
    let mut tokens = vec![100000, 129264, 42, 129264, 7];
    let stats = insert_deepseek_v41_image_tokens(&mut tokens, &[4, 6], 129264).expect("expand");
    assert_eq!(stats.image_blocks, 2);
    assert_eq!(stats.total_image_tokens, 10);
    // Unchanged text stays in place around the two runs.
    assert_eq!(tokens[0], 100000);
    assert_eq!(&tokens[1..5], &[129264; 4]);
    assert_eq!(tokens[5], 42);
    assert_eq!(&tokens[6..12], &[129264; 6]);
    assert_eq!(tokens[12], 7);
    assert_eq!(tokens.len(), 3 + 10);
}

#[test]
fn mismatched_placeholder_count_is_a_named_error_and_leaves_tokens_untouched() {
    let original = vec![0, 129264, 129264, 1];
    let mut tokens = original.clone();
    let err = insert_deepseek_v41_image_tokens(&mut tokens, &[4], 129264)
        .expect_err("two placeholders for one image");
    assert_eq!(
        err,
        DeepSeekV41PromptError::MediaCardinality {
            placeholder_count: 2,
            image_count: 1,
        }
    );
    assert_eq!(tokens, original, "a failed expansion must not mutate");
}

#[test]
fn a_span_length_of_zero_is_rejected() {
    let mut tokens = vec![129264];
    assert_eq!(
        insert_deepseek_v41_image_tokens(&mut tokens, &[0], 129264).expect_err("zero span"),
        DeepSeekV41PromptError::EmptySpan
    );
}

#[test]
fn no_images_and_no_placeholders_is_a_no_op() {
    let mut tokens = vec![1, 2, 3];
    let stats = insert_deepseek_v41_image_tokens(&mut tokens, &[], 129264).expect("none");
    assert_eq!(stats.image_blocks, 0);
    assert_eq!(stats.total_image_tokens, 0);
    assert_eq!(tokens, vec![1, 2, 3]);
}
