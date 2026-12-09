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

//! Legacy `/v1/completions` logprobs keys for tokens holding part of a
//! multi-byte character (#3836).

use mlxcel_core::sampling::TokenLogprobData;

use super::{build_completion_logprobs, build_single_token_completion_logprobs};
use crate::tokenizer::MlxcelTokenizer;

/// The first byte of U+1F600 sampled, with three other partial-character
/// candidates and one ASCII candidate among the alternatives. In the stub
/// vocabulary a token id is its byte value.
fn emoji_lead_byte() -> TokenLogprobData {
    TokenLogprobData {
        token_id: 0xF0,
        logprob: -0.1,
        top_alternatives: vec![(0xF0, -0.1), (0x9F, -0.5), (0xE2, -1.0), (0x61, -2.0)],
    }
}

#[test]
fn partial_character_alternatives_keep_one_key_each_non_streaming() {
    let tokenizer = MlxcelTokenizer::stub_all_byte_fallback();
    let lp = build_completion_logprobs(&tokenizer, &[emoji_lead_byte()], 4, "");
    let top = lp.top_logprobs[0].as_ref().expect("top_logprobs requested");
    assert_eq!(top.len(), 4, "one entry per alternative: {top:?}");
    assert_eq!(top.get("bytes:\\xf0"), Some(&-0.1));
    assert_eq!(top.get("bytes:\\x9f"), Some(&-0.5));
    assert_eq!(top.get("bytes:\\xe2"), Some(&-1.0));
    assert_eq!(top.get("a"), Some(&-2.0));
    assert_eq!(lp.tokens, vec!["bytes:\\xf0".to_string()]);
    assert_eq!(top.get(&lp.tokens[0]), Some(&lp.token_logprobs[0]));
}

#[test]
fn partial_character_alternatives_keep_one_key_each_streaming() {
    let tokenizer = MlxcelTokenizer::stub_all_byte_fallback();
    let lp = build_single_token_completion_logprobs(&tokenizer, &emoji_lead_byte(), 4, 0);
    let top = lp.top_logprobs[0].as_ref().expect("top_logprobs requested");
    assert_eq!(top.len(), 4, "one entry per alternative: {top:?}");
    assert_eq!(top.get("bytes:\\x9f"), Some(&-0.5));
    assert_eq!(lp.tokens, vec!["bytes:\\xf0".to_string()]);
    assert_eq!(top.get(&lp.tokens[0]), Some(&lp.token_logprobs[0]));
}

#[test]
fn top_k_still_caps_the_alternatives() {
    let tokenizer = MlxcelTokenizer::stub_all_byte_fallback();
    let lp = build_completion_logprobs(&tokenizer, &[emoji_lead_byte()], 2, "");
    let top = lp.top_logprobs[0].as_ref().expect("top_logprobs requested");
    assert_eq!(top.len(), 2);
    assert!(top.contains_key("bytes:\\xf0") && top.contains_key("bytes:\\x9f"));
}

/// Whole-character tokens keep their decoded text as the key and in `tokens`.
#[test]
fn whole_character_tokens_keep_their_text() {
    let tokenizer = MlxcelTokenizer::stub_all_byte_fallback();
    let lp_data = TokenLogprobData {
        token_id: 256,
        logprob: -0.2,
        top_alternatives: vec![(256, -0.2), (257, -1.5)],
    };
    let lp = build_completion_logprobs(&tokenizer, &[lp_data], 2, "Hello");
    let top = lp.top_logprobs[0].as_ref().expect("top_logprobs requested");
    assert_eq!(lp.tokens, vec!["Hello".to_string()]);
    assert_eq!(top.get("Hello"), Some(&-0.2));
    assert_eq!(top.get("world"), Some(&-1.5));
}

/// Alternatives arrive in descending probability, so a key two candidates
/// still share keeps the first, highest logprob in both builders.
#[test]
fn a_shared_key_keeps_the_highest_logprob() {
    let tokenizer = MlxcelTokenizer::stub_all_byte_fallback();
    let lp_data = TokenLogprobData {
        token_id: 0x61,
        logprob: -0.5,
        top_alternatives: vec![(0x61, -0.5), (0x61, -3.0)],
    };
    let full = build_completion_logprobs(&tokenizer, std::slice::from_ref(&lp_data), 2, "a");
    assert_eq!(full.top_logprobs[0].as_ref().unwrap().get("a"), Some(&-0.5));
    let chunk = build_single_token_completion_logprobs(&tokenizer, &lp_data, 2, 0);
    assert_eq!(
        chunk.top_logprobs[0].as_ref().unwrap().get("a"),
        Some(&-0.5)
    );
}

/// The `text_offset` of a split character still comes from the token's raw
/// bytes, not from the width of its `bytes:` key (#3801).
#[test]
fn bytes_keys_leave_text_offsets_unchanged() {
    let tokenizer = MlxcelTokenizer::stub_all_byte_fallback();
    let lp_data: Vec<TokenLogprobData> = [0x61, 0xF0, 0x9F, 0x98, 0x80, 0x62]
        .iter()
        .map(|&id| TokenLogprobData {
            token_id: id,
            logprob: -0.5,
            top_alternatives: Vec::new(),
        })
        .collect();
    let lp = build_completion_logprobs(&tokenizer, &lp_data, 0, "a\u{1F600}b");
    assert_eq!(lp.text_offset, vec![0, 1, 1, 1, 1, 5]);
    assert_eq!(lp.tokens[1], "bytes:\\xf0");
    assert_eq!(lp.tokens[5], "b");
}
