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

#[test]
fn prompts_pad_to_multiples_of_80() {
    // 1, 80 and 81 real tokens.
    assert_eq!(padded_length(1, 80, 4096), 80);
    assert_eq!(padded_length(80, 80, 4096), 80);
    assert_eq!(padded_length(81, 80, 4096), 160);
    // The cap truncates and is not rounded up past.
    assert_eq!(padded_length(81, 80, 100), 100);
    assert_eq!(padded_length(5000, 80, 4096), 4096);
    assert_eq!(padded_length(4090, 80, 4096), 4096);
    assert_eq!(padded_length(4000, 80, 4096), 4000);
    // A pad multiple of 1 keeps the real length.
    assert_eq!(padded_length(37, 1, 4096), 37);
    // A one-token cap.
    assert_eq!(padded_length(81, 80, 1), 1);
}

#[test]
fn padded_tokens_sit_at_position_1() {
    assert_eq!(padding_positions(&[1, 1, 1, 0, 0]), [0, 1, 2, 1, 1]);
    assert_eq!(padding_positions(&[1]), [0]);
    assert_eq!(padding_positions(&[1, 1, 1]), [0, 1, 2]);
    assert!(padding_positions(&[]).is_empty());
    // A fully padded row (never produced, since a prompt has chat tokens).
    assert_eq!(padding_positions(&[0, 0]), [1, 1]);
}

#[test]
fn padding_positions_scale_linearly() {
    // 4096 tokens, the cap, in one pass.
    let mut mask = vec![1; 3000];
    mask.resize(4096, 0);
    let positions = padding_positions(&mask);
    assert_eq!(positions[2999], 2999);
    assert!(positions[3000..].iter().all(|&p| p == 1));
}
