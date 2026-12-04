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

//! Gates for set packing and the set mask.

use std::collections::HashMap;

use super::super::DecisionError;
use super::super::prompt::TokenEncoder;
use super::{full_set_mask, pack_set};
use crate::models::embedding_test_support::mlx_test_guard;

/// One token per character, ids from 5000 up.
struct ScriptedEncoder(HashMap<String, Vec<u32>>);

impl ScriptedEncoder {
    fn new(entries: &[(&str, &[u32])]) -> Self {
        Self(
            entries
                .iter()
                .map(|(text, ids)| (text.to_string(), ids.to_vec()))
                .collect(),
        )
    }

    fn plain() -> Self {
        Self::new(&[])
    }
}

impl TokenEncoder for ScriptedEncoder {
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, DecisionError> {
        if let Some(ids) = self.0.get(text) {
            return Ok(ids.clone());
        }
        Ok(text.chars().map(|c| 5000 + c as u32).collect())
    }
}

fn ids(text: &str) -> Vec<u32> {
    text.chars().map(|c| 5000 + c as u32).collect()
}

#[test]
fn three_questions_share_one_state_and_keep_their_slots() {
    let encoder = ScriptedEncoder::plain();
    let suffixes = ["S1".to_string(), "S2".to_string(), "S3".to_string()];
    let row = pack_set(&encoder, "P", &suffixes, "H").expect("packs");
    assert_eq!(row.state_len, 1);
    assert_eq!(row.groups, vec![-1, 1, 1, 2, 2, 2, 3, 3, 3]);
    assert_eq!(row.slots, vec![2, 5, 8]);
    let mut expected = ids("PS1");
    expected.extend(ids("HS2"));
    expected.extend(ids("HS3"));
    assert_eq!(
        row.ids,
        expected.into_iter().map(|id| id as i32).collect::<Vec<_>>()
    );
}

#[test]
fn the_answer_slot_is_each_questions_last_token() {
    let encoder = ScriptedEncoder::plain();
    let suffixes = ["one".to_string(), "two".to_string()];
    let row = pack_set(&encoder, "PP", &suffixes, "Q").expect("packs");
    // "PPone" is 5 tokens, "one" 3, so the state is the two P tokens. The
    // second group is "Qtwo": the header belongs to the question.
    assert_eq!(row.state_len, 2);
    assert_eq!(row.slots, vec![4, 8]);
    assert_eq!(row.groups, vec![-1, -1, 1, 1, 1, 2, 2, 2, 2]);
}

#[test]
fn a_suffix_that_does_not_open_on_a_boundary_is_an_internal_error() {
    // The suffix alone takes three tokens, but the packed prefix took one:
    // the question does not start on a token boundary.
    let encoder = ScriptedEncoder::new(&[("PAB", &[7]), ("AB", &[7, 8, 9])]);
    let error = pack_set(&encoder, "P", &["AB".to_string()], "").expect_err("no boundary");
    match error {
        DecisionError::Internal(message) => {
            assert!(message.contains("token boundary"), "{message}")
        }
        other => panic!("expected Internal, got {other:?}"),
    }
}

fn mask_values(state_len: usize, groups: &[i32]) -> (Vec<i32>, Vec<f32>) {
    let _guard = mlx_test_guard();
    let mask = full_set_mask(state_len, groups).expect("set attention");
    let shape = mlxcel_core::array_shape(&mask);
    assert_eq!(shape, vec![1, 1, groups.len() as i32, groups.len() as i32]);
    mlxcel_core::eval(&mask);
    (shape, mlxcel_core::utils::array_to_vec_f32(&mask))
}

#[test]
fn the_two_question_mask_matches_a_hand_built_matrix() {
    let groups = [-1, -1, -1, -1, 1, 1, 2, 2];
    let (_, values) = mask_values(4, &groups);
    // A state token sees every token; a question sees the state and its own
    // group, never the other question.
    let allowed = |query: usize, key: usize| query < 4 || key < 4 || groups[query] == groups[key];
    for query in 0..8 {
        for key in 0..8 {
            let value = values[query * 8 + key];
            if allowed(query, key) {
                assert_eq!(value, 0.0, "q{query} k{key} should be allowed");
            } else {
                assert_eq!(
                    value,
                    f32::NEG_INFINITY,
                    "q{query} k{key} should be blocked"
                );
            }
        }
    }
}

#[test]
fn a_one_question_row_sees_every_token() {
    // A row of one question is one group: the state and the question read each
    // other both ways, as upstream's `Sees` does under `set`.
    let (_, values) = mask_values(4, &[-1, -1, -1, -1, 1, 1]);
    assert!(values.iter().all(|value| *value == 0.0), "{values:?}");
}

#[test]
fn a_row_without_groups_has_no_mask() {
    let _guard = mlx_test_guard();
    assert!(full_set_mask(4, &[]).is_none());
    assert!(full_set_mask(5, &[-1, -1, 1]).is_none());
}
