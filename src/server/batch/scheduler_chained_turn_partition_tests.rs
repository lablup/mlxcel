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

//! A chained chat turn against its cold run (issue #3930).
//!
//! Turn 2 of a chat adopts turn 1's history-boundary snapshot, so it forwards
//! from turn 1's boundary, while a cold run of turn 2 splits only at chunk
//! edges and at turn 2's own boundary. Turn 1's boundary is a split point of
//! that cold plan only by coincidence, so the two runs forward different
//! pieces and may part at a near-tie token. A `--no-cache-prompt` server has
//! no boundary split at all, so it differs from a cache-enabled cold run on
//! every chat turn. These cases drive the real scheduler over the tiny
//! Gemma 3 fixture with the geometry of the Mellum report, scaled down: the
//! adopted prefix (20) lies past the first chunk edge (8) and is not a
//! multiple of it. Pinning the chunk to turn 1's boundary on both servers
//! puts the boundary on the cold grid, and the chained turn then decodes
//! exactly what the cold turn decodes.

use super::scheduler_model_owned_cache_tests::{prompt, test_store};
use super::scheduler_prompt_cache_plan_tests::{plan_scheduler, run_turn};
use super::*;
use std::ops::Range;

/// Turn 1's history (the rendering without its generation prompt).
const H1: usize = 20;
/// Turn 2's history: turn 1's history, the reply and the next user message.
const H2: usize = 30;
/// The chunk that stands in for the 2,048-token default.
const CHUNK: usize = 8;

/// The generation prompt both turns end with.
const GEN_PROMPT: [i32; 3] = [1, 2, 3];

fn turns() -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let h1 = prompt(H1);
    let mut turn1 = h1.clone();
    turn1.extend(GEN_PROMPT);
    let mut h2 = h1.clone();
    h2.extend((0..(H2 - H1) as i32).map(|i| (i + 2) % 6));
    let mut turn2 = h2.clone();
    turn2.extend(GEN_PROMPT);
    (h1, turn1, h2, turn2)
}

fn ranges(points: &[(usize, usize)]) -> Vec<Range<usize>> {
    points.iter().map(|&(a, b)| a..b).collect()
}

/// At the default-shaped chunk, the chained turn 2 forwards from turn 1's
/// boundary, which lies inside a piece of turn 2's cold plan: a different
/// partition, by construction. The cache-off server has neither boundary
/// split, so it is a third partition, and one that already differs on turn 1.
#[test]
fn a_chained_turn_is_a_different_partition_from_its_cold_run() {
    let (h1, turn1, h2, turn2) = turns();

    let mut served = plan_scheduler(test_store(), CHUNK);
    let (first, first_plan, _) = run_turn(&mut served, &turn1, Some(&h1), 1);
    assert_eq!(first.cached_tokens, 0);
    assert_eq!(
        first_plan.ranges(),
        ranges(&[(0, 8), (8, 16), (16, 20), (20, 23)])
    );
    let (hit, hit_plan, _) = run_turn(&mut served, &turn2, Some(&h2), 4);
    assert_eq!(
        hit.cached_tokens, H1,
        "turn 2 adopts turn 1's boundary snapshot"
    );
    assert_eq!(hit_plan.ranges(), ranges(&[(20, 28), (28, 30), (30, 33)]));

    let mut cold = plan_scheduler(test_store(), CHUNK);
    let (miss, miss_plan, _) = run_turn(&mut cold, &turn2, Some(&h2), 4);
    assert_eq!(miss.cached_tokens, 0);
    assert_eq!(
        miss_plan.ranges(),
        ranges(&[(0, 8), (8, 16), (16, 24), (24, 30), (30, 33)])
    );
    assert!(
        !miss_plan.split_points().contains(&H1),
        "turn 1's boundary is not a split point of turn 2's cold plan"
    );
    assert!(
        !hit_plan.reproduces(&miss_plan),
        "the chained hit forwards pieces the cold run never ran"
    );

    // `--no-cache-prompt`: no store, so no history-boundary split on either
    // turn, and turn 1 already differs from the cache-enabled server.
    let mut off = plan_scheduler(test_store(), CHUNK).with_prompt_cache(None);
    let (_, off_first, _) = run_turn(&mut off, &turn1, Some(&h1), 1);
    assert_eq!(off_first.boundary(), None);
    assert_eq!(off_first.ranges(), ranges(&[(0, 8), (8, 16), (16, 23)]));
    assert_ne!(off_first.ranges(), first_plan.ranges());
    let (off_second, off_plan, _) = run_turn(&mut off, &turn2, Some(&h2), 4);
    assert_eq!(off_second.cached_tokens, 0);
    assert_eq!(
        off_plan.ranges(),
        ranges(&[(0, 8), (8, 16), (16, 24), (24, 32), (32, 33)])
    );
    assert_ne!(off_plan.ranges(), miss_plan.ranges());
}

/// The partition-matched control: with the chunk pinned to turn 1's boundary
/// on the served and the cold scheduler alike, the donor wrote `[0..H1)` as
/// one piece, the cold run splits there, and the chained turn forwards
/// exactly the cold run's remaining pieces. Same pieces from the same state,
/// so the same tokens.
#[test]
fn a_chained_turn_reproduces_a_cold_run_when_the_chunk_lands_on_its_boundary() {
    let (h1, turn1, h2, turn2) = turns();

    let mut served = plan_scheduler(test_store(), H1);
    let (_, first_plan, _) = run_turn(&mut served, &turn1, Some(&h1), 1);
    assert_eq!(first_plan.ranges(), ranges(&[(0, 20), (20, 23)]));
    let (hit, hit_plan, _) = run_turn(&mut served, &turn2, Some(&h2), 4);
    assert_eq!(hit.cached_tokens, H1);
    assert_eq!(hit_plan.ranges(), ranges(&[(20, 30), (30, 33)]));

    let mut cold = plan_scheduler(test_store(), H1);
    let (miss, miss_plan, _) = run_turn(&mut cold, &turn2, Some(&h2), 4);
    assert_eq!(miss.cached_tokens, 0);
    assert_eq!(miss_plan.ranges(), ranges(&[(0, 20), (20, 30), (30, 33)]));
    assert!(hit_plan.reproduces(&miss_plan));
    assert_eq!(miss.generated_token_ids.len(), 4);
    assert_eq!(
        hit.generated_token_ids, miss.generated_token_ids,
        "a chained turn whose adopted prefix is a cold split point decodes what the cold run decodes"
    );
}
