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
fn balance_uniform_layers_two_stages() {
    let bytes = vec![100u64; 8];
    let budget = vec![1_000, 1_000];
    let (ranges, warnings) =
        balance_layers(&bytes, &budget, &[], &[], &["d0".into(), "d1".into()]).unwrap();
    assert_eq!(ranges, vec![0..4, 4..8]);
    assert!(warnings.is_empty());
}

#[test]
fn balance_variable_layers_skews_toward_heavy_stage() {
    // Front-loaded: layers 0..3 are heavy, 3..8 are cheap.
    let bytes = vec![400, 400, 400, 50, 50, 50, 50, 50];
    let budget = vec![5_000, 5_000];
    let (ranges, _) =
        balance_layers(&bytes, &budget, &[], &[], &["d0".into(), "d1".into()]).unwrap();
    // Optimal split puts heavy block on one stage, light block on the
    // other.
    assert!(ranges[0].end <= 3, "got ranges {ranges:?}");
}

#[test]
fn balance_respects_forbidden_boundaries() {
    let bytes = vec![100u64; 8];
    let budget = vec![1_000, 1_000];
    // Forbid splitting at 4 — the balancer must slide to 3 or 5.
    let (ranges, _) =
        balance_layers(&bytes, &budget, &[4], &[], &["d0".into(), "d1".into()]).unwrap();
    assert_ne!(ranges[0].end, 4);
}

#[test]
fn balance_respects_tight_budget() {
    // Total 800 bytes, one stage may hold at most 300.
    let bytes = vec![100u64; 8];
    let budget = vec![300, 1_000];
    let (ranges, _) =
        balance_layers(&bytes, &budget, &[], &[], &["d0".into(), "d1".into()]).unwrap();
    assert!(ranges[0].end <= 3);
}

#[test]
fn balance_errors_when_every_layer_exceeds_largest_budget() {
    // A single layer is 400 bytes but even the largest budget is
    // 100 bytes. No split can accommodate the heaviest single layer,
    // so the balancer rejects the request up front.
    let bytes = vec![400u64; 4];
    let budget = vec![100, 100];
    let err = balance_layers(&bytes, &budget, &[], &[], &["d0".into(), "d1".into()]).unwrap_err();
    assert!(err.to_string().contains("cannot balance"));
}

#[test]
fn balance_accommodates_one_tight_stage_with_room_on_another() {
    // Per-layer = 100 bytes, total = 800. Stage 0 has a tight 300-byte
    // budget; stage 1 has ample room at 1000 bytes. The balancer must
    // find a 3:5 or similar split that respects stage 0's cap.
    let bytes = vec![100u64; 8];
    let budget = vec![300, 1000];
    let (ranges, _) = balance_layers(&bytes, &budget, &[], &[], &["tight".into(), "roomy".into()])
        .expect("balancer must find a plan when one stage has headroom");
    assert!(ranges[0].end <= 3);
}

#[test]
fn balance_single_stage_returns_whole_model() {
    let bytes = vec![100u64; 5];
    let budget = vec![10_000];
    let (ranges, warnings) = balance_layers(&bytes, &budget, &[], &[], &["d0".into()]).unwrap();
    assert_eq!(ranges, vec![0..5]);
    assert!(warnings.is_empty());
}

#[test]
fn imbalance_warning_fires_on_forced_skew() {
    // Adjacency forces layers 0..7 to stay together; layer 7 is the
    // only option for the second stage. 1:6 split triggers the warning.
    let bytes = vec![10u64; 8];
    let budget = vec![10_000, 10_000];
    let forbidden: Vec<usize> = (1..7).collect();
    let adjacency = vec![LayerAdjacencyGroup {
        layers: 0..7,
        reason: "synthetic forced-join".into(),
    }];
    let (ranges, warnings) = balance_layers(
        &bytes,
        &budget,
        &forbidden,
        &adjacency,
        &["d0".into(), "d1".into()],
    )
    .unwrap();
    // Any split must be at boundary 7 because 1..7 is forbidden.
    assert_eq!(ranges[0].end, 7);
    assert!(!warnings.is_empty(), "expected imbalance warning");
}

#[test]
fn balance_errors_when_forbidden_boundaries_leave_no_legal_split() {
    // Two layers, two stages, boundary 1 forbidden: there is no plan.
    let err = balance_layers(
        &[1u64, 1],
        &[10, 10],
        &[1],
        &[],
        &["d0".into(), "d1".into()],
    )
    .expect_err("a forbidden sole boundary must be an error, not a cut plan");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("cannot split 2 layers into 2 stages"),
        "error should name the shape: {msg}"
    );
    assert!(
        msg.contains("stage boundaries are legal"),
        "error should name the legal boundary count: {msg}"
    );
}

#[test]
fn every_returned_boundary_is_legal() {
    // A dense forbidden set forces the search off its natural cut points;
    // whatever it returns must still respect the set.
    let bytes = vec![10u64, 10, 10, 10, 90, 10, 10, 10, 10, 10];
    let forbidden: Vec<usize> = vec![2, 3, 5, 6, 7, 8];
    let budget = vec![1_000u64, 1_000, 1_000];
    let (ranges, _) = balance_layers(
        &bytes,
        &budget,
        &forbidden,
        &[],
        &["d0".into(), "d1".into(), "d2".into()],
    )
    .unwrap();
    let boundaries: Vec<usize> = ranges.iter().skip(1).map(|r| r.start).collect();
    for b in &boundaries {
        assert!(
            !forbidden.contains(b),
            "boundary {b} is forbidden; plan was {ranges:?}"
        );
    }
    assert_eq!(ranges.first().map(|r| r.start), Some(0));
    assert_eq!(ranges.last().map(|r| r.end), Some(bytes.len()));
}

#[test]
fn uniform_split_never_returns_a_forbidden_or_out_of_range_boundary() {
    // Both 1 and 3 are one layer from the ideal cut at 2; the later wins, the
    // same tie-break the greedy search uses.
    assert_eq!(uniform_split(4, 2, &[2]), Some(vec![3]));
    assert_eq!(uniform_split(4, 2, &[1, 2, 3]), None);
    // The legal set is too small for the requested stage count.
    assert_eq!(uniform_split(3, 3, &[1]), None);
    // A split exists whenever there are enough legal boundaries: the GLM-5.2
    // fixture's {3, 4, 5, 7} leaves exactly 1, 2 and 6 for four stages. A
    // bound by layers left instead of legal boundaries left picked 2 and 6
    // first and then found nothing in (6, 7].
    assert_eq!(uniform_split(8, 4, &[3, 4, 5, 7]), Some(vec![1, 2, 6]));
    for n in 2..=12usize {
        for k in 2..=n {
            for mask in 0u32..(1 << (n - 1)) {
                let forbidden: Vec<usize> = (1..n).filter(|b| mask & (1 << (b - 1)) != 0).collect();
                let legal = n - 1 - forbidden.len();
                let split = uniform_split(n, k, &forbidden);
                assert_eq!(
                    split.is_some(),
                    legal >= k - 1,
                    "n {n} k {k} forbidden {forbidden:?}"
                );
                if let Some(splits) = split {
                    assert!(splits.windows(2).all(|w| w[0] < w[1]), "{splits:?}");
                }
            }
        }
    }
    for forbidden in [vec![], vec![2], vec![1, 3], vec![2, 4, 6]] {
        if let Some(splits) = uniform_split(8, 3, &forbidden) {
            for b in splits {
                assert!(b > 0 && b < 8, "boundary {b} out of range");
                assert!(!forbidden.contains(&b), "boundary {b} is forbidden");
            }
        }
    }
}
