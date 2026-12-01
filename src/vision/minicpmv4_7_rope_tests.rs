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

const IMAGE: i32 = 248056;
const VIDEO: i32 = 248057;
const MARKERS: CanvasMarkers = CanvasMarkers {
    image_start_id: 248078,
    image_end_id: 248079,
    slice_start_id: 248088,
    slice_end_id: 248089,
    newline_id: 198,
};

fn run(ids: &[i32], grids: &[(i32, i32)], factor: usize) -> Result<(Vec<i32>, i32)> {
    let modalities = ids
        .iter()
        .map(|&id| match id {
            IMAGE => 1,
            VIDEO => 2,
            _ => 0,
        })
        .collect::<Vec<_>>();
    canvas_rope_index(ids, &modalities, grids, factor, MARKERS)
}

#[test]
fn validates_grid_count_dimensions_and_product() {
    let ids = [248078, IMAGE, IMAGE, 248079];
    for (grids, factor, expected) in [
        (vec![], 4, "span 0: 1 placeholder spans but 0 crop grids"),
        (
            vec![(8, 4), (4, 4)],
            4,
            "span 1: 1 placeholder spans but 2 crop grids",
        ),
        (
            vec![(6, 4)],
            4,
            "span 0: grid 6x4 must be positive and divisible by merge factor 4",
        ),
        (
            vec![(0, 4)],
            4,
            "span 0: grid 0x4 must be positive and divisible by merge factor 4",
        ),
        (
            vec![(4, 4)],
            4,
            "span 0: merged grid has 1 positions but placeholder span has 2 tokens",
        ),
    ] {
        assert_eq!(run(&ids, &grids, factor).unwrap_err().to_string(), expected);
    }
    assert_eq!(
        run(&ids, &[(4, 2)], 2).unwrap(),
        run(&ids, &[(8, 4)], 4).unwrap()
    );
}

// Position and delta literals below were dumped from the unmodified
// CanvasRoPE.get_rope_index in Blaizzy/mlx-vlm e928101a.
#[test]
fn thumbnail_and_two_by_two_slices() {
    let ids = [
        10, 248078, 248056, 248056, 248056, 248056, 248056, 248056, 248079, 248088, 248056, 248056,
        248089, 248088, 248056, 248056, 248089, 198, 248088, 248056, 248056, 248089, 248088,
        248056, 248056, 248089, 11,
    ];
    let grids = [(8, 12), (4, 8), (4, 8), (4, 8), (4, 8)];
    let (positions, delta) = run(&ids, &grids, 4).unwrap();
    assert_eq!(delta, -20);
    let expected = [
        [
            0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 6,
        ],
        [
            0, 0, 1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 6,
        ],
        [
            0, 0, 1, 3, 4, 1, 3, 4, 5, 1, 1, 2, 2, 3, 3, 4, 4, 5, 1, 1, 2, 2, 3, 3, 4, 4, 6,
        ],
    ];
    assert_eq!(positions, expected.concat());
}
#[test]
fn two_images_with_intervening_text() {
    let ids = [
        7, 248078, 248056, 248056, 248079, 9, 8, 248078, 248056, 248056, 248056, 248056, 248056,
        248056, 248079, 10,
    ];
    let grids = [(4, 8), (8, 12)];
    let (positions, delta) = run(&ids, &grids, 4).unwrap();
    assert_eq!(delta, -5);
    let expected = [
        [0, 1, 1, 1, 1, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 10],
        [0, 0, 1, 1, 2, 4, 5, 5, 6, 6, 6, 7, 7, 7, 8, 10],
        [0, 0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 6, 7, 8, 9, 10],
    ];
    assert_eq!(positions, expected.concat());
}
#[test]
fn adjacent_video_frames() {
    let ids = [
        248078, 248057, 248057, 248079, 248078, 248057, 248057, 248079,
    ];
    let grids = [(4, 8), (8, 4)];
    let (positions, delta) = run(&ids, &grids, 4).unwrap();
    assert_eq!(delta, -2);
    let expected = [
        [0, 0, 0, 0, 3, 3, 3, 3],
        [0, 0, 0, 1, 2, 3, 4, 5],
        [0, 0, 1, 2, 2, 3, 3, 4],
    ];
    assert_eq!(positions, expected.concat());
}
