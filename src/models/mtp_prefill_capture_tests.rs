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

use std::ops::Range;

use mlxcel_core::cache::LayerState;

use super::PrefillCapture;

fn ends(segments: &[(&[Range<usize>], Option<usize>)]) -> Vec<(Vec<usize>, Option<usize>)> {
    segments
        .iter()
        .map(|(ranges, point)| (ranges.iter().map(|r| r.end).collect(), *point))
        .collect()
}

/// A capture point splits the ranges into runs ending at it; a point that
/// ends no range is skipped, and the whole prompt stays covered in order.
#[test]
fn segments_end_at_capture_points_and_cover_every_range() {
    let sink = |_: usize, _: &[LayerState]| {};
    let ranges = vec![0..512, 512..700, 700..1212, 1212..1300];

    let capture = PrefillCapture::new(&[700], &sink);
    assert_eq!(
        ends(&capture.segments(&ranges)),
        vec![(vec![512, 700], Some(700)), (vec![1212, 1300], None)]
    );

    // The prompt end is a point like any other.
    let capture = PrefillCapture::new(&[700, 1300], &sink);
    assert_eq!(
        ends(&capture.segments(&ranges)),
        vec![(vec![512, 700], Some(700)), (vec![1212, 1300], Some(1300))]
    );

    // A point inside a range is not a piece boundary: nothing splits there.
    let capture = PrefillCapture::new(&[600], &sink);
    assert_eq!(
        ends(&capture.segments(&ranges)),
        vec![(vec![512, 700, 1212, 1300], None)]
    );
}
