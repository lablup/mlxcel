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

fn verdicts(table: &[(usize, Option<bool>)]) -> impl FnMut(usize) -> Option<bool> + '_ {
    move |width| {
        table
            .iter()
            .find(|(w, _)| *w == width)
            .and_then(|(_, v)| *v)
    }
}

/// Issue #4172 item 5: a width the round loop can narrow to that failed its
/// probe caps the window below it, even when the ceiling passed.
#[test]
fn a_failed_narrower_width_caps_the_window() {
    let table = [(4, Some(true)), (3, Some(false)), (2, Some(true))];
    assert_eq!(widest_exact_width(&[4, 3, 2], verdicts(&table)), Some(2));
}

#[test]
fn every_width_passing_keeps_the_ceiling() {
    let table = [(4, Some(true)), (3, Some(true)), (2, Some(true))];
    assert_eq!(widest_exact_width(&[4, 3, 2], verdicts(&table)), Some(4));
    // A single override width still needs every narrower width to pass.
    let table = [
        (2, Some(true)),
        (3, Some(true)),
        (4, Some(true)),
        (5, Some(false)),
    ];
    assert_eq!(widest_exact_width(&[5], verdicts(&table)), None);
}

#[test]
fn a_failed_two_row_block_declines_the_window() {
    let table = [(4, Some(true)), (3, Some(true)), (2, Some(false))];
    assert_eq!(widest_exact_width(&[4, 3, 2], verdicts(&table)), None);
}

/// Issue #4172 item 2: an unmeasured width (no memoized verdict) declines
/// like a failure instead of being probed.
#[test]
fn an_unmeasured_width_declines() {
    let table = [(4, Some(true)), (3, None), (2, Some(true))];
    assert_eq!(widest_exact_width(&[4, 3, 2], verdicts(&table)), Some(2));
    assert_eq!(widest_exact_width(&[4, 3, 2], |_| None), None);
}
