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

/// Every row count offers exactly the widths that passed there: a failed or
/// unmeasured width is dropped, and no other width is, because the round loop
/// never narrows to one outside the list (issue #4260).
#[test]
fn each_row_count_offers_the_widths_that_passed_there() {
    let widths = exact_widths(4, 16, |rows, width| match (rows, width) {
        (2, 3) => Some(false),
        (3, 4) => None,
        (4, _) => Some(false),
        _ => Some(true),
    });
    assert_eq!(widths[0], Vec::<usize>::new());
    assert_eq!(widths[1], probed_verify_widths(16));
    assert_eq!(widths[2], vec![4, 2]);
    assert_eq!(widths[3], vec![3, 2]);
    assert_eq!(widths[4], Vec::<usize>::new());
}

/// Issue #4172 item 2: with nothing memoized no row count may draft.
#[test]
fn unmeasured_widths_decline() {
    assert!(exact_widths(4, 16, |_, _| None).iter().all(Vec::is_empty));
}
