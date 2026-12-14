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

/// A table size comes from the checkpoint, so neither helper may overflow.
#[test]
fn table_lengths_up_to_the_largest_do_not_overflow() {
    assert_eq!([1, 2, 4096].map(rows_covered), [0, 5, 20_475]);
    assert_eq!(rows_covered(i32::MAX), i32::MAX);
    assert_eq!(copies_to_cover(768, i32::MAX), 1);
    let counts = [1, 9, 10, 11, 20, 21].map(|rows| copies_to_cover(rows, 10));
    assert_eq!(counts, [1, 1, 1, 2, 2, 3]);
}
