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

use super::decode_bucket_for;

#[test]
fn decode_buckets_cover_one_to_thirty_two() {
    let expected = |rows: usize| match rows {
        1 => 1,
        2 => 2,
        3..=4 => 4,
        5..=8 => 8,
        9..=16 => 16,
        17..=24 => 24,
        _ => 32,
    };
    for rows in 1..=32 {
        assert_eq!(decode_bucket_for(rows, 64), expected(rows), "rows {rows}");
        assert_eq!(decode_bucket_for(rows, 32), expected(rows), "rows {rows}");
    }
}

#[test]
fn decode_buckets_step_by_sixteen_above_thirty_two() {
    for rows in 33..=48 {
        assert_eq!(decode_bucket_for(rows, 64), 48, "rows {rows}");
    }
    for rows in 49..=64 {
        assert_eq!(decode_bucket_for(rows, 64), 64, "rows {rows}");
    }
    assert_eq!(decode_bucket_for(65, 128), 80);
    assert_eq!(decode_bucket_for(128, 128), 128);
}

#[test]
fn the_batch_limit_is_the_largest_bucket() {
    // `--parallel 7`: five rows would round to 8, which the scheduler cannot
    // hold, so the limit itself is the bucket.
    assert_eq!(decode_bucket_for(5, 7), 7);
    assert_eq!(decode_bucket_for(7, 7), 7);
    assert_eq!(decode_bucket_for(3, 7), 4);
    assert_eq!(decode_bucket_for(33, 40), 40);
    assert_eq!(decode_bucket_for(1, 1), 1);
    assert_eq!(decode_bucket_for(0, 8), 0);
    // Every bucket holds its rows and never exceeds the limit.
    for max_batch in 1..=96 {
        for rows in 1..=max_batch {
            let bucket = decode_bucket_for(rows, max_batch);
            assert!(
                bucket >= rows && bucket <= max_batch,
                "{rows} of {max_batch}"
            );
        }
    }
}

#[test]
#[should_panic(expected = "exceeds the largest bucket")]
fn a_step_larger_than_the_batch_limit_is_a_bug() {
    decode_bucket_for(9, 8);
}
