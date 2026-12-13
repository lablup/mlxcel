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

//! Reads `tests/fixtures/exact_sampling.json`, and the comparisons its tests
//! share.

use serde_json::Value;

use crate::{MlxArray, array_to_raw_bytes, astype, dtype};

/// The recorded cases under `section`.
pub(crate) fn fixture(section: &str) -> Vec<Value> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../tests/fixtures/exact_sampling.json"
    );
    let text = std::fs::read_to_string(path).expect("fixture");
    let mut fixture: Value = serde_json::from_str(&text).expect("json");
    serde_json::from_value(fixture[section].take()).expect("a list of cases")
}

/// A JSON matrix as a flat row-major vector and its shape.
pub(crate) fn matrix(value: &Value) -> (Vec<f32>, [i32; 2]) {
    let rows: Vec<Vec<f32>> = serde_json::from_value(value.clone()).expect("matrix");
    let shape = [rows.len() as i32, rows[0].len() as i32];
    (rows.concat(), shape)
}

pub(crate) fn read(array: &MlxArray) -> Vec<f32> {
    array_to_raw_bytes(&astype(array, dtype::FLOAT32))
        .chunks_exact(4)
        .map(|bytes| f32::from_ne_bytes(bytes.try_into().expect("4 bytes")))
        .collect()
}

/// Equal up to a relative error; zeros must be zeros.
pub(crate) fn assert_near(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (at, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance * e.abs(),
            "value {at}: {a} is not {e} within {tolerance}"
        );
    }
}
