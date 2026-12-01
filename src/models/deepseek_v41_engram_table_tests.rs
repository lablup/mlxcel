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

use super::OffloadedEngramTable;
use mlxcel_core::utils::array_to_vec_f32;
use safetensors::tensor::{Dtype, TensorView};

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[test]
fn offloaded_table_reads_only_the_requested_rows() {
    let dir = tempfile::tempdir().expect("tempdir");
    let rows: [[f32; 4]; 6] = [
        [0.0, 1.0, 2.0, 3.0],
        [10.0, 11.0, 12.0, 13.0],
        [20.0, 21.0, 22.0, 23.0],
        [30.0, 31.0, 32.0, 33.0],
        [40.0, 41.0, 42.0, 43.0],
        [50.0, 51.0, 52.0, 53.0],
    ];
    let mut flat = Vec::new();
    for row in rows {
        flat.extend_from_slice(&row);
    }
    let bytes = f32_bytes(&flat);
    let view = TensorView::new(Dtype::F32, vec![6, 4], &bytes).expect("view");
    safetensors::serialize_to_file(
        vec![("model.layers.1.engram.embed.weight", view)],
        None,
        &dir.path().join("model.safetensors"),
    )
    .expect("serialize");

    let table =
        OffloadedEngramTable::open(dir.path(), "model.layers.1.engram.embed", 64, 4, "affine")
            .expect("open")
            .expect("table present");
    assert_eq!(table.rows(), 6);
    assert_eq!(table.dims(), 4);

    // Gather rows 4 and 1 in a [1, 2] index shape.
    let indices = mlxcel_core::from_slice_i32(&[4, 1], &[1, 2]);
    let out = table.gather(&indices);
    assert_eq!(mlxcel_core::array_shape(&out), vec![1, 2, 4]);
    let got = array_to_vec_f32(&out);
    assert_eq!(got, vec![40.0, 41.0, 42.0, 43.0, 10.0, 11.0, 12.0, 13.0]);
}

#[test]
fn offloaded_table_accepts_a_language_model_prefixed_shard() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bytes = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let view = TensorView::new(Dtype::F32, vec![2, 2], &bytes).expect("view");
    safetensors::serialize_to_file(
        vec![("language_model.model.layers.14.engram.embed.weight", view)],
        None,
        &dir.path().join("model.safetensors"),
    )
    .expect("serialize");

    let table =
        OffloadedEngramTable::open(dir.path(), "model.layers.14.engram.embed", 64, 4, "affine")
            .expect("open")
            .expect("table present");
    let indices = mlxcel_core::from_slice_i32(&[1], &[1]);
    let got = array_to_vec_f32(&table.gather(&indices));
    assert_eq!(got, vec![3.0, 4.0]);
}

#[test]
fn offloaded_table_accepts_the_native_singular_scale_alias() {
    // Native packs name the plane `scale`, converted checkpoints `scales`.
    // The reference tries both (`removesuffix("s")`), so neither may be read
    // as an unquantized table.
    let dir = tempfile::tempdir().expect("tempdir");
    // dims 64, 4 bits -> 8 packed uint32 per row, one group-64 scale per row.
    let weight_bytes: Vec<u8> = vec![0_u8; 2 * 8 * 4];
    let weight = TensorView::new(Dtype::U32, vec![2, 8], &weight_bytes).expect("weight view");
    let scale_bytes = f32_bytes(&[1.0, 1.0]);
    let scale = TensorView::new(Dtype::F32, vec![2, 1], &scale_bytes).expect("scale view");
    let bias_bytes = f32_bytes(&[0.0, 0.0]);
    let bias = TensorView::new(Dtype::F32, vec![2, 1], &bias_bytes).expect("bias view");
    safetensors::serialize_to_file(
        vec![
            ("model.layers.1.engram.embed.weight", weight),
            ("model.layers.1.engram.embed.scale", scale),
            ("model.layers.1.engram.embed.biases", bias),
        ],
        None,
        &dir.path().join("model.safetensors"),
    )
    .expect("serialize");

    let table =
        OffloadedEngramTable::open(dir.path(), "model.layers.1.engram.embed", 64, 4, "affine")
            .expect("open")
            .expect("table present");
    // Packed dims are recovered only when the scale plane was found; an
    // unquantized read would report 8 dims instead of 64.
    assert_eq!(table.dims(), 64);
    let indices = mlxcel_core::from_slice_i32(&[1], &[1]);
    let out = table.gather(&indices);
    assert_eq!(mlxcel_core::array_shape(&out), vec![1, 64]);
    assert!(array_to_vec_f32(&out).iter().all(|&value| value == 0.0));
}

#[test]
fn a_missing_table_is_reported_as_absent() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bytes = f32_bytes(&[1.0, 2.0]);
    let view = TensorView::new(Dtype::F32, vec![1, 2], &bytes).expect("view");
    safetensors::serialize_to_file(
        vec![("model.embed_tokens.weight", view)],
        None,
        &dir.path().join("model.safetensors"),
    )
    .expect("serialize");
    let table =
        OffloadedEngramTable::open(dir.path(), "model.layers.1.engram.embed", 64, 4, "affine")
            .expect("open");
    assert!(table.is_none());
}
