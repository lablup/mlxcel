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
use std::path::Path;

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[test]
fn offloaded_table_reads_only_the_requested_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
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
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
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
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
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

/// Write a shard with a caller-supplied header, bypassing the safetensors
/// writer so a deliberately malformed header can be exercised.
fn write_raw_shard(path: &Path, header: &str, data: &[u8]) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    std::fs::write(path, bytes).expect("write raw shard");
}

fn open_raw(dir: &Path) -> Result<(), String> {
    OffloadedEngramTable::open(dir, "model.layers.1.engram.embed", 64, 4, "affine").map(|_| ())
}

#[test]
fn a_negative_dimension_is_rejected() {
    let dir = tempfile::tempdir().expect("tempdir");
    let header = r#"{"model.layers.1.engram.embed.weight":{"dtype":"F32","shape":[-1,4],"data_offsets":[0,16]}}"#;
    write_raw_shard(&dir.path().join("model.safetensors"), header, &[0_u8; 16]);
    let err = open_raw(dir.path()).expect_err("negative dim must fail");
    assert!(err.contains("shape[0]"), "{err}");
}

#[test]
fn a_non_integer_dimension_is_rejected() {
    let dir = tempfile::tempdir().expect("tempdir");
    let header = r#"{"model.layers.1.engram.embed.weight":{"dtype":"F32","shape":[2,"x"],"data_offsets":[0,16]}}"#;
    write_raw_shard(&dir.path().join("model.safetensors"), header, &[0_u8; 16]);
    let err = open_raw(dir.path()).expect_err("non-integer dim must fail");
    assert!(err.contains("is not an integer"), "{err}");
}

#[test]
fn a_dimension_that_does_not_fit_in_i32_is_rejected() {
    let dir = tempfile::tempdir().expect("tempdir");
    let header = r#"{"model.layers.1.engram.embed.weight":{"dtype":"F32","shape":[2,4294967300],"data_offsets":[0,16]}}"#;
    write_raw_shard(&dir.path().join("model.safetensors"), header, &[0_u8; 16]);
    let err = open_raw(dir.path()).expect_err("oversized dim must fail");
    assert!(err.contains("does not fit in i32"), "{err}");
}

#[test]
fn data_offsets_must_match_the_declared_extent() {
    let dir = tempfile::tempdir().expect("tempdir");
    // shape [2, 4] F32 needs 2 * 4 * 4 = 32 bytes, but the offsets span 16.
    let header = r#"{"model.layers.1.engram.embed.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,16]}}"#;
    write_raw_shard(&dir.path().join("model.safetensors"), header, &[0_u8; 16]);
    let err = open_raw(dir.path()).expect_err("short offsets must fail");
    assert!(err.contains("data_offsets span"), "{err}");
}

#[test]
fn a_tensor_that_runs_past_the_file_is_rejected() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Correct extent (32 bytes) but only 8 bytes of data are present.
    let header = r#"{"model.layers.1.engram.embed.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]}}"#;
    write_raw_shard(&dir.path().join("model.safetensors"), header, &[0_u8; 8]);
    let err = open_raw(dir.path()).expect_err("truncated shard must fail");
    assert!(err.contains("past the"), "{err}");
}

#[test]
fn a_data_offset_with_a_wrong_arity_is_rejected() {
    let dir = tempfile::tempdir().expect("tempdir");
    let header = r#"{"model.layers.1.engram.embed.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0]}}"#;
    write_raw_shard(&dir.path().join("model.safetensors"), header, &[0_u8; 16]);
    let err = open_raw(dir.path()).expect_err("wrong offset arity must fail");
    assert!(err.contains("exactly two offsets"), "{err}");
}

#[test]
fn a_scale_plane_with_the_wrong_row_count_is_rejected() {
    let dir = tempfile::tempdir().expect("tempdir");
    let weight_bytes: Vec<u8> = vec![0_u8; 2 * 8 * 4];
    let weight = TensorView::new(Dtype::U32, vec![2, 8], &weight_bytes).expect("weight view");
    let scale_bytes = f32_bytes(&[1.0]);
    let scale = TensorView::new(Dtype::F32, vec![1, 1], &scale_bytes).expect("scale view");
    safetensors::serialize_to_file(
        vec![
            ("model.layers.1.engram.embed.weight", weight),
            ("model.layers.1.engram.embed.scales", scale),
        ],
        None,
        &dir.path().join("model.safetensors"),
    )
    .expect("serialize");
    let err = open_raw(dir.path()).expect_err("row mismatch must fail");
    assert!(err.contains("scales has 1 rows"), "{err}");
}

/// Write a two-row table whose weight and scales carry the given dtypes, with
/// `.biases` only when `with_biases` (issue #4119).
fn write_typed_table(dir: &Path, weight_dtype: Dtype, scales_dtype: Dtype, with_biases: bool) {
    let weight_bytes: Vec<u8> = vec![0_u8; 2 * 8 * 4];
    let weight = TensorView::new(weight_dtype, vec![2, 8], &weight_bytes).expect("weight view");
    let scale_size = if scales_dtype == Dtype::U8 { 1 } else { 4 };
    let scale_bytes: Vec<u8> = vec![0_u8; 2 * scale_size];
    let scale = TensorView::new(scales_dtype, vec![2, 1], &scale_bytes).expect("scale view");
    let bias_bytes = f32_bytes(&[0.0, 0.0]);
    let mut tensors = vec![
        ("model.layers.1.engram.embed.weight", weight),
        ("model.layers.1.engram.embed.scales", scale),
    ];
    if with_biases {
        let bias = TensorView::new(Dtype::F32, vec![2, 1], &bias_bytes).expect("bias view");
        tensors.push(("model.layers.1.engram.embed.biases", bias));
    }
    safetensors::serialize_to_file(tensors, None, &dir.join("model.safetensors"))
        .expect("serialize");
}

#[test]
fn a_quantized_table_with_a_float_packed_weight_is_rejected() {
    // Every lookup dequantizes the table, and MLX throws on a non-uint32
    // packed plane mid-generation; refuse it at open instead (issue #4119).
    let dir = tempfile::tempdir().expect("tempdir");
    write_typed_table(dir.path(), Dtype::F32, Dtype::F32, true);
    let err = open_raw(dir.path()).expect_err("a float packed table must fail");
    assert!(
        err.contains("model.layers.1.engram.embed.weight") && err.contains("uint32"),
        "{err}"
    );

    let dir = tempfile::tempdir().expect("tempdir");
    write_typed_table(dir.path(), Dtype::U32, Dtype::F32, true);
    open_raw(dir.path()).expect("an honest affine table must open");
}

#[test]
fn a_bias_free_table_with_float_scales_is_rejected() {
    let open = |dir: &Path| {
        OffloadedEngramTable::open(dir, "model.layers.1.engram.embed", 32, 4, "mxfp4").map(|_| ())
    };
    let dir = tempfile::tempdir().expect("tempdir");
    write_typed_table(dir.path(), Dtype::U32, Dtype::F32, false);
    let err = open(dir.path()).expect_err("float block-float scales must fail");
    assert!(
        err.contains("model.layers.1.engram.embed.scales") && err.contains("uint8"),
        "{err}"
    );

    let dir = tempfile::tempdir().expect("tempdir");
    write_typed_table(dir.path(), Dtype::U32, Dtype::U8, false);
    open(dir.path()).expect("an honest mxfp4 table must open");
}

#[test]
fn gathering_out_of_range_ids_clamps_instead_of_panicking() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().expect("tempdir");
    let mut flat = Vec::new();
    for row in 0..6 {
        let base = (row * 10) as f32;
        flat.extend_from_slice(&[base, base + 1.0, base + 2.0, base + 3.0]);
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
    // 99 clamps to the last row (5), -3 to row 0; the read must stay in bounds.
    let indices = mlxcel_core::from_slice_i32(&[99, -3], &[1, 2]);
    let out = table.gather(&indices);
    assert_eq!(mlxcel_core::array_shape(&out), vec![1, 2, 4]);
    assert_eq!(
        array_to_vec_f32(&out),
        vec![50.0, 51.0, 52.0, 53.0, 0.0, 1.0, 2.0, 3.0]
    );
}

#[test]
fn a_shard_name_that_escapes_the_model_directory_is_rejected() {
    for bad in [
        "../escape.safetensors",
        "sub/x.safetensors",
        ".",
        "/etc/passwd",
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let index = serde_json::json!({
            "weight_map": {"model.layers.1.engram.embed.weight": bad}
        });
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&index).expect("json"),
        )
        .expect("write index");
        let err = open_raw(dir.path()).expect_err("a non-plain shard must fail");
        assert!(err.contains("escapes the model directory"), "{bad}: {err}");
    }
}
