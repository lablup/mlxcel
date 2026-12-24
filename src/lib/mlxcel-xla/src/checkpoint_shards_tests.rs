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

//! Unit tests for [`Shards`](super::Shards) (issue #4191).

use std::path::{Path, PathBuf};

use super::*;

/// One tensor for [`write_shard`]: name, safetensors dtype, shape, bytes.
pub(crate) type RawTensor = (String, &'static str, Vec<usize>, Vec<u8>);

/// Write a safetensors file holding exactly `tensors`.
pub(crate) fn write_shard(path: &Path, tensors: &[RawTensor]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()]
            }),
        );
        offset += bytes.len();
    }
    let text = serde_json::Value::Object(header).to_string();
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(text.as_bytes());
    for (_, _, _, bytes) in tensors {
        out.extend_from_slice(bytes);
    }
    std::fs::write(path, out).expect("write shard");
}

/// A fresh, empty temporary directory.
pub(crate) fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mlxcel-xla-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn u8s(len: usize, fill: u8) -> Vec<u8> {
    vec![fill; len]
}

/// A per-expert checkpoint restacks into one `[experts, ...]` tensor whose
/// bytes are the experts' bytes in index order, wherever each expert lives.
#[test]
fn per_expert_tensors_restack_across_shards_in_index_order() {
    let dir = temp_dir("restack");
    let root = "model.layers.0.block_sparse_moe";
    let expert = |e: usize, part: &str| format!("{root}.experts.{e}.w1.{part}");
    let a = dir.join("model-00001-of-00002.safetensors");
    let b = dir.join("model-00002-of-00002.safetensors");
    write_shard(
        &a,
        &[
            (expert(0, "weight"), "U32", vec![2, 1], u8s(8, 0)),
            (expert(1, "weight"), "U32", vec![2, 1], u8s(8, 1)),
            (expert(0, "scales"), "F16", vec![2, 1], u8s(4, 7)),
        ],
    );
    write_shard(
        &b,
        &[
            (expert(2, "weight"), "U32", vec![2, 1], u8s(8, 2)),
            (expert(1, "scales"), "F16", vec![2, 1], u8s(4, 8)),
            (expert(2, "scales"), "F16", vec![2, 1], u8s(4, 9)),
        ],
    );
    let paths = vec![a, b];
    let maps = map_shards(&paths).unwrap();
    let shards = Shards::new(&paths, &maps).unwrap();

    let stacked = format!("{root}.switch_mlp.gate_proj.weight");
    assert!(shards.resolves(&stacked, Some(3)).unwrap());
    let t = shards.tensor_or_restack(&stacked, Some(3)).unwrap();
    assert_eq!(t.dtype(), Dtype::U32);
    assert_eq!(t.shape(), &[3, 2, 1]);
    // The header-only form reports the same stack, and no name it cannot find.
    assert_eq!(
        shards.header_or_restack(&stacked, Some(3)).unwrap(),
        Some((Dtype::U32, vec![3, 2, 1]))
    );
    assert!(shards.header_or_restack(&stacked, Some(4)).is_err());
    assert_eq!(shards.header_or_restack("absent", Some(3)).unwrap(), None);
    let mut want = u8s(8, 0);
    want.extend(u8s(8, 1));
    want.extend(u8s(8, 2));
    assert_eq!(t.data(), want.as_slice());

    let scales = shards
        .tensor_or_restack(&format!("{root}.switch_mlp.gate_proj.scales"), Some(3))
        .unwrap();
    assert_eq!(scales.shape(), &[3, 2, 1]);
    assert_eq!(&scales.data()[..4], &[7; 4]);
    assert_eq!(&scales.data()[8..], &[9; 4]);

    // The config's expert count is enforced, naming the first missing expert.
    let error = shards.tensor_or_restack(&stacked, Some(4)).unwrap_err();
    assert!(error.contains(&expert(3, "weight")), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// Experts that disagree in shape cannot stack and are refused by name.
#[test]
fn mismatched_expert_shapes_are_refused() {
    let dir = temp_dir("restack-mismatch");
    let path = dir.join("model.safetensors");
    let root = "model.layers.0.mlp";
    write_shard(
        &path,
        &[
            (
                format!("{root}.experts.0.up_proj.weight"),
                "F32",
                vec![2],
                u8s(8, 0),
            ),
            (
                format!("{root}.experts.1.up_proj.weight"),
                "F32",
                vec![1],
                u8s(4, 0),
            ),
        ],
    );
    let paths = vec![path];
    let maps = map_shards(&paths).unwrap();
    let shards = Shards::new(&paths, &maps).unwrap();
    let error = shards
        .tensor_or_restack(&format!("{root}.switch_mlp.up_proj.weight"), Some(2))
        .unwrap_err();
    assert!(error.contains("experts.1.up_proj.weight"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// A name in no shard fails naming it; a name in two shards is reported.
#[test]
fn missing_and_duplicated_names_are_reported() {
    let dir = temp_dir("duplicates");
    let a = dir.join("a.safetensors");
    let b = dir.join("b.safetensors");
    write_shard(&a, &[("x.weight".into(), "F32", vec![1], u8s(4, 0))]);
    write_shard(&b, &[("x.weight".into(), "F32", vec![1], u8s(4, 0))]);
    let paths = vec![a.clone(), b.clone()];
    let maps = map_shards(&paths).unwrap();
    let shards = Shards::new(&paths, &maps).unwrap();
    assert_eq!(
        shards.duplicate("x.weight"),
        Some((a.as_path(), b.as_path()))
    );
    let error = shards.tensor("y.weight").unwrap_err();
    assert!(error.contains("y.weight"), "{error}");
    assert!(
        !shards
            .resolves("y.switch_mlp.gate_proj.weight", None)
            .unwrap()
    );
    std::fs::remove_dir_all(dir).unwrap();
}

/// A per-expert source stored in two shards is refused, not picked from.
#[test]
fn a_per_expert_source_in_two_shards_is_refused() {
    let dir = temp_dir("restack-duplicate");
    let root = "model.layers.0.mlp";
    let expert = |e: usize| format!("{root}.experts.{e}.up_proj.weight");
    let a = dir.join("a.safetensors");
    let b = dir.join("b.safetensors");
    write_shard(
        &a,
        &[
            (expert(0), "F32", vec![1], u8s(4, 0)),
            (expert(1), "F32", vec![1], u8s(4, 1)),
        ],
    );
    write_shard(&b, &[(expert(1), "F32", vec![1], u8s(4, 2))]);
    let paths = vec![a, b];
    let maps = map_shards(&paths).unwrap();
    let shards = Shards::new(&paths, &maps).unwrap();
    let error = shards
        .tensor_or_restack(&format!("{root}.switch_mlp.up_proj.weight"), Some(2))
        .unwrap_err();
    assert!(error.contains(&expert(1)), "{error}");
    assert!(error.contains("a.safetensors"), "{error}");
    assert!(error.contains("b.safetensors"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}
