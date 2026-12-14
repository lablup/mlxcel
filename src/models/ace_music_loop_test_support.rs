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

//! The tiny ACE-Music checkpoint the loop tests load.
//!
//! `tests/fixtures/ace_music_loop/` holds a random-weight model and reference
//! outputs, written by `tests/fixtures/generate_ace_music_loop_fixture.py`.
//! [`Checkpoint`] lays the files out as a release directory, with changes a
//! test asks for.

use std::path::{Path, PathBuf};

use mlxcel_core::weights::{WeightMap, load_safetensors};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde_json::{Value, json};

use super::CONTEXT_POSITIONS;

pub(crate) const HIDDEN: i32 = 16;
pub(crate) const VOCAB: usize = 64;

pub(crate) fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/ace_music_loop")
        .join(name)
}

pub(crate) fn values(tensor: &MlxArray) -> Vec<f32> {
    let tensor = mlxcel_core::astype(tensor, dtype::FLOAT32);
    mlxcel_core::array_to_raw_bytes(&tensor)
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("4 bytes")))
        .collect()
}

/// Largest absolute difference of two equally long slices.
pub(crate) fn max_error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual.iter().zip(expected).fold(0.0, |worst, (a, b)| {
        let error = (a - b).abs();
        if error.is_nan() {
            f32::INFINITY
        } else {
            worst.max(error)
        }
    })
}

/// Write `weights` as a safetensors file.
pub(crate) fn save(path: &Path, weights: &WeightMap) {
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, tensor) in weights {
        let kind = match mlxcel_core::array_dtype(tensor) {
            dtype::BFLOAT16 => "BF16",
            dtype::FLOAT32 => "F32",
            dtype::INT32 => "I32",
            dtype::UINT32 => "U32",
            other => panic!("dtype {other} is not used by these tests"),
        };
        let start = data.len();
        data.extend(mlxcel_core::array_to_raw_bytes(&mlxcel_core::contiguous(
            tensor, false,
        )));
        header.insert(
            name.clone(),
            json!({
                "dtype": kind,
                "shape": mlxcel_core::array_shape(tensor),
                "data_offsets": [start, data.len()],
            }),
        );
    }
    let mut header = Value::Object(header).to_string().into_bytes();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.extend(data);
    std::fs::write(path, file).expect("write safetensors");
}

/// The release layout, held in memory until [`Self::write`].
pub(crate) struct Checkpoint {
    pub config: Value,
    pub loop_config: Option<Value>,
    pub weights: WeightMap,
    pub loop_weights: WeightMap,
    pub initial_state: Option<UniquePtr<MlxArray>>,
}

impl Checkpoint {
    pub(crate) fn new() -> Self {
        let read = |name: &str| -> Value {
            let text = std::fs::read_to_string(fixture(name)).expect("fixture");
            serde_json::from_str(&text).expect("json")
        };
        let mut loop_weights = load_safetensors(fixture("loop_weights.safetensors")).expect("loop");
        let rows = loop_weights.remove("initial_rows").expect("initial rows");
        let rest = CONTEXT_POSITIONS as i32 - mlxcel_core::array_shape(&rows)[0];
        let zeros = mlxcel_core::zeros(&[rest, HIDDEN], dtype::BFLOAT16);
        Self {
            config: read("config.json"),
            loop_config: Some(read("loop_config.json")),
            weights: load_safetensors(fixture("model.safetensors")).expect("model"),
            loop_weights,
            initial_state: Some(mlxcel_core::concatenate(&rows, &zeros, 0)),
        }
    }

    /// The same weights as an unconverted checkpoint stores them: `conv1d` as
    /// `[C, 1, 4]` and the decoder norms as offsets from 1.
    pub(crate) fn raw_layout(mut self) -> Self {
        for (name, tensor) in &mut self.weights {
            if name.ends_with("conv1d.weight") {
                *tensor = mlxcel_core::swap_axes(tensor, -1, -2);
            } else if name.ends_with("norm.weight") && !name.contains("linear_attn") {
                let one = mlxcel_core::full_f32(&[1], 1.0, dtype::BFLOAT16);
                *tensor = mlxcel_core::subtract(tensor, &one);
            }
        }
        self
    }

    /// The same decoder weights in another dtype. The loop constants and the
    /// initial state stay bf16, as the loader holds them.
    pub(crate) fn cast(mut self, kind: i32) -> Self {
        for tensor in self.weights.values_mut() {
            *tensor = mlxcel_core::astype(tensor, kind);
        }
        self
    }

    /// Pack every matrix wide enough for a group of 32 to `bits`. The model is
    /// 16 wide, so that is the output projections of the attention, linear
    /// attention and MLP blocks; the rest stays dense.
    pub(crate) fn quantized(mut self, bits: i32) -> Self {
        const GROUP: i32 = 32;
        let (mut wide, rest) = self.weights.drain().partition(|(_, tensor)| {
            let shape = mlxcel_core::array_shape(tensor);
            shape.len() == 2 && shape[1] % GROUP == 0
        });
        mlxcel_core::weights::quantize_matrices_in_place(&mut wide, GROUP, bits).expect("pack");
        self.weights = rest;
        self.weights.extend(wide);
        self.config["quantization"] = json!({"group_size": GROUP, "bits": bits});
        self
    }

    pub(crate) fn write(&self) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("temp dir");
        let loop_dir = dir.path().join("loop");
        std::fs::create_dir(&loop_dir).expect("loop dir");
        std::fs::write(dir.path().join("config.json"), self.config.to_string()).expect("config");
        if let Some(config) = &self.loop_config {
            std::fs::write(loop_dir.join("config.json"), config.to_string()).expect("loop config");
        }
        save(&dir.path().join("model.safetensors"), &self.weights);
        if !self.loop_weights.is_empty() {
            save(&loop_dir.join("weights.safetensors"), &self.loop_weights);
        }
        if let Some(table) = &self.initial_state {
            let table =
                WeightMap::from_iter([("initial_state".to_string(), mlxcel_core::copy(table))]);
            save(&loop_dir.join("initial_state.safetensors"), &table);
        }
        dir
    }
}
