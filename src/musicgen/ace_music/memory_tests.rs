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

/// A safetensors file of one-dimensional bfloat16 tensors.
fn write_tensors(path: &Path, tensors: &[(&str, usize)]) {
    let mut header = serde_json::Map::new();
    let mut end = 0;
    for (name, values) in tensors {
        let begin = end;
        end += values * 2;
        let entry =
            serde_json::json!({"dtype": "BF16", "shape": [values], "data_offsets": [begin, end]});
        header.insert((*name).to_string(), entry);
    }
    let header = serde_json::Value::from(header).to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.resize(bytes.len() + end, 0);
    std::fs::create_dir_all(path.parent().expect("a parent")).expect("create");
    std::fs::write(path, bytes).expect("write");
}

fn checkpoint(root: &Path, config: &str) -> Checkpoint {
    write_tensors(&root.join("lm/model.safetensors"), &[("a", 1000)]);
    write_tensors(
        &root.join("dit/weights.safetensors"),
        &[
            ("blocks.0.a", 500),
            ("prompt_encoder.a", 3200),
            ("lyrics_encoder.a", 3200),
        ],
    );
    write_tensors(&root.join("decoder/weights.safetensors"), &[("a", 100)]);
    std::fs::write(root.join("lm/config.json"), config).expect("write");
    Checkpoint {
        lm: root.join("lm"),
        dit: root.join("dit"),
        decoder: root.join("decoder"),
    }
}

#[test]
fn the_text_encoders_count_in_the_language_models_precision() {
    let dir = tempfile::tempdir().expect("a directory");
    let bytes = |config: &str| weights(&checkpoint(dir.path(), config)).expect("sized");
    let full = bytes("{}");
    // The encoders' 12,800 bytes: 16 bits a value, or 8 or 4 bits and a 16-bit
    // scale and bias for each 64 values.
    let held = |bits: u64| {
        bytes(&format!(
            r#"{{"quantization": {{"bits": {bits}, "group_size": 64}}}}"#
        ))
    };
    assert_eq!(full - held(8), 12_800 - 6_400 - 2 * 2 * 100);
    assert_eq!(full - held(4), 12_800 - 3_200 - 2 * 2 * 100);
}

#[test]
fn a_checkpoint_without_readable_weights_has_no_estimate() {
    let dir = tempfile::tempdir().expect("a directory");
    let checkpoint = checkpoint(dir.path(), "{}");
    std::fs::write(checkpoint.dit.join("weights.safetensors"), "short").expect("write");
    let error = weights(&checkpoint).expect_err("no size");
    assert!(error.to_string().contains("DiT"), "{error:#}");
}
