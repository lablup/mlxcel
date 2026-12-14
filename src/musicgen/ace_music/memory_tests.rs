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
        drafter: None,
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

#[test]
fn an_absurd_shape_makes_the_estimate_large_not_small() {
    let dir = tempfile::tempdir().expect("a directory");
    let checkpoint = checkpoint(dir.path(), r#"{"quantization": {"bits": 8}}"#);
    for name in ["prompt_encoder.a", "blocks.0.a"] {
        let shape = [u64::MAX, u64::MAX];
        let entry = serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]});
        let header = serde_json::json!({ (name): entry }).to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        std::fs::write(checkpoint.dit.join("weights.safetensors"), bytes).expect("write");
        let held = weights(&checkpoint).expect("sized");
        assert!(held >= u64::MAX / 32, "{name}: {held}");
    }
}

#[test]
fn the_estimate_follows_the_options_and_the_length() {
    let dir = tempfile::tempdir().expect("a directory");
    let root = dir.path();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/ace_music_loop")
        .join("config.json");
    let config = std::fs::read_to_string(fixture).expect("the fixture");
    checkpoint(root, &config);
    for lm in ["lm", "lm-mlx-4bit"] {
        // The second language model is the larger one here.
        let values = if lm == "lm" { 1000 } else { 5000 };
        write_tensors(&root.join(lm).join("model.safetensors"), &[("a", values)]);
        write_tensors(&root.join(lm).join("loop/weights.safetensors"), &[]);
        std::fs::write(root.join(lm).join("loop/config.json"), r#"{"depth": 2}"#).expect("write");
        std::fs::write(root.join(lm).join("config.json"), &config).expect("write");
        std::fs::write(root.join(lm).join("tokenizer.json"), "{}").expect("write");
    }
    std::fs::create_dir_all(root.join("dit/tokenizer")).expect("create");
    for file in [
        "dit/config.json",
        "dit/tokenizer/tokenizer.json",
        "decoder/config.json",
    ] {
        std::fs::write(root.join(file), "{}").expect("write");
    }

    let sized = |lm: Option<&str>, loop_depth, seconds| {
        let options = MusicLoadOptions {
            lm_variant: lm.map(str::to_string),
            loop_depth,
            draft: None,
        };
        estimate(root, &options, seconds).expect("an estimate")
    };
    let plain = sized(None, None, Some(60.0));
    // The checkpoint's own depth is 2.
    let caches = |depth| sized(None, Some(depth), Some(60.0)).kv_cache_bytes;
    assert_eq!(caches(2), plain.kv_cache_bytes);
    assert!(caches(1) < caches(2) && caches(2) < caches(3));
    assert_eq!(
        sized(Some("lm-mlx-4bit"), None, Some(60.0)).weights_bytes,
        plain.weights_bytes + 8000
    );
    // No length means the longest song.
    let longest = sized(None, None, None);
    let parts = |sized: &MemoryEstimate| (sized.kv_cache_bytes, sized.activation_bytes);
    assert_eq!(parts(&longest), parts(&sized(None, None, Some(600.0))));
    assert!(longest.kv_cache_bytes > plain.kv_cache_bytes);
    assert!(longest.activation_bytes > plain.activation_bytes);
}

#[test]
fn the_drafter_counts_at_its_loaded_precision() {
    let dir = tempfile::tempdir().expect("a directory");
    write_tensors(&dir.path().join("model.safetensors"), &[("a", 32_000)]);
    let config = super::super::stages::drafter_test_support::config(64);
    std::fs::write(dir.path().join("config.json"), config.to_string()).expect("write");
    let sized = |music, bits, tokens| {
        let mut options = DraftOptions::default();
        (options.music, options.bits) = (music, bits);
        drafter(dir.path(), &options, tokens).expect("sized")
    };
    let (dense, caches) = sized(0, None, 100);
    assert_eq!(dense, 64_000);
    assert_eq!(sized(0, Some(8), 100).0, 64_000 * 17 / 32);
    assert_eq!(sized(0, Some(4), 100).0, 64_000 * 9 / 32);
    // The music stage copies its rows of a 16 wide and an 8 wide matrix.
    assert_eq!(sized(4, None, 100).0 - dense, 32_770 * 2 * (16 + 8));
    // One layer of one 8 wide key and value head, and a 16 wide state.
    assert_eq!(caches, 100 * 2 * (2 * 8 + 16));
    assert_eq!(sized(0, None, 200).1, 2 * caches);
}
