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

//! Read limits of the catalog's metadata files, and how often they are read
//! (issue #4047). Assertions on support state use the wire shape.

use std::fs::{self, File};
use std::sync::{Arc, Barrier};

use serde_json::{Value, json};

use super::super::catalog_files::take_opened_files;
use super::*;

const INDEX: &str = "model.safetensors.index.json";

fn project(name: &str, path: PathBuf) -> Value {
    serde_json::to_value(catalog_entry(model(
        name,
        path,
        RouterModelSource::ModelsDir,
    )))
    .unwrap()
}

fn support(entry: &Value) -> &Value {
    &entry["metadata"]["support"]
}

/// A model whose index names `entries` tensors, all stored in two shards that
/// exist on disk.
fn write_indexed_model(root: &Path, name: &str, config: &Value, entries: usize) -> PathBuf {
    let dir = root.join(name);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let weight_map: serde_json::Map<String, Value> = (0..entries)
        .map(|idx| {
            (
                format!("model.layers.{idx}.mlp.experts.gate_up_proj.weight"),
                json!(format!("model-0000{}-of-00002.safetensors", idx % 2 + 1)),
            )
        })
        .collect();
    fs::write(
        dir.join(INDEX),
        json!({"metadata": {"total_size": 2}, "weight_map": weight_map}).to_string(),
    )
    .unwrap();
    for shard in 1..=2 {
        fs::write(
            dir.join(format!("model-0000{shard}-of-00002.safetensors")),
            b"w",
        )
        .unwrap();
    }
    dir
}

fn write_sparse(path: &Path, len: u64) {
    File::create(path).unwrap().set_len(len).unwrap();
}

#[test]
fn index_above_512_kib_with_every_shard_present_is_complete() {
    let root = temp_dir("large-index");
    let dir = write_indexed_model(&root, "moe", &json!({"model_type": "qwen3"}), 8_000);
    let len = fs::metadata(dir.join(INDEX)).unwrap().len();
    assert!((512 * 1024 + 1..2 * 1024 * 1024).contains(&len), "{len}");

    let entry = project("moe", dir);
    assert_eq!(entry["complete"], true, "{}", support(&entry));
    assert_eq!(entry["supported"], true, "{}", support(&entry));
    assert!(entry["identity"]["content_fingerprint"].is_string());
    assert!(support(&entry).get("metadata_too_large").is_none());
}

#[test]
fn config_above_256_kib_is_detected_as_its_architecture() {
    let root = temp_dir("large-config");
    let dir = write_model(&root, "quant", "qwen3");
    let layers: serde_json::Map<String, Value> = (0..6_000)
        .map(|idx| {
            (
                format!("model.layers.{idx}.mlp"),
                json!({"bits": 4, "group_size": 64}),
            )
        })
        .collect();
    let config = json!({"model_type": "qwen3", "quantization_config": layers}).to_string();
    assert!(config.len() > 256 * 1024);
    fs::write(dir.join("config.json"), config).unwrap();

    let entry = project("quant", dir);
    assert_eq!(entry["metadata"]["architecture"], "qwen3");
    assert_eq!(entry["supported"], true, "{}", support(&entry));
    assert!(entry["identity"]["content_fingerprint"].is_string());
}

#[test]
fn index_above_the_limit_is_refused_by_size_without_being_opened() {
    let root = temp_dir("refused-index");
    let dir = write_indexed_model(&root, "huge", &json!({"model_type": "qwen3"}), 2);
    write_sparse(&dir.join(INDEX), MAX_INDEX_BYTES + 1);
    take_opened_files();

    let entry = project("huge", dir);
    assert_eq!(take_opened_files(), ["config.json"]);
    let expected = format!(
        "{INDEX} is {} bytes, above the catalog limit of {MAX_INDEX_BYTES} bytes, so its shards were not checked",
        MAX_INDEX_BYTES + 1
    );
    assert_eq!(support(&entry)["complete_reason"], expected);
    assert_eq!(support(&entry)["reason"], expected);
    assert_eq!(support(&entry)["metadata_too_large"], true);
    assert_eq!(entry["metadata"]["architecture"], "qwen3");
    assert_eq!(entry["complete"], false);
    assert_eq!(entry["supported"], false);
    assert!(entry["identity"]["content_fingerprint"].is_null());
}

/// When the architecture depends on the index, the size is the reason for that
/// too, not a missing registry entry.
#[test]
fn refused_index_is_the_reason_for_an_undecided_architecture() {
    let root = temp_dir("refused-index-variant");
    let dir = write_indexed_model(&root, "gemma", &json!({"model_type": "gemma4"}), 2);
    write_sparse(&dir.join(INDEX), MAX_INDEX_BYTES + 1);

    let entry = project("gemma", dir);
    assert!(entry["metadata"]["architecture"].is_null());
    let reason = support(&entry)["reason"].as_str().unwrap();
    assert!(reason.contains("above the catalog limit"), "{reason}");

    // An architecture the registry really lacks keeps its own reason.
    let dir = write_indexed_model(&root, "other", &json!({"model_type": "unported"}), 2);
    write_sparse(&dir.join(INDEX), MAX_INDEX_BYTES + 1);
    assert_eq!(
        support(&project("other", dir))["reason"],
        "architecture is not supported by the mlxcel registry"
    );
}

#[test]
fn config_above_the_limit_is_refused_by_size_without_being_opened() {
    let root = temp_dir("refused-config");
    let dir = write_indexed_model(&root, "huge", &json!({}), 2);
    write_sparse(&dir.join("config.json"), MAX_CONFIG_BYTES + 1);
    take_opened_files();

    let entry = project("huge", dir);
    assert_eq!(take_opened_files(), [INDEX]);
    let expected = format!(
        "config.json is {} bytes, above the catalog limit of {MAX_CONFIG_BYTES} bytes, so the model was not identified",
        MAX_CONFIG_BYTES + 1
    );
    assert_eq!(support(&entry)["reason"], expected);
    assert_eq!(
        support(&entry)["architecturally_supported_reason"],
        expected
    );
    assert_eq!(entry["metadata"]["unknown_reasons"]["model_type"], expected);
    assert_eq!(support(&entry)["metadata_too_large"], true);
    assert_eq!(entry["supported"], false);
    assert!(entry["identity"]["content_fingerprint"].is_null());
}

#[test]
fn config_with_too_many_values_is_refused_before_parsing() {
    let root = temp_dir("many-values");
    let dir = write_model(&root, "nested", "qwen3");
    let config = |separators: usize| {
        // `{`, two object commas, two `[`, and one comma less than zeros.
        let zeros = vec!["0"; separators - 4].join(",");
        format!(r#"{{"model_type":"qwen3","architectures":[],"pad":[{zeros}]}}"#)
    };
    let write = |text: &str| fs::write(dir.join("config.json"), text).unwrap();

    write(&config(MAX_CONFIG_VALUES));
    assert_eq!(project("nested", dir.clone())["supported"], true);

    write(&config(MAX_CONFIG_VALUES + 1));
    let entry = project("nested", dir.clone());
    let reason = support(&entry)["reason"].as_str().unwrap();
    assert!(reason.contains("too many values"), "{reason}");
    assert!(reason.contains(&MAX_CONFIG_VALUES.to_string()), "{reason}");
    assert_eq!(support(&entry)["metadata_too_large"], true);
    assert!(entry["metadata"]["model_type"].is_null());
    assert_eq!(entry["supported"], false);
}

/// The sidecar declaration of a refused config is unknown, so its shard entry
/// is neither looked up through another read nor called unsafe.
#[test]
fn refused_config_is_the_reason_for_an_unchecked_sidecar_shard() {
    let root = temp_dir("refused-config-sidecar");
    let dir = write_model(&root, "optiq", "qwen3");
    let pad = vec!["0"; MAX_CONFIG_VALUES + 1].join(",");
    fs::write(
        dir.join("config.json"),
        format!(r#"{{"optiq_vision":{{"sidecar":"optiq/v.safetensors"}},"pad":[{pad}]}}"#),
    )
    .unwrap();
    fs::create_dir_all(dir.join("optiq")).unwrap();
    fs::write(dir.join("optiq/v.safetensors"), b"v").unwrap();
    fs::write(
        dir.join(INDEX),
        r#"{"weight_map":{"a":"model.safetensors","b":"optiq/v.safetensors"}}"#,
    )
    .unwrap();

    let entry = project("optiq", dir);
    assert_eq!(entry["complete"], false);
    let reason = support(&entry)["complete_reason"].as_str().unwrap();
    assert!(reason.contains("too many values"), "{reason}");
}

#[test]
fn modules_json_keeps_its_own_256_kib_limit() {
    let root = temp_dir("large-modules");
    let dir = write_model(&root, "embedder", "qwen3");
    let modules = |pad: usize| {
        json!([{"type": "sentence_transformers.models.Pooling", "pad": "x".repeat(pad)}])
            .to_string()
    };
    fs::write(dir.join("modules.json"), modules(200 * 1024)).unwrap();
    let entry = project("embedder", dir.clone());
    assert_eq!(entry["supported"], true, "{}", support(&entry));

    fs::write(dir.join("modules.json"), modules(256 * 1024)).unwrap();
    take_opened_files();
    let entry = project("embedder", dir);
    assert_eq!(take_opened_files(), ["config.json"]);
    assert!(entry["metadata"]["architecture"].is_null());
    let reason = support(&entry)["architecturally_supported_reason"]
        .as_str()
        .unwrap();
    assert!(reason.starts_with("modules.json is "), "{reason}");
    assert!(reason.contains("limit of 262144 bytes"), "{reason}");
}

/// A VLM config makes detection consult the index as well, next to the shard
/// check and the fingerprint.
#[test]
fn projection_reads_config_and_index_once_and_a_cache_hit_reads_nothing() {
    let cache = test_cache();
    let root = temp_dir("read-once");
    let config = json!({"model_type": "qwen3_vl", "vision_config": {"hidden_size": 8}});
    let dir = write_indexed_model(&root, "vlm", &config, 4);
    let row = model("vlm", dir, RouterModelSource::ModelsDir);
    let id = row.ui_model_id.clone();

    take_opened_files();
    let first = get_catalog_entry_with_cache(&cache, vec![row.clone()], &id).unwrap();
    assert_eq!(take_opened_files(), ["config.json", INDEX]);
    let second = get_catalog_entry_with_cache(&cache, vec![row.clone()], &id).unwrap();
    assert_eq!(take_opened_files(), Vec::<String>::new());
    assert_eq!(first, second);

    // The refresh signature reads each file once too and agrees with the entry.
    assert_eq!(
        Some(cache.content_signature(&row)),
        first.identity.content_fingerprint
    );
    assert_eq!(take_opened_files(), ["config.json", INDEX]);
}

#[test]
fn reasons_that_quote_file_content_fit_the_schema_limit() {
    let root = temp_dir("long-reason");
    let dir = write_model(&root, "long", "qwen3");
    fs::remove_file(dir.join("model.safetensors")).unwrap();
    let shard = format!("{}.safetensors", "한".repeat(5_000));
    fs::write(
        dir.join(INDEX),
        json!({"weight_map": {"a": shard}}).to_string(),
    )
    .unwrap();

    let entry = project("long", dir);
    for field in ["reason", "complete_reason"] {
        let reason = support(&entry)[field].as_str().unwrap();
        assert!(reason.starts_with("required shard '한"), "{field}");
        assert_eq!(reason.chars().count(), 512, "{field}");
        assert!(reason.ends_with('…'), "{field}");
    }
}

/// Detection must decide an Inkling 2 MTP head without the unbounded index and
/// header readers: the shard here has no readable header.
#[test]
fn inkling2_mtp_head_is_decided_from_names_alone() {
    let root = temp_dir("inkling2");
    let dir = write_model(&root, "head", "inkling2");
    fs::rename(dir.join("model.safetensors"), dir.join("mtp.safetensors")).unwrap();
    let architecture = || project("head", dir.clone())["metadata"]["architecture"].clone();
    assert!(architecture().is_null());
    let reason = support(&project("head", dir.clone()))["architecturally_supported_reason"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(reason.contains("only an Inkling 2 MTP head"), "{reason}");

    // A target layer in the index, even of a missing shard, or another weight
    // file makes it a target model.
    let index = |tensor: &str| json!({"weight_map": {tensor: "model.safetensors"}}).to_string();
    fs::write(dir.join(INDEX), index("layers.0.weight")).unwrap();
    assert!(architecture().is_null());
    fs::write(dir.join(INDEX), index("model.llm.layers.0.weight")).unwrap();
    assert!(architecture().is_string());
    fs::remove_file(dir.join(INDEX)).unwrap();
    fs::write(dir.join("model.safetensors"), b"weights").unwrap();
    assert!(architecture().is_string());

    // An unusable index keeps the config's answer.
    fs::remove_file(dir.join("model.safetensors")).unwrap();
    write_sparse(&dir.join(INDEX), MAX_INDEX_BYTES + 1);
    let entry = project("head", dir.clone());
    assert!(entry["metadata"]["architecture"].is_string());
    assert_eq!(support(&entry)["metadata_too_large"], true);
}

/// The larger config limit must not let one string grow the cached entry or
/// break the response schema.
#[test]
fn an_overlong_declared_quantization_is_unknown() {
    let root = temp_dir("long-quantization");
    let dir = write_model(&root, "long", "qwen3");
    for (len, kept) in [(128, true), (129, false)] {
        let name = "q".repeat(len);
        fs::write(
            dir.join("config.json"),
            json!({"model_type": "qwen3", "quantization": name}).to_string(),
        )
        .unwrap();
        let entry = project("long", dir.clone());
        assert_eq!(entry["metadata"]["quantization"].is_string(), kept, "{len}");
        assert_eq!(entry["supported"], true);
    }
}

#[test]
fn concurrent_first_requests_project_an_entry_once() {
    const REQUESTS: usize = 8;
    let cache = Arc::new(test_cache());
    let root = temp_dir("single-flight");
    let dir = write_indexed_model(&root, "moe", &json!({"model_type": "qwen3"}), 8_000);
    let row = model("moe", dir, RouterModelSource::ModelsDir);
    let barrier = Arc::new(Barrier::new(REQUESTS));
    let handles: Vec<_> = (0..REQUESTS)
        .map(|_| {
            let (cache, row, barrier) = (cache.clone(), row.clone(), barrier.clone());
            std::thread::spawn(move || {
                barrier.wait();
                cache.cached_catalog_entry(row)
            })
        })
        .collect();
    let entries: Vec<_> = handles
        .into_iter()
        .map(|handle| handle.join().unwrap())
        .collect();
    assert!(entries.iter().all(|entry| *entry == entries[0]));
    assert_eq!(cache.heavy_metadata_probe_count(), 1);
}
