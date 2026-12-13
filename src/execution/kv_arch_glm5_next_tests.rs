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

//! GLM-5 Next state sizing (issue #3880) against the published
//! GLM-5.3-Flash `config.json` (its `quantization` blocks dropped): 11 sparse
//! layers, all with their own indexer, and 34 KDA layers.

use serde_json::{Value, json};

use super::*;

fn glm5_3_flash_config() -> Value {
    serde_json::from_str(include_str!("glm5_3_flash_config_fixture.json")).expect("fixture parses")
}

const SPARSE_LAYERS: u64 = 11;
const KDA_LAYERS: u64 = 34;
/// bf16 `kv_lora_rank` latent plus the `index_head_dim / index_kpool` pooled
/// key, which is stored in float32 whatever the activation dtype is (#3895).
const SPARSE_BYTES_PER_TOKEN: u64 = 512 * 2 + 128 / 4 * 4;
/// Per KDA layer: f32 `[64, 128, 128]` state plus a bf16 `[3, 3 * 64 * 128]`
/// conv window; per indexer layer: at most 3 pending bf16 key and gate rows.
const FIXED_STATE_BYTES: u64 =
    KDA_LAYERS * (64 * 128 * 128 * 4 + 3 * 3 * 64 * 128 * 2) + SPARSE_LAYERS * 3 * 2 * 128 * 2;

#[test]
fn glm5_3_flash_sizes_only_its_sparse_layers_per_token() {
    let cfg = glm5_3_flash_config();
    assert_eq!(FIXED_STATE_BYTES, 147_636_736);
    for ctx in [2048u64, 16384] {
        let e = estimate_kv_arch_from_config(&cfg, ctx, KVCacheMode::Fp16, 1).expect("estimate");
        assert_eq!(e.kind, KvArchKind::Hybrid);
        assert_eq!(
            e.total_bytes,
            SPARSE_LAYERS * SPARSE_BYTES_PER_TOKEN * ctx + FIXED_STATE_BYTES,
            "ctx {ctx}"
        );
        assert_eq!(
            e.marginal_bytes_per_token,
            SPARSE_LAYERS * SPARSE_BYTES_PER_TOKEN
        );
        assert!(e.detail.contains("KDA recurrent state"), "{}", e.detail);
    }
    // 2048 tokens: 24.8 MiB of sparse state; 16384 tokens: 198 MiB.
    let at = |ctx| {
        estimate_kv_arch_from_config(&cfg, ctx, KVCacheMode::Fp16, 1)
            .expect("estimate")
            .total_bytes
    };
    assert_eq!(at(2048) - FIXED_STATE_BYTES, 25_952_256);
    assert_eq!(at(16384) - FIXED_STATE_BYTES, 207_618_048);
}

#[test]
fn glm5_next_rounds_to_the_buffer_step_and_scales_with_batch() {
    let cfg = glm5_3_flash_config();
    let e = estimate_kv_arch_from_config(&cfg, 2049, KVCacheMode::Fp16, 3).expect("estimate");
    assert_eq!(
        e.total_bytes,
        3 * (SPARSE_LAYERS * SPARSE_BYTES_PER_TOKEN * 2304 + FIXED_STATE_BYTES)
    );
    // The slots hold activation-dtype rows whatever the KV mode is.
    let int8 = estimate_kv_arch_from_config(&cfg, 2048, KVCacheMode::Int8, 1).expect("int8");
    let fp16 = estimate_kv_arch_from_config(&cfg, 2048, KVCacheMode::Fp16, 1).expect("fp16");
    assert_eq!(int8.total_bytes, fp16.total_bytes);
}

#[test]
fn glm5_next_shared_layers_keep_the_latent_alone() {
    let mut cfg = glm5_3_flash_config();
    // Layer 7 (the second sparse layer) reuses layer 3's selection.
    cfg["text_config"]["indexer_types"][7] = json!("shared");
    let e = estimate_kv_arch_from_config(&cfg, 2048, KVCacheMode::Fp16, 1).expect("estimate");
    let full = SPARSE_LAYERS - 1;
    let fixed = KDA_LAYERS * (64 * 128 * 128 * 4 + 3 * 3 * 64 * 128 * 2) + full * 3 * 2 * 128 * 2;
    assert_eq!(
        e.total_bytes,
        (full * SPARSE_BYTES_PER_TOKEN + 512 * 2) * 2048 + fixed
    );
}

/// The same stack in float32: every activation-dtype row doubles, the pooled
/// keys and the KDA state do not.
const F32_SPARSE_BYTES_PER_TOKEN: u64 = (512 + 128 / 4) * 4;
const F32_FIXED_STATE_BYTES: u64 =
    KDA_LAYERS * (64 * 128 * 128 * 4 + 3 * 3 * 64 * 128 * 4) + SPARSE_LAYERS * 3 * 2 * 128 * 4;

const NORM: &str = "model.language_model.norm.weight";
const SHARD: &str = "model-00002-of-00002.safetensors";

/// The published config without its `dtype`.
fn silent_config() -> Value {
    let mut cfg = glm5_3_flash_config();
    let text = cfg["text_config"].as_object_mut().expect("text_config");
    assert_eq!(text.remove("dtype"), Some(json!("bfloat16")));
    assert!(cfg.get("dtype").is_none() && cfg.get("torch_dtype").is_none());
    cfg
}

/// A header-only safetensors file: the sizing must never read tensor data.
fn write_header(dir: &Path, name: &str, tensors: &[(&str, &str)]) {
    let header: serde_json::Map<String, Value> = tensors
        .iter()
        .map(|(tensor, dtype)| {
            let meta = json!({"dtype": dtype, "shape": [8], "data_offsets": [0, 0]});
            ((*tensor).to_string(), meta)
        })
        .collect();
    let header = Value::Object(header).to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    std::fs::write(dir.join(name), bytes).expect("write shard");
}

fn model_dir(cfg: &Value) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("config.json"), cfg.to_string()).expect("config.json");
    dir
}

fn total(dir: &Path, ctx: u64) -> u64 {
    estimate_kv_arch(dir, ctx, KVCacheMode::Fp16, 1)
        .expect("estimate")
        .total_bytes
}

const BF16_TOTAL_2048: u64 = SPARSE_LAYERS * SPARSE_BYTES_PER_TOKEN * 2048 + FIXED_STATE_BYTES;
const F32_TOTAL_2048: u64 =
    SPARSE_LAYERS * F32_SPARSE_BYTES_PER_TOKEN * 2048 + F32_FIXED_STATE_BYTES;

/// Issue #3895: a float32 checkpoint whose config names no dtype was sized at
/// two bytes per activation element.
#[test]
fn glm5_next_reads_the_dtype_from_the_weights_when_the_config_is_silent() {
    for norm in [
        NORM,
        "language_model.model.norm.weight",
        "model.norm.weight",
    ] {
        // One file: the quantized planes and the vision norm are not asked.
        let dir = model_dir(&silent_config());
        let tensors = [
            ("model.language_model.embed_tokens.weight", "U32"),
            ("model.visual.post_layernorm.weight", "BF16"),
            (norm, "F32"),
        ];
        write_header(dir.path(), "model.safetensors", &tensors);
        assert_eq!(total(dir.path(), 2048), F32_TOTAL_2048, "{norm}");
    }

    // Sharded: the index names the one shard that has to be opened.
    let dir = model_dir(&silent_config());
    let index = json!({"weight_map": {
        "model.language_model.embed_tokens.weight": "model-00001-of-00002.safetensors",
        NORM: SHARD,
    }});
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        index.to_string(),
    )
    .expect("index");
    std::fs::write(dir.path().join("model-00001-of-00002.safetensors"), b"x").expect("shard 1");
    write_header(dir.path(), SHARD, &[(NORM, "F32")]);
    assert_eq!(total(dir.path(), 2048), F32_TOTAL_2048, "sharded");
    let estimate = estimate_kv_arch(dir.path(), 1, KVCacheMode::Fp16, 1).expect("estimate");
    assert_eq!(
        estimate.marginal_bytes_per_token,
        SPARSE_LAYERS * F32_SPARSE_BYTES_PER_TOKEN
    );
    // The other path-based entry points size the same checkpoint.
    let advisor = crate::execution::quant_advisor::estimate_kv_cache_bytes_from_path(
        dir.path(),
        2048,
        KVCacheMode::Fp16,
    );
    assert_eq!(advisor, Some(F32_TOTAL_2048));
    let snapshot = crate::server::prompt_cache::snapshot_sizing::recommend_model_snapshot_capacity(
        dir.path(),
        2048,
        0,
        1,
        KVCacheMode::Fp16,
    );
    let entry = snapshot.expect("a hybrid is snapshot-sized").entry_bytes as u64;
    assert_eq!(entry, F32_TOTAL_2048);

    // Half-precision weights keep the two-byte size.
    for tag in ["BF16", "F16"] {
        let dir = model_dir(&silent_config());
        write_header(dir.path(), "model.safetensors", &[(NORM, tag)]);
        assert_eq!(total(dir.path(), 2048), BF16_TOTAL_2048, "{tag}");
    }
}

#[test]
fn glm5_next_keeps_the_two_byte_size_without_a_readable_header() {
    let no_weights = model_dir(&silent_config());
    assert_eq!(total(no_weights.path(), 2048), BF16_TOTAL_2048);

    let garbage = model_dir(&silent_config());
    std::fs::write(garbage.path().join("model.safetensors"), b"not a header").expect("write");
    assert_eq!(total(garbage.path(), 2048), BF16_TOTAL_2048);

    let no_norm = model_dir(&silent_config());
    let other = [("model.visual.post_layernorm.weight", "F32")];
    write_header(no_norm.path(), "model.safetensors", &other);
    assert_eq!(total(no_norm.path(), 2048), BF16_TOTAL_2048);

    // An index entry pointing outside the model directory is never opened.
    let outside = tempfile::tempdir().expect("tempdir");
    write_header(outside.path(), "x.safetensors", &[(NORM, "F32")]);
    let escape = model_dir(&silent_config());
    let target = outside.path().join("x.safetensors");
    let index = json!({"weight_map": {NORM: target.to_str().expect("utf8 path")}});
    std::fs::write(
        escape.path().join("model.safetensors.index.json"),
        index.to_string(),
    )
    .expect("index");
    assert_eq!(total(escape.path(), 2048), BF16_TOTAL_2048);
}

#[test]
fn glm5_next_declared_dtype_wins_over_the_weights() {
    let declared = model_dir(&glm5_3_flash_config());
    write_header(declared.path(), "model.safetensors", &[(NORM, "F32")]);
    assert_eq!(total(declared.path(), 2048), BF16_TOTAL_2048);

    let mut cfg = silent_config();
    cfg["text_config"]["torch_dtype"] = json!("float32");
    let declared = model_dir(&cfg);
    write_header(declared.path(), "model.safetensors", &[(NORM, "BF16")]);
    assert_eq!(total(declared.path(), 2048), F32_TOTAL_2048);
}
