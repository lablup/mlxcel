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
/// Bytes per element of a bf16-activation KDA `[64, 128, 128]` state: the
/// Metal kernel stores it in the dtype of `q` (2), every other backend keeps
/// it in float32 (4) (issue #3953).
const KDA_STATE_BYTES_BF16: u64 = if cfg!(target_os = "macos") { 2 } else { 4 };
/// Per KDA layer: the `[64, 128, 128]` state plus a bf16 `[3, 3 * 64 * 128]`
/// conv window; per indexer layer: at most 3 pending bf16 key and gate rows.
const FIXED_STATE_BYTES: u64 = KDA_LAYERS
    * (64 * 128 * 128 * KDA_STATE_BYTES_BF16 + 3 * 3 * 64 * 128 * 2)
    + SPARSE_LAYERS * 3 * 2 * 128 * 2;

#[test]
fn glm5_3_flash_sizes_only_its_sparse_layers_per_token() {
    let cfg = glm5_3_flash_config();
    assert_eq!(
        FIXED_STATE_BYTES,
        if cfg!(target_os = "macos") {
            76_333_568
        } else {
            147_636_736
        }
    );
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
    let fixed = KDA_LAYERS * (64 * 128 * 128 * KDA_STATE_BYTES_BF16 + 3 * 3 * 64 * 128 * 2)
        + full * 3 * 2 * 128 * 2;
    assert_eq!(
        e.total_bytes,
        (full * SPARSE_BYTES_PER_TOKEN + 512 * 2) * 2048 + fixed
    );
}

/// The same stack in float32: every activation-dtype row doubles, the pooled
/// keys do not, and the KDA state is already four bytes on every backend.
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

/// The header-derived dtype cache is one process-global entry, so a test that
/// expects consecutive lookups to share it must not race another test that
/// looks up a different directory. Tests touching the global cache take this
/// lock for their whole body.
fn cache_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

const BF16_TOTAL_2048: u64 = SPARSE_LAYERS * SPARSE_BYTES_PER_TOKEN * 2048 + FIXED_STATE_BYTES;
const F32_TOTAL_2048: u64 =
    SPARSE_LAYERS * F32_SPARSE_BYTES_PER_TOKEN * 2048 + F32_FIXED_STATE_BYTES;

/// Issue #3895: a float32 checkpoint whose config names no dtype was sized at
/// two bytes per activation element.
#[test]
fn glm5_next_reads_the_dtype_from_the_weights_when_the_config_is_silent() {
    let _serial = cache_lock();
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
    let _serial = cache_lock();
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

/// Issue #3953: the headers decide the activation dtype, and the declared
/// dtype is only used when they give no answer.
#[test]
fn glm5_next_header_dtype_wins_over_the_declared_dtype() {
    let _serial = cache_lock();
    let declared = model_dir(&glm5_3_flash_config());
    write_header(declared.path(), "model.safetensors", &[(NORM, "F32")]);
    assert_eq!(total(declared.path(), 2048), F32_TOTAL_2048);

    let mut cfg = silent_config();
    cfg["text_config"]["torch_dtype"] = json!("float32");
    let declared = model_dir(&cfg);
    write_header(declared.path(), "model.safetensors", &[(NORM, "BF16")]);
    assert_eq!(total(declared.path(), 2048), BF16_TOTAL_2048);
}

const SCALES: &str = "model.language_model.layers.3.self_attn.kv_a_proj_with_mqa.scales";
const FUSED_SCALES: &str = "language_model.model.layers.3.self_attn.qkv_a_proj.scales";

/// Issue #3953: MLX promotes a half-precision norm with float16 quantization
/// scales to float32, so the activation rows are float32 even when the config
/// declares bfloat16. Every path-based entry point must size the same.
#[test]
fn glm5_next_promotes_norm_and_scales_to_the_runtime_dtype() {
    let _serial = cache_lock();
    for cfgs in [
        glm5_3_flash_config(), // dtype: bfloat16 declared
        silent_config(),
    ] {
        for scales in [SCALES, FUSED_SCALES] {
            let dir = model_dir(&cfgs);
            write_header(
                dir.path(),
                "model.safetensors",
                &[(NORM, "BF16"), (scales, "F16")],
            );
            assert_eq!(total(dir.path(), 2048), F32_TOTAL_2048, "{scales}");
            let advisor = crate::execution::quant_advisor::estimate_kv_cache_bytes_from_path(
                dir.path(),
                2048,
                KVCacheMode::Fp16,
            );
            assert_eq!(advisor, Some(F32_TOTAL_2048), "advisor {scales}");
            let snapshot =
                crate::server::prompt_cache::snapshot_sizing::recommend_model_snapshot_capacity(
                    dir.path(),
                    2048,
                    0,
                    1,
                    KVCacheMode::Fp16,
                );
            let entry = snapshot.expect("a hybrid is snapshot-sized").entry_bytes as u64;
            assert_eq!(entry, F32_TOTAL_2048, "snapshot {scales}");
        }
    }

    // Equal half-precision tags, and a norm with no scales, keep two bytes.
    for (norm, scales) in [("BF16", Some("BF16")), ("F16", Some("F16")), ("BF16", None)] {
        let dir = model_dir(&silent_config());
        let mut tensors: Vec<(&str, &str)> = vec![(NORM, norm)];
        if let Some(scales) = scales {
            tensors.push((SCALES, scales));
        }
        write_header(dir.path(), "model.safetensors", &tensors);
        assert_eq!(
            total(dir.path(), 2048),
            BF16_TOTAL_2048,
            "norm {norm} scales {scales:?}"
        );
    }
}

/// Issue #3953: the declared dtype is parsed strictly, including on the
/// wrapper. `auto` and unknown values are skipped, and `torch.` is stripped.
#[test]
fn glm5_next_declared_dtype_is_parsed_strictly_on_text_and_wrapper() {
    let _serial = cache_lock();
    // Wrapper float32 with a silent text section.
    let mut cfg = silent_config();
    cfg["dtype"] = json!("float32");
    let dir = model_dir(&cfg);
    assert_eq!(total(dir.path(), 2048), F32_TOTAL_2048, "wrapper dtype");

    // Text `torch.float32`.
    let mut cfg = silent_config();
    cfg["text_config"]["torch_dtype"] = json!("torch.float32");
    let dir = model_dir(&cfg);
    assert_eq!(total(dir.path(), 2048), F32_TOTAL_2048, "text torch_dtype");

    // Text `auto` with a wrapper float32.
    let mut cfg = silent_config();
    cfg["text_config"]["dtype"] = json!("auto");
    cfg["dtype"] = json!("float32");
    let dir = model_dir(&cfg);
    assert_eq!(
        total(dir.path(), 2048),
        F32_TOTAL_2048,
        "auto skipped, wrapper used"
    );

    // `auto` alone keeps two bytes.
    let mut cfg = silent_config();
    cfg["text_config"]["dtype"] = json!("auto");
    let dir = model_dir(&cfg);
    assert_eq!(total(dir.path(), 2048), BF16_TOTAL_2048, "auto alone");
}

/// Issue #3953: an all-BF16 checkpoint charges the KDA state at two bytes on
/// macOS, float32 elsewhere, and an F32 checkpoint charges four bytes.
#[test]
fn glm5_next_charges_the_kda_state_at_its_stored_dtype() {
    let mut bf16 = silent_config();
    bf16["text_config"]["dtype"] = json!("bfloat16");
    let e = estimate_kv_arch_from_config(&bf16, 2048, KVCacheMode::Fp16, 1).expect("estimate");
    assert_eq!(e.total_bytes, BF16_TOTAL_2048);

    let mut f32_cfg = silent_config();
    f32_cfg["text_config"]["dtype"] = json!("float32");
    let e = estimate_kv_arch_from_config(&f32_cfg, 2048, KVCacheMode::Fp16, 1).expect("estimate");
    assert_eq!(e.total_bytes, F32_TOTAL_2048);
    // The F32 state is four bytes on every backend; the bf16 one is two on
    // macOS (Metal kernel) and four elsewhere. The conv window and pending
    // rows also widen, since they follow the activation dtype.
    let state_diff = KDA_LAYERS * 64 * 128 * 128 * (4 - KDA_STATE_BYTES_BF16);
    let conv_diff = KDA_LAYERS * 3 * 3 * 64 * 128 * 2;
    let pending_diff = SPARSE_LAYERS * 3 * 2 * 128 * 2;
    assert_eq!(
        F32_FIXED_STATE_BYTES - FIXED_STATE_BYTES,
        state_diff + conv_diff + pending_diff
    );
}

/// The MTP layer (index 45 of GLM-5.3-Flash-4bit, past `num_hidden_layers`)
/// is dropped by the loader, so its scales must not decide the activation
/// width. `layers.45` sorts before `layers.7`, so a first-match lookup that
/// did not skip it would read the MTP tag.
#[test]
fn glm5_next_ignores_the_mtp_layer_scales() {
    let _serial = cache_lock();
    let dir = model_dir(&silent_config());
    write_header(
        dir.path(),
        "model.safetensors",
        &[
            (NORM, "BF16"),
            (
                "model.language_model.layers.45.self_attn.kv_a_proj_with_mqa.scales",
                "F16",
            ),
            (
                "model.language_model.layers.7.self_attn.kv_a_proj_with_mqa.scales",
                "BF16",
            ),
        ],
    );
    assert_eq!(total(dir.path(), 2048), BF16_TOTAL_2048);

    let key = "model.language_model.layers.45.self_attn.kv_a_proj_with_mqa.scales";
    assert!(crate::models::glm5_next::sanitize::is_kv_a_proj_scales_key(
        key, None
    ));
    assert!(!crate::models::glm5_next::sanitize::is_kv_a_proj_scales_key(key, Some(45)));
    assert!(crate::models::glm5_next::sanitize::is_kv_a_proj_scales_key(
        "model.language_model.layers.44.self_attn.kv_a_proj_with_mqa.scales",
        Some(45)
    ));
}

/// Issue #3953: the one-entry cache reads an unchanged directory once, and
/// reads again when a shard is rewritten or the directory changes.
#[test]
fn glm5_next_dtype_cache_reads_once_per_unchanged_directory() {
    use std::cell::Cell;

    let cache = super::glm5_next_arch::ActivationDtypeCache::default();
    let dir = model_dir(&silent_config());
    write_header(dir.path(), "model.safetensors", &[(NORM, "BF16")]);

    let reads = Cell::new(0);
    let read = || {
        reads.set(reads.get() + 1);
        Ok(Some("float32"))
    };
    for _ in 0..7 {
        assert_eq!(cache.get(dir.path(), None, read), Ok(Some("float32")));
    }
    assert_eq!(reads.get(), 1, "seven lookups read once");

    // A rewritten shard (different length) is read again.
    write_header(
        dir.path(),
        "model.safetensors",
        &[(NORM, "BF16"), (SCALES, "F16")],
    );
    assert_eq!(cache.get(dir.path(), None, read), Ok(Some("float32")));
    assert_eq!(reads.get(), 2, "a rewritten shard reads again");

    // A different directory is read again.
    let other = model_dir(&silent_config());
    write_header(other.path(), "model.safetensors", &[(NORM, "BF16")]);
    assert_eq!(cache.get(other.path(), None, read), Ok(Some("float32")));
    assert_eq!(reads.get(), 3, "a different directory reads again");

    // A failed lookup is cached too.
    let third = model_dir(&silent_config());
    write_header(third.path(), "model.safetensors", &[(NORM, "BF16")]);
    let failing = Cell::new(0);
    let fail = || {
        failing.set(failing.get() + 1);
        Err("unreadable".to_string())
    };
    for _ in 0..3 {
        assert!(cache.get(third.path(), None, fail).is_err());
    }
    assert_eq!(failing.get(), 1, "a failed lookup is cached");
}

/// Issue #3953: `estimate_kv_arch`, `estimate_kv_cache_bytes_from_path` and
/// the snapshot sizing all reach the dtype through the shared cache, so a
/// same-length, same-mtime rewrite of the header is answered from it.
#[test]
fn glm5_next_path_estimators_go_through_the_dtype_cache() {
    let _serial = cache_lock();
    let dir = model_dir(&silent_config());
    let shard = dir.path().join("model.safetensors");
    let write_padded = |dtype: &str, pad: usize| {
        let mut header = json!({
            "model.language_model.norm.weight": {
                "dtype": dtype,
                "shape": [8],
                "data_offsets": [0, 0]
            }
        })
        .to_string();
        // Pad inside the trailing brace so both variants have the same length.
        header.pop();
        let header = format!("{header}{}}}", " ".repeat(pad));
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        std::fs::write(&shard, bytes).expect("write header");
    };

    // The BF16 JSON is one byte longer than the F32 one: pad F32 by one to
    // make the two headers the same length.
    write_padded("F32", 1);
    let modified = std::fs::metadata(&shard).expect("meta").modified().ok();
    assert_eq!(total(dir.path(), 2048), F32_TOTAL_2048, "first read");

    // Rewrite at the same length and restore mtime: the key is unchanged.
    write_padded("BF16", 0);
    if let Some(modified) = modified {
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&shard)
            .expect("open");
        file.set_modified(modified).expect("restore mtime");
    }
    assert_eq!(total(dir.path(), 2048), F32_TOTAL_2048, "cached answer");
    assert_eq!(
        crate::execution::quant_advisor::estimate_kv_cache_bytes_from_path(
            dir.path(),
            2048,
            KVCacheMode::Fp16,
        ),
        Some(F32_TOTAL_2048),
        "advisor shares the cache"
    );
    let snapshot = crate::server::prompt_cache::snapshot_sizing::recommend_model_snapshot_capacity(
        dir.path(),
        2048,
        0,
        1,
        KVCacheMode::Fp16,
    );
    assert_eq!(
        snapshot.expect("a hybrid is snapshot-sized").entry_bytes as u64,
        F32_TOTAL_2048,
        "snapshot sizing shares the cache"
    );

    // A different length busts the cache and reads the new header.
    write_padded("BF16", 4);
    if let Some(modified) = modified {
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&shard)
            .expect("open");
        file.set_modified(modified).expect("restore mtime");
    }
    assert_eq!(total(dir.path(), 2048), BF16_TOTAL_2048, "rewritten shard");
}

/// Issue #3953: every prefix `rename_prefix` accepts names the same
/// `kv_a_proj_with_mqa` scales tensor; the fused `qkv_a_proj` that the
/// sanitizer splits is matched too, and no other tensor is.
#[test]
fn glm5_next_scales_predicate_covers_every_accepted_prefix() {
    for key in [
        "model.layers.3.self_attn.kv_a_proj_with_mqa.scales",
        "model.language_model.layers.3.self_attn.kv_a_proj_with_mqa.scales",
        "language_model.model.layers.3.self_attn.kv_a_proj_with_mqa.scales",
        "model.layers.3.self_attn.qkv_a_proj.scales",
        "model.language_model.layers.3.self_attn.qkv_a_proj.scales",
        "language_model.model.layers.3.self_attn.qkv_a_proj.scales",
    ] {
        assert!(
            crate::models::glm5_next::sanitize::is_kv_a_proj_scales_key(key, None),
            "{key}"
        );
    }
    for key in [
        "model.layers.3.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.3.self_attn.kv_a_proj_with_mqa.biases",
        "model.layers.3.self_attn.qkv_proj.scales",
        "model.layers.x.self_attn.kv_a_proj_with_mqa.scales",
        "visual.blocks.3.self_attn.kv_a_proj_with_mqa.scales",
        "model.layers.3.mlp.scales",
        "model.norm.weight",
    ] {
        assert!(
            !crate::models::glm5_next::sanitize::is_kv_a_proj_scales_key(key, None),
            "{key}"
        );
    }
}
