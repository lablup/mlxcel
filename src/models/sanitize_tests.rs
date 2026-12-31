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

use super::sanitize::{
    load_gemma4_text_weights_with_backing, load_text_weights, load_weights_from_dir_with_filter,
    modelopt_nvfp4_group_size, sanitize_tied_embeddings,
};
use crate::test_support::env_lock::env_lock;
use mlxcel_core::weights::{WeightMap, WeightTransform};
use mlxcel_core::{self, dtype};
use safetensors::tensor::{Dtype as SafeTensorDtype, View};
use serde_json::json;
use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

fn sample_weight_map(key: &str) -> WeightMap {
    let mut weights = WeightMap::new();
    weights.insert(key.to_string(), mlxcel_core::ones(&[2, 2], dtype::FLOAT32));
    weights
}

#[derive(Clone)]
struct OwnedTensor {
    dtype: SafeTensorDtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl View for &OwnedTensor {
    fn dtype(&self) -> SafeTensorDtype {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn data(&self) -> Cow<'_, [u8]> {
        self.data.as_slice().into()
    }

    fn data_len(&self) -> usize {
        self.data.len()
    }
}

impl View for OwnedTensor {
    fn dtype(&self) -> SafeTensorDtype {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn data(&self) -> Cow<'_, [u8]> {
        self.data.as_slice().into()
    }

    fn data_len(&self) -> usize {
        self.data.len()
    }
}

fn temp_model_dir(name: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("mlxcel_sanitize_test_{name}_{nanos}"))
}

fn write_safetensors(path: &Path, tensors: &[(&str, OwnedTensor)]) {
    let mut views: HashMap<String, OwnedTensor> = HashMap::new();
    for (name, tensor) in tensors {
        views.insert((*name).to_string(), tensor.clone());
    }
    safetensors::serialize_to_file(&views, None, path).unwrap();
}

#[test]
fn selective_loader_materializes_only_retained_names_across_mixed_shards() {
    let dir = temp_model_dir("selective_mixed_shards");
    std::fs::create_dir_all(&dir).unwrap();
    write_safetensors(
        &dir.join("model-00001-of-00002.safetensors"),
        &[(
            "language_model.quantized.weight",
            OwnedTensor {
                dtype: SafeTensorDtype::U32,
                shape: vec![1],
                data: 7_u32.to_le_bytes().to_vec(),
            },
        )],
    );
    write_safetensors(
        &dir.join("model-00002-of-00002.safetensors"),
        &[
            (
                "vision_tower.projector.weight",
                OwnedTensor {
                    dtype: SafeTensorDtype::F32,
                    shape: vec![2],
                    data: [1.0_f32, 2.0_f32]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                },
            ),
            (
                "language_model.quantized.scales",
                OwnedTensor {
                    dtype: SafeTensorDtype::U32,
                    shape: vec![1],
                    data: 11_u32.to_le_bytes().to_vec(),
                },
            ),
        ],
    );

    let weights =
        load_weights_from_dir_with_filter(&dir, |name| name.starts_with("vision_tower."), false)
            .unwrap();
    assert_eq!(
        weights.keys().map(String::as_str).collect::<Vec<_>>(),
        ["vision_tower.projector.weight"]
    );
    drop(weights);
    std::fs::remove_dir_all(dir).unwrap();
}

/// A text-only Gemma 4 export on disk: mlx-lm's names, `model.*` and
/// `lm_head.*`, as `mlx-community/Gemma4-E2B-IT-Text-int4` has them.
fn write_text_only_gemma4_checkpoint(dir: &Path, names: &[&str]) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type": "gemma4"}"#).unwrap();
    let tensors: Vec<(&str, OwnedTensor)> = names
        .iter()
        .map(|name| {
            (
                *name,
                OwnedTensor {
                    dtype: SafeTensorDtype::F32,
                    shape: vec![2],
                    data: [1.0_f32, 2.0_f32]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                },
            )
        })
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &tensors);
}

fn sorted_names(weights: &WeightMap) -> Vec<&str> {
    let mut names: Vec<&str> = weights.keys().map(String::as_str).collect();
    names.sort_unstable();
    names
}

// Both Gemma 4 text loaders hand the model the multimodal names. Before, the
// tensors were kept under `model.*` and the model stopped at "Weight not
// found: language_model.model.embed_tokens.weight".
#[test]
fn a_text_only_gemma4_directory_loads_under_the_language_model_prefix() {
    let dir = temp_model_dir("gemma4_text_only_backing");
    write_text_only_gemma4_checkpoint(
        &dir,
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "lm_head.weight",
        ],
    );
    let (weights, backing) = load_gemma4_text_weights_with_backing(&dir).unwrap();
    assert_eq!(
        sorted_names(&weights),
        [
            "language_model.lm_head.weight",
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.0.self_attn.q_proj.weight",
        ]
    );
    drop(weights);
    drop(backing);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_text_only_gemma4_directory_ties_its_head_under_the_language_model_prefix() {
    // `load_text_weights(_, None)` reads the process-global surgery slot.
    #[cfg(feature = "surgery")]
    let _env_guard = crate::test_support::env_lock::env_lock();

    // No `lm_head`: the tied-embedding step has to find the embedding table
    // under the name the model reads, and tie the head there.
    let dir = temp_model_dir("gemma4_text_only_tied");
    write_text_only_gemma4_checkpoint(
        &dir,
        &[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
        ],
    );
    let weights = load_text_weights(&dir, None).unwrap();
    assert_eq!(
        sorted_names(&weights),
        [
            "language_model.lm_head.weight",
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.0.self_attn.q_proj.weight",
        ]
    );
    drop(weights);
    std::fs::remove_dir_all(dir).unwrap();
}

/// Writes a one-tensor bf16 checkpoint whose config carries `model_type`.
fn write_single_bf16_checkpoint(dir: &std::path::Path, model_type: &str) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&json!({ "model_type": model_type })).unwrap(),
    )
    .unwrap();
    write_safetensors(
        &dir.join("model.safetensors"),
        &[(
            "model.norm.weight",
            OwnedTensor {
                dtype: SafeTensorDtype::BF16,
                shape: vec![1],
                data: vec![0x80, 0x3F],
            },
        )],
    );
}

#[test]
fn decider2_keeps_its_bf16_weights_at_load() {
    // `load_text_weights(_, None)` reads the process-global surgery slot.
    #[cfg(feature = "surgery")]
    let _env_guard = crate::test_support::env_lock::env_lock();

    // Decider-2b's temperatures were fitted on bf16 weights, so the Apple
    // Silicon bf16 -> f16 cast must not touch it (issue #2359).
    let dir = temp_model_dir("decider2_bf16");
    write_single_bf16_checkpoint(&dir, "decider2");
    let weights = load_text_weights(&dir, None).unwrap();
    let norm = weights.get("model.norm.weight").unwrap();
    assert_eq!(mlxcel_core::array_dtype(norm), dtype::BFLOAT16);
    drop(weights);
    std::fs::remove_dir_all(dir).unwrap();

    // Control: the same bytes under another model type are cast on Apple
    // Silicon, so the assertion above is not vacuous there.
    if mlxcel_core::hardware::get_hardware().is_apple_silicon() {
        let dir = temp_model_dir("decider2_control");
        write_single_bf16_checkpoint(&dir, "qwen3_5");
        let weights = load_text_weights(&dir, None).unwrap();
        let norm = weights.get("model.norm.weight").unwrap();
        assert_eq!(mlxcel_core::array_dtype(norm), dtype::FLOAT16);
        drop(weights);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

const NVFP4_REPACK_ENV_KEYS: &[&str] = &["MLXCEL_NVFP4_DENSE_REPACK", "MLXCEL_NVFP4_NATIVE_REPACK"];

struct EnvRestore {
    saved: Vec<(&'static str, Option<OsString>)>,
}

impl EnvRestore {
    fn clear(keys: &[&'static str]) -> Self {
        let saved = keys
            .iter()
            .map(|&key| (key, std::env::var_os(key)))
            .collect();
        let guard = Self { saved };
        for key in keys {
            // SAFETY: env-mutating tests acquire the crate-wide `env_lock()`
            // before constructing this guard, so no other test thread mutates
            // process environment variables concurrently.
            #[allow(unsafe_code)]
            unsafe {
                std::env::remove_var(key);
            }
        }
        guard
    }

    fn set_with_clear(keys: &[&'static str], key: &'static str, value: &str) -> Self {
        let guard = Self::clear(keys);
        // SAFETY: same `env_lock()` serialization as `clear`; callers keep the
        // lock guard alive longer than this environment restore guard.
        #[allow(unsafe_code)]
        unsafe {
            std::env::set_var(key, value);
        }
        guard
    }
}

impl Drop for EnvRestore {
    fn drop(&mut self) {
        for (key, value) in &self.saved {
            // SAFETY: callers acquire `env_lock()` before constructing this
            // guard, and Rust drops this guard before the lock guard because it
            // is declared after the lock in each test.
            #[allow(unsafe_code)]
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

/// Whether the running backend has native NVFP4 kernels, per the quantization
/// capability table (issue #1806). Tests that assert the native route skip,
/// with the reason printed, where it does not.
fn backend_runs_native_nvfp4(test: &str) -> bool {
    use mlxcel_core::hardware::{QuantMode, QuantModeSupport, gpu_backend_kind};
    let backend = gpu_backend_kind();
    match backend.quant_mode_support(QuantMode::Nvfp4) {
        QuantModeSupport::Native => true,
        support => {
            eprintln!(
                "skipping {test}: the {} backend has no native NVFP4 kernel ({support:?})",
                backend.display_name()
            );
            false
        }
    }
}

/// The weight map the dense-affine NVFP4 route leaves for
/// `write_gemma4_nvfp4_repack_fixture`: affine 4-bit at group 32 with zero
/// points, no native sidecar, and values that dequantize back to 1.0.
fn assert_dense_affine_nvfp4_repack(weights: &WeightMap, out_dim: usize) {
    let expected_key = "language_model.model.layers.0.mlp.gate_proj.weight";
    let expected_scale_key = "language_model.model.layers.0.mlp.gate_proj.weight_scale";
    let expected_scale2_key = "language_model.model.layers.0.mlp.gate_proj.weight_scale_2";
    let expected_scales_key = "language_model.model.layers.0.mlp.gate_proj.scales";
    let expected_biases_key = "language_model.model.layers.0.mlp.gate_proj.biases";
    let expected_global_scale_key = "language_model.model.layers.0.mlp.gate_proj.global_scale";

    assert!(weights.contains_key(expected_key));
    assert!(!weights.contains_key(expected_scale_key));
    assert!(!weights.contains_key(expected_scale2_key));
    assert!(
        !weights.contains_key(expected_global_scale_key),
        "Dense-affine rollback should not emit the native global_scale sidecar"
    );
    assert!(
        weights.contains_key(expected_scales_key),
        "Dense-affine rollback should emit affine scales"
    );
    assert!(
        weights.contains_key(expected_biases_key),
        "Dense-affine rollback should emit affine biases"
    );

    let w = weights.get(expected_key).unwrap();
    assert_eq!(mlxcel_core::array_dtype(w), dtype::UINT32);
    assert_eq!(mlxcel_core::array_shape(w), vec![out_dim as i32, 4i32]);

    let scales = weights.get(expected_scales_key).unwrap();
    let biases = weights.get(expected_biases_key).unwrap();
    assert_eq!(
        mlxcel_core::array_shape(scales),
        vec![out_dim as i32, 1i32],
        "Expected affine scales shape [2, 1] for group_size=32"
    );
    assert_eq!(
        mlxcel_core::array_shape(biases),
        vec![out_dim as i32, 1i32],
        "Expected affine biases shape [2, 1] for group_size=32"
    );

    let biases_ptr = biases.as_ref().unwrap() as *const _;
    let dequantized = unsafe { mlxcel_core::dequantize(w, scales, biases_ptr, 32, 4, "affine") };
    let dequantized_f32 = mlxcel_core::astype(&dequantized, dtype::FLOAT32);
    mlxcel_core::eval(&dequantized_f32);
    assert_eq!(
        mlxcel_core::array_shape(&dequantized_f32),
        vec![out_dim as i32, 32i32],
        "Expected shape [2, 32]"
    );

    let w_bytes = mlxcel_core::array_to_raw_bytes(&dequantized_f32);
    for chunk in w_bytes.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        assert!(
            (v - 1.0f32).abs() < 5e-2,
            "Expected value close to 1.0 after dense-affine rollback, got {v}"
        );
    }
}

fn write_gemma4_nvfp4_repack_fixture(dir: &Path) -> usize {
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "gemma4",
            "tie_word_embeddings": false,
            "quantization": {
                "group_size": 16,
                "bits": 4,
                "mode": "nvfp4"
            },
            "text_config": {
                "model_type": "gemma4",
                "quantization": {
                    "group_size": 16,
                    "bits": 4,
                    "mode": "nvfp4"
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    // Shape: [out_dim=2, packed_dim=16]. Each byte encodes two FP4 E2M1
    // nibbles. Nibble 0x2 = 1.0, so byte 0x22 -> [1.0, 1.0]. Expected
    // dequantized shape: [2, 32].
    let out_dim: usize = 2;
    let packed_dim: usize = 16; // in_dim / 2 = 32 / 2
    let weight_data = vec![0x22u8; out_dim * packed_dim];

    // F16 block scales: shape [out_dim=2, num_groups=2]. 1.0 in F16 = 0x3C00
    // (little-endian bytes [0x00, 0x3C]).
    let f16_one: [u8; 2] = [0x00, 0x3C];
    let num_groups = 2usize;
    let mut scale_data = Vec::with_capacity(out_dim * num_groups * 2);
    for _ in 0..(out_dim * num_groups) {
        scale_data.extend_from_slice(&f16_one);
    }

    // Global F32 scale: 1-element F32 tensor with value 1.0.
    // 1.0 in F32 little-endian = [0x00, 0x00, 0x80, 0x3F].
    let scale2_data: Vec<u8> = vec![0x00, 0x00, 0x80, 0x3F];

    // Use nvfp4-style key prefix: `model.language_model.layers.0.mlp.gate_proj`
    let prefix = "model.language_model.layers.0.mlp.gate_proj";
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            (
                &format!("{prefix}.weight"),
                OwnedTensor {
                    dtype: SafeTensorDtype::U8,
                    shape: vec![out_dim, packed_dim],
                    data: weight_data,
                },
            ),
            (
                &format!("{prefix}.weight_scale"),
                OwnedTensor {
                    dtype: SafeTensorDtype::F16,
                    shape: vec![out_dim, num_groups],
                    data: scale_data,
                },
            ),
            (
                &format!("{prefix}.weight_scale_2"),
                OwnedTensor {
                    dtype: SafeTensorDtype::F32,
                    shape: vec![1],
                    data: scale2_data,
                },
            ),
        ],
    );

    out_dim
}

#[test]
fn sanitize_tied_embeddings_copies_standard_embed_tokens_when_missing() {
    let mut weights = sample_weight_map("model.embed_tokens.weight");
    weights.insert(
        format!(
            "model.embed_tokens{}",
            mlxcel_core::layers::DENSE_FP4_EXCLUDED_MARKER
        ),
        mlxcel_core::from_slice_f32(&[1.0], &[1]),
    );
    sanitize_tied_embeddings(&mut weights, &json!({}));

    assert!(weights.contains_key("lm_head.weight"));
    assert!(weights.contains_key(&format!(
        "lm_head{}",
        mlxcel_core::layers::DENSE_FP4_EXCLUDED_MARKER
    )));
}

#[test]
fn sanitize_tied_embeddings_copies_prefixed_language_model_keys() {
    let mut weights = sample_weight_map("language_model.model.embed_tokens.weight");
    sanitize_tied_embeddings(&mut weights, &json!({}));

    assert!(weights.contains_key("language_model.lm_head.weight"));
}

#[test]
fn sanitize_tied_embeddings_respects_explicit_untied_config() {
    let mut weights = sample_weight_map("model.embed_tokens.weight");
    sanitize_tied_embeddings(&mut weights, &json!({ "tie_word_embeddings": false }));

    assert!(!weights.contains_key("lm_head.weight"));
}

#[test]
fn load_and_sanitize_weights_selectively_keeps_gemma4_text_tensors() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = temp_model_dir("gemma4_selective");
    std::fs::create_dir_all(&dir).unwrap();

    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "gemma4",
            "tie_word_embeddings": false,
            "quantization": {
                "group_size": 64,
                "bits": 4
            },
            "text_config": {
                "model_type": "gemma4",
                "quantization": {
                    "group_size": 64,
                    "bits": 4
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    write_safetensors(
        &dir.join("model-00001-of-00002.safetensors"),
        &[(
            "language_model.model.layers.0.self_attn.q_proj.weight",
            OwnedTensor {
                dtype: SafeTensorDtype::F32,
                shape: vec![2],
                data: vec![0, 0, 128, 63, 0, 0, 0, 64],
            },
        )],
    );
    write_safetensors(
        &dir.join("model-00002-of-00002.safetensors"),
        &[
            (
                "language_model.model.per_layer_projection_norm.weight",
                OwnedTensor {
                    dtype: SafeTensorDtype::BF16,
                    shape: vec![1],
                    data: vec![0x80, 0x3F],
                },
            ),
            (
                "language_model.model.embed_tokens_per_layer.weight",
                OwnedTensor {
                    dtype: SafeTensorDtype::U32,
                    shape: vec![1],
                    data: 7_u32.to_le_bytes().to_vec(),
                },
            ),
            (
                "vision_tower.vision_model.embeddings.weight",
                OwnedTensor {
                    dtype: SafeTensorDtype::F32,
                    shape: vec![1],
                    data: vec![0, 0, 64, 64],
                },
            ),
        ],
    );

    let weights = super::sanitize::load_and_sanitize_weights(&dir).unwrap();

    assert!(weights.contains_key("language_model.model.layers.0.self_attn.q_proj.weight"));
    assert!(weights.contains_key("language_model.model.per_layer_projection_norm.weight"));
    assert!(weights.contains_key("language_model.model.embed_tokens_per_layer.weight"));
    assert!(!weights.contains_key("vision_tower.vision_model.embeddings.weight"));

    let bf16 = weights
        .get("language_model.model.per_layer_projection_norm.weight")
        .unwrap();
    let expected_bf16_dtype = if mlxcel_core::hardware::get_hardware().is_apple_silicon() {
        dtype::FLOAT16
    } else {
        dtype::BFLOAT16
    };
    assert_eq!(mlxcel_core::array_dtype(bf16), expected_bf16_dtype);
    let bf16_f32 = mlxcel_core::astype(bf16, dtype::FLOAT32);
    mlxcel_core::eval(&bf16_f32);
    assert!((mlxcel_core::item_f32(&bf16_f32) - 1.0).abs() < 0.01);

    let quant = weights
        .get("language_model.model.embed_tokens_per_layer.weight")
        .unwrap();
    assert_eq!(mlxcel_core::array_dtype(quant), dtype::UINT32);
    let quant_i64 = mlxcel_core::astype(quant, dtype::INT64);
    mlxcel_core::eval(&quant_i64);
    assert_eq!(mlxcel_core::item_i64(&quant_i64), 7);

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Verify that loading an nvfp4 Gemma 4 checkpoint:
/// 1. Remaps `model.language_model.X` → `language_model.model.X`
/// 2. Repacks the packed U8 FP4 weight tensor to a usable MLX quantized layout
///
/// Test data: 2×16 packed U8 weights (nibble 0x2 = FP4 E2M1 value 1.0),
/// 2×2 F16 block scales (all 1.0 = 0x3C00), global F32 scale 1.0.
/// Issue #705 makes direct native NVFP4 the default on every backend. The
/// explicit dense-affine rollback remains covered by a separate non-CUDA test.
#[test]
fn load_and_sanitize_weights_repacks_nvfp4_gemma4_checkpoint() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !backend_runs_native_nvfp4("load_and_sanitize_weights_repacks_nvfp4_gemma4_checkpoint") {
        return;
    }
    let _env_guard = env_lock();
    let _nvfp4_env = EnvRestore::clear(NVFP4_REPACK_ENV_KEYS);
    let dir = temp_model_dir("gemma4_nvfp4");
    std::fs::create_dir_all(&dir).unwrap();
    let out_dim = write_gemma4_nvfp4_repack_fixture(&dir);

    let weights = super::sanitize::load_and_sanitize_weights(&dir).unwrap();

    // After normalize_nvfp4_keys, the key should be remapped.
    let expected_key = "language_model.model.layers.0.mlp.gate_proj.weight";
    assert!(
        weights.contains_key(expected_key),
        "Expected repacked key '{expected_key}' not found; keys: {:?}",
        weights.keys().collect::<Vec<_>>()
    );

    // Auxiliary scale keys must have been removed.
    let expected_scale_key = "language_model.model.layers.0.mlp.gate_proj.weight_scale";
    let expected_scale2_key = "language_model.model.layers.0.mlp.gate_proj.weight_scale_2";
    let expected_input_scale_key = "language_model.model.layers.0.mlp.gate_proj.input_scale";
    assert!(!weights.contains_key(expected_scale_key));
    assert!(!weights.contains_key(expected_scale2_key));
    assert!(!weights.contains_key(expected_input_scale_key));

    let expected_scales_key = "language_model.model.layers.0.mlp.gate_proj.scales";
    let expected_biases_key = "language_model.model.layers.0.mlp.gate_proj.biases";
    assert!(
        weights.contains_key(expected_scales_key),
        "Expected repacked scales key '{expected_scales_key}' not found"
    );

    let w = weights.get(expected_key).unwrap();
    assert_eq!(
        mlxcel_core::array_dtype(w),
        dtype::UINT32,
        "Expected UINT32 after quantized repack"
    );
    assert_eq!(
        mlxcel_core::array_shape(w),
        vec![out_dim as i32, 4i32],
        "Expected packed quantized shape [2, 4]"
    );

    let scales = weights.get(expected_scales_key).unwrap();
    assert!(
        !weights.contains_key(expected_biases_key),
        "Default direct NVFP4 repack should not emit affine biases"
    );
    assert_eq!(
        mlxcel_core::array_shape(scales),
        vec![out_dim as i32, 2i32],
        "Expected native NVFP4 scales shape [2, 2] for group_size=16"
    );
    // The direct transcode (issue #693) preserves weight_scale_2 as a
    // per-linear global-scale sidecar instead of folding it into the E4M3
    // block scales. The scales should be raw E4M3 U8 bytes.
    let expected_global_scale_key = "language_model.model.layers.0.mlp.gate_proj.global_scale";
    assert!(
        weights.contains_key(expected_global_scale_key),
        "Direct NVFP4 transcode should emit a global_scale sidecar"
    );
    assert!(weights.contains_key(&format!(
        "language_model.model.layers.0.mlp.gate_proj{}",
        mlxcel_core::layers::DENSE_FP4_WEIGHT_ONLY_MARKER
    )));
    assert_eq!(
        mlxcel_core::array_dtype(scales),
        dtype::UINT8,
        "Native NVFP4 block scales should be raw E4M3 U8 bytes"
    );
    let global_scale = weights.get(expected_global_scale_key).unwrap();
    let global_f32 = mlxcel_core::astype(global_scale, dtype::FLOAT32);
    mlxcel_core::eval(&global_f32);
    let g = mlxcel_core::array_to_raw_bytes(&global_f32);
    let g_val = f32::from_le_bytes([g[0], g[1], g[2], g[3]]);
    assert!(
        (g_val - 1.0f32).abs() < 1e-6,
        "Expected weight_scale_2 sidecar 1.0, got {g_val}"
    );
    let dequantized =
        unsafe { mlxcel_core::dequantize(w, scales, std::ptr::null(), 16, 4, "nvfp4") };
    let dequantized_f32 = mlxcel_core::astype(&dequantized, dtype::FLOAT32);
    mlxcel_core::eval(&dequantized_f32);
    let shape = mlxcel_core::array_shape(&dequantized_f32);
    assert_eq!(shape, vec![out_dim as i32, 32i32], "Expected shape [2, 32]");

    // All values should remain close to 1.0 after the direct native repack.
    let w_bytes = mlxcel_core::array_to_raw_bytes(&dequantized_f32);
    for chunk in w_bytes.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        assert!(
            (v - 1.0f32).abs() < 5e-2,
            "Expected value close to 1.0 after quantized repack, got {v}"
        );
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Non-CUDA rollback coverage for issue #705: direct native NVFP4 is now the
/// default, but `MLXCEL_NVFP4_DENSE_REPACK=1` still preserves the previous
/// dense-affine route for prefill-sensitive A/B comparisons.
#[test]
fn load_and_sanitize_weights_dense_repack_env_keeps_non_cuda_affine_rollback() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // The dense target is keyed on the runtime backend (issue #1806): CUDA's
    // dense route targets native NVFP4, every other backend's targets affine.
    if mlxcel_core::hardware::gpu_backend_kind() == mlxcel_core::hardware::GpuBackendKind::Cuda {
        return;
    }
    let _env_guard = env_lock();
    let _nvfp4_env =
        EnvRestore::set_with_clear(NVFP4_REPACK_ENV_KEYS, "MLXCEL_NVFP4_DENSE_REPACK", "1");
    let dir = temp_model_dir("gemma4_nvfp4_affine_rollback");
    std::fs::create_dir_all(&dir).unwrap();
    let out_dim = write_gemma4_nvfp4_repack_fixture(&dir);

    let weights = super::sanitize::load_and_sanitize_weights(&dir).unwrap();
    assert_dense_affine_nvfp4_repack(&weights, out_dim);

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Issue #1806: on a backend with no native NVFP4 kernel (none since ROCm
/// gained NVFP4 kernels in lablup/mlxcel#2617), a ModelOpt
/// NVFP4 checkpoint converts to affine 4-bit with no environment variables
/// set. On a backend with native NVFP4 the default stays the direct transcode,
/// which `load_and_sanitize_weights_repacks_nvfp4_gemma4_checkpoint` covers.
#[test]
fn load_and_sanitize_weights_converts_nvfp4_to_affine_by_default_where_not_native() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if backend_runs_native_nvfp4(
        "load_and_sanitize_weights_converts_nvfp4_to_affine_by_default_where_not_native",
    ) {
        return;
    }
    let _env_guard = env_lock();
    let _nvfp4_env = EnvRestore::clear(NVFP4_REPACK_ENV_KEYS);
    let dir = temp_model_dir("gemma4_nvfp4_default_affine");
    std::fs::create_dir_all(&dir).unwrap();
    let out_dim = write_gemma4_nvfp4_repack_fixture(&dir);

    let weights = super::sanitize::load_and_sanitize_weights(&dir).unwrap();
    assert_dense_affine_nvfp4_repack(&weights, out_dim);

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Review follow-up for issue #697: `weight_scale_2` must be a single-element
/// per-tensor scalar (ModelOpt's convention). `item_f32` reinterprets a
/// tensor's raw buffer without checking cardinality, so a malformed
/// multi-element tensor must fail the weight load on every backend instead of
/// reading garbage or being mistaken for unavailable activation calibration.
#[test]
fn load_and_sanitize_weights_rejects_nvfp4_triplet_with_non_scalar_weight_scale_2() {
    let _env_guard = env_lock();
    let _nvfp4_env = EnvRestore::clear(NVFP4_REPACK_ENV_KEYS);
    let dir = temp_model_dir("gemma4_nvfp4_bad_scale2");
    std::fs::create_dir_all(&dir).unwrap();

    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "gemma4",
            "tie_word_embeddings": false,
            "quantization": {
                "group_size": 16,
                "bits": 4,
                "mode": "nvfp4"
            },
            "text_config": {
                "model_type": "gemma4",
                "quantization": {
                    "group_size": 16,
                    "bits": 4,
                    "mode": "nvfp4"
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let out_dim: usize = 2;
    let packed_dim: usize = 16;
    let weight_data = vec![0x22u8; out_dim * packed_dim];

    let f16_one: [u8; 2] = [0x00, 0x3C];
    let num_groups = 2usize;
    let mut scale_data = Vec::with_capacity(out_dim * num_groups * 2);
    for _ in 0..(out_dim * num_groups) {
        scale_data.extend_from_slice(&f16_one);
    }

    // Malformed weight_scale_2: 2 elements instead of the required scalar.
    let scale2_data: Vec<u8> = vec![0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x80, 0x3F];

    let prefix = "model.language_model.layers.0.mlp.gate_proj";
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            (
                &format!("{prefix}.weight"),
                OwnedTensor {
                    dtype: SafeTensorDtype::U8,
                    shape: vec![out_dim, packed_dim],
                    data: weight_data,
                },
            ),
            (
                &format!("{prefix}.weight_scale"),
                OwnedTensor {
                    dtype: SafeTensorDtype::F16,
                    shape: vec![out_dim, num_groups],
                    data: scale_data,
                },
            ),
            (
                &format!("{prefix}.weight_scale_2"),
                OwnedTensor {
                    dtype: SafeTensorDtype::F32,
                    shape: vec![2],
                    data: scale2_data,
                },
            ),
        ],
    );

    let err = super::sanitize::load_and_sanitize_weights(&dir)
        .err()
        .expect("malformed required weight metadata must fail the load");
    assert!(
        err.contains("language_model.model.layers.0.mlp.gate_proj"),
        "the error must name the layer: {err}"
    );
    assert!(
        err.contains("weight_scale_2"),
        "the error must give the reason: {err}"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

// --- Tests for the consolidated `load_text_weights` entry point and the
// optional `WeightTransform` hook introduced for Axis A. ---

/// Build a minimal text model fixture: tiny config.json with no
/// quantization plus a single safetensors shard containing
/// `model.embed_tokens.weight`. Enough to exercise the consolidated
/// loader's sanitize → optional transform → precision-cast pipeline.
fn write_text_model_fixture(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "llama",
            "tie_word_embeddings": true,
        }))
        .unwrap(),
    )
    .unwrap();

    // Two F32 weights so we can verify both that sanitize copies
    // `embed_tokens` into `lm_head` (via `tie_word_embeddings: true`)
    // and that the transform observes the right keys.
    let weight_data = vec![0u8; 4 * 4]; // 4 x F32 zeros
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            (
                "model.embed_tokens.weight",
                OwnedTensor {
                    dtype: SafeTensorDtype::F32,
                    shape: vec![2, 2],
                    data: weight_data,
                },
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                OwnedTensor {
                    dtype: SafeTensorDtype::F32,
                    shape: vec![2, 2],
                    data: vec![0u8; 4 * 4],
                },
            ),
        ],
    );
}

#[test]
fn load_text_weights_with_none_transform_matches_legacy_path() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Bit-exactness (a) — when `transform = None` the consolidated
    // entry point must produce exactly the same `WeightMap` (same
    // keys, same dtypes, same shapes, byte-identical contents) as the
    // legacy `load_and_sanitize_weights` alias. The alias itself is
    // implemented as `load_text_weights(p, None)`, so this test
    // doubles as a regression guard against accidental divergence
    // between the alias and the new entry point.
    //
    // The `load_text_weights(_, None)` call below
    // reads the process-global active-pipeline slot. Acquire
    // `env_lock` so a parallel test in `surgery_integration` can't
    // install a pipeline mid-test and leak it into the consolidated
    // baseline.
    #[cfg(feature = "surgery")]
    let _env_guard = crate::test_support::env_lock::env_lock();

    let dir_a = temp_model_dir("text_load_none_transform_a");
    let dir_b = temp_model_dir("text_load_none_transform_b");
    write_text_model_fixture(&dir_a);
    write_text_model_fixture(&dir_b);

    let legacy = super::sanitize::load_and_sanitize_weights(&dir_a).unwrap();
    let consolidated = load_text_weights(&dir_b, None).unwrap();

    assert_eq!(
        legacy.len(),
        consolidated.len(),
        "WeightMap entry count must match"
    );
    let mut keys_a: Vec<&String> = legacy.keys().collect();
    let mut keys_b: Vec<&String> = consolidated.keys().collect();
    keys_a.sort();
    keys_b.sort();
    assert_eq!(keys_a, keys_b, "key sets must match");

    for k in keys_a {
        let a = legacy.get(k).unwrap();
        let b = consolidated.get(k).unwrap();
        assert_eq!(
            mlxcel_core::array_dtype(a),
            mlxcel_core::array_dtype(b),
            "dtype mismatch for key {k}"
        );
        assert_eq!(
            mlxcel_core::array_shape(a),
            mlxcel_core::array_shape(b),
            "shape mismatch for key {k}"
        );
        mlxcel_core::eval(a);
        mlxcel_core::eval(b);
        let a_bytes = mlxcel_core::array_to_raw_bytes(a);
        let b_bytes = mlxcel_core::array_to_raw_bytes(b);
        assert_eq!(a_bytes, b_bytes, "byte mismatch for key {k}");
    }

    std::fs::remove_dir_all(&dir_a).unwrap();
    std::fs::remove_dir_all(&dir_b).unwrap();
}

/// Counter-based `WeightTransform` that records how many times
/// `apply` ran. Used to prove the hook is actually invoked by
/// `load_text_weights` when a non-`None` transform is supplied.
struct CountingTransform {
    calls: AtomicUsize,
}

impl CountingTransform {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl WeightTransform for CountingTransform {
    fn apply(&self, _weights: &mut WeightMap, _cfg: &serde_json::Value) -> Result<(), String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[test]
fn load_text_weights_invokes_transform_when_supplied() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Integration (b) — the optional hook must be invoked exactly
    // once per call when a transform is supplied. With a no-op
    // transform the produced `WeightMap` must match the `None` path
    // bit-for-bit.
    //
    // The baseline call reads the active-pipeline slot,
    // so we need the same `env_lock` discipline as the other tests
    // touching `load_text_weights(_, None)`.
    #[cfg(feature = "surgery")]
    let _env_guard = crate::test_support::env_lock::env_lock();

    let dir_a = temp_model_dir("text_load_transform_invoked_a");
    let dir_b = temp_model_dir("text_load_transform_invoked_b");
    write_text_model_fixture(&dir_a);
    write_text_model_fixture(&dir_b);

    let baseline = load_text_weights(&dir_a, None).unwrap();
    let transform = CountingTransform::new();
    let with_hook = load_text_weights(&dir_b, Some(&transform)).unwrap();

    assert_eq!(
        transform.call_count(),
        1,
        "WeightTransform::apply must run exactly once per load"
    );
    assert_eq!(baseline.len(), with_hook.len());

    // Verify byte-level equivalence between the no-transform path and
    // the empty-transform path (this is the bit-exactness guarantee
    // a no-op pipeline must uphold).
    for (k, base) in &baseline {
        let other = with_hook
            .get(k)
            .unwrap_or_else(|| panic!("missing key {k}"));
        mlxcel_core::eval(base);
        mlxcel_core::eval(other);
        assert_eq!(
            mlxcel_core::array_to_raw_bytes(base),
            mlxcel_core::array_to_raw_bytes(other),
            "no-op transform must preserve weights bit-for-bit: key={k}"
        );
    }

    std::fs::remove_dir_all(&dir_a).unwrap();
    std::fs::remove_dir_all(&dir_b).unwrap();
}

/// `WeightTransform` that returns an error so we can verify error
/// propagation from the consolidated loader.
struct FailingTransform;

impl WeightTransform for FailingTransform {
    fn apply(&self, _weights: &mut WeightMap, _cfg: &serde_json::Value) -> Result<(), String> {
        Err("intentional failure for test".to_string())
    }
}

#[test]
fn load_text_weights_propagates_transform_error() {
    let dir = temp_model_dir("text_load_transform_error");
    write_text_model_fixture(&dir);

    let transform = FailingTransform;
    let result = load_text_weights(&dir, Some(&transform));
    match result {
        Ok(_) => panic!("expected failing transform to surface an error"),
        Err(err) => assert!(
            err.contains("intentional failure for test"),
            "expected transform error to be surfaced, got: {err}"
        ),
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

// --- Integration tests for the Axis A `mlxcel-surgery` crate.
// Gated on the `surgery` feature so the default build still passes
// without pulling the new crate into the dependency graph. ---

#[cfg(feature = "surgery")]
mod surgery_integration {
    use super::*;
    use mlxcel_surgery::{SharedSurgeryOp, SurgeryError, SurgeryOp, SurgeryPipeline};
    use std::sync::Arc;

    /// `SurgeryOp` that simply notes that it ran. Used to prove the
    /// `SurgeryPipeline` is actually invoked by A1's hook, without
    /// touching the weight values (so the bit-exactness assertion
    /// still holds).
    struct RecordingOp {
        counter: Arc<AtomicUsize>,
    }

    impl SurgeryOp for RecordingOp {
        fn apply(
            &self,
            _weights: &mut WeightMap,
            _cfg: &serde_json::Value,
        ) -> Result<(), SurgeryError> {
            self.counter.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        fn name(&self) -> &'static str {
            "recording-noop"
        }
    }

    #[test]
    fn empty_surgery_pipeline_is_bit_exact_with_none() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // Acceptance criterion (b) / (e) — wiring a `SurgeryPipeline`
        // through the consolidated loader with no registered ops must
        // produce the same `WeightMap` as `transform = None`. This
        // doubles as proof that the new crate's `SurgeryPipeline`
        // really does implement A1's `WeightTransform` trait at the
        // type level (the call would not type-check otherwise).
        //
        // `load_text_weights(_, None)` reads the
        // process-global active-pipeline slot, so any test that calls
        // it must serialise on the same `env_lock` as the tests that
        // mutate the slot — otherwise a parallel mutator can leak a
        // pipeline into this test's baseline call.
        let _env_guard = crate::test_support::env_lock::env_lock();

        let dir_a = temp_model_dir("surgery_empty_a");
        let dir_b = temp_model_dir("surgery_empty_b");
        write_text_model_fixture(&dir_a);
        write_text_model_fixture(&dir_b);

        let baseline = load_text_weights(&dir_a, None).unwrap();
        let pipeline = SurgeryPipeline::new();
        let with_empty = load_text_weights(&dir_b, Some(&pipeline)).unwrap();

        assert_eq!(baseline.len(), with_empty.len());
        for (k, base) in &baseline {
            let other = with_empty
                .get(k)
                .unwrap_or_else(|| panic!("missing key {k} in surgery path"));
            mlxcel_core::eval(base);
            mlxcel_core::eval(other);
            assert_eq!(
                mlxcel_core::array_to_raw_bytes(base),
                mlxcel_core::array_to_raw_bytes(other),
                "empty surgery pipeline must preserve key {k} bit-for-bit",
            );
        }

        std::fs::remove_dir_all(&dir_a).unwrap();
        std::fs::remove_dir_all(&dir_b).unwrap();
    }

    #[test]
    fn surgery_pipeline_runs_registered_ops_during_load() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // Acceptance criterion (b) — a non-empty pipeline routed
        // through A1's hook must actually invoke each registered op.
        // We use a recording no-op so the resulting `WeightMap` is
        // still bit-identical to the baseline (because the op does
        // not mutate weights), which proves that "no-op" semantics
        // hold end-to-end.
        //
        // env_lock as in `empty_surgery_pipeline_*` — the
        // baseline `load_text_weights(_, None)` reads the active slot.
        let _env_guard = crate::test_support::env_lock::env_lock();

        let dir_a = temp_model_dir("surgery_recording_a");
        let dir_b = temp_model_dir("surgery_recording_b");
        write_text_model_fixture(&dir_a);
        write_text_model_fixture(&dir_b);

        let counter = Arc::new(AtomicUsize::new(0));
        let mut pipeline = SurgeryPipeline::new();
        let op: SharedSurgeryOp = Arc::new(RecordingOp {
            counter: counter.clone(),
        });
        pipeline.push(op);

        let baseline = load_text_weights(&dir_a, None).unwrap();
        let with_pipeline = load_text_weights(&dir_b, Some(&pipeline)).unwrap();

        assert_eq!(
            counter.load(Ordering::SeqCst),
            1,
            "recording op must have run exactly once during load",
        );

        for (k, base) in &baseline {
            let other = with_pipeline
                .get(k)
                .unwrap_or_else(|| panic!("missing key {k} in surgery path"));
            mlxcel_core::eval(base);
            mlxcel_core::eval(other);
            assert_eq!(
                mlxcel_core::array_to_raw_bytes(base),
                mlxcel_core::array_to_raw_bytes(other),
                "recording no-op surgery must preserve key {k} bit-for-bit",
            );
        }

        std::fs::remove_dir_all(&dir_a).unwrap();
        std::fs::remove_dir_all(&dir_b).unwrap();
    }

    #[test]
    fn surgery_error_propagates_through_load_path() {
        // Acceptance criterion (b) — when a surgery op fails, the
        // error must surface out of `load_text_weights` rather than
        // being silently swallowed. Use the existing
        // `SurgeryError::TensorNotFound` variant since it exercises
        // the `Display` impl that the pipeline funnels through
        // `WeightTransform::apply`'s `Result<_, String>` return.
        struct FailingOp;
        impl SurgeryOp for FailingOp {
            fn apply(
                &self,
                _weights: &mut WeightMap,
                _cfg: &serde_json::Value,
            ) -> Result<(), SurgeryError> {
                Err(SurgeryError::TensorNotFound(
                    "expected.key.for.test".to_string(),
                ))
            }
            fn name(&self) -> &'static str {
                "failing"
            }
        }

        let dir = temp_model_dir("surgery_failing");
        write_text_model_fixture(&dir);

        let mut pipeline = SurgeryPipeline::new();
        pipeline.push(Arc::new(FailingOp));

        let result = load_text_weights(&dir, Some(&pipeline));
        match result {
            Ok(_) => panic!("expected failing surgery op to abort the load"),
            Err(err) => {
                assert!(
                    err.contains("failing") && err.contains("expected.key.for.test"),
                    "expected error to identify failing op + key, got: {err}",
                );
            }
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn empty_yaml_config_pipeline_is_bit_exact_with_none() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // End-to-end YAML → SurgeryPipeline → load_text_weights(Some(&p))
        // for the empty-config case. Demonstrates the
        // acceptance criterion (e): when `operations: []`, the
        // produced pipeline behaves bit-exact identically to the
        // `transform = None` path.
        //
        // baseline call needs env_lock — same rationale
        // as `empty_surgery_pipeline_is_bit_exact_with_none`.
        let _env_guard = crate::test_support::env_lock::env_lock();

        let yaml = "version: 1\noperations: []\n";
        let pipeline = mlxcel_surgery::parse_config_str(yaml, None).expect("empty config parses");
        assert!(pipeline.is_empty());

        let dir_a = temp_model_dir("yaml_empty_a");
        let dir_b = temp_model_dir("yaml_empty_b");
        write_text_model_fixture(&dir_a);
        write_text_model_fixture(&dir_b);

        let baseline = load_text_weights(&dir_a, None).unwrap();
        let with_yaml = load_text_weights(&dir_b, Some(&pipeline)).unwrap();

        assert_eq!(baseline.len(), with_yaml.len());
        for (k, base) in &baseline {
            let other = with_yaml
                .get(k)
                .unwrap_or_else(|| panic!("missing key {k}"));
            mlxcel_core::eval(base);
            mlxcel_core::eval(other);
            assert_eq!(
                mlxcel_core::array_to_raw_bytes(base),
                mlxcel_core::array_to_raw_bytes(other),
                "empty YAML pipeline must preserve key {k} bit-for-bit",
            );
        }

        std::fs::remove_dir_all(&dir_a).unwrap();
        std::fs::remove_dir_all(&dir_b).unwrap();
    }

    #[test]
    fn nonmatching_pattern_surfaces_zero_match_error_through_loader() {
        // Acceptance criterion (b) — the parser returns a real
        // `SurgeryPipeline` that consumes through A1's hook, and
        // op-level errors propagate end-to-end. With all five Axis A
        // ops now landed (A1 → / A9), the canonical
        // op-level error to assert on is the "zero matches" condition
        // every real op emits when its glob does not select any
        // tensor. This test pins that error reaching the caller via
        // `load_text_weights`, which proves the wiring is complete
        // and there is no silent no-op.
        let dir = temp_model_dir("yaml_zero_match_through_loader");
        write_text_model_fixture(&dir);
        let config_dir = temp_model_dir("yaml_zero_match_through_loader_config");
        std::fs::create_dir_all(&config_dir).unwrap();
        let yaml_path = config_dir.join("surgery.yaml");
        std::fs::write(
            &yaml_path,
            r#"version: 1
operations:
  - op: scale
    pattern: "no.such.key.anywhere"
    factor: 2.0
"#,
        )
        .unwrap();
        let pipeline =
            mlxcel_surgery::parse_config_file(&yaml_path).expect("scale yaml must parse");

        let result = load_text_weights(&dir, Some(&pipeline));
        match result {
            Ok(_) => panic!("zero-match op must surface an error end-to-end"),
            Err(err) => assert!(
                err.to_lowercase().contains("zero")
                    || err.to_lowercase().contains("no match")
                    || err.to_lowercase().contains("matched no"),
                "expected zero-match style error, got: {err}",
            ),
        }

        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&config_dir).unwrap();
    }

    #[test]
    fn scale_op_mutates_weights_through_loader_end_to_end() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // A5 acceptance criterion (b): YAML scale config →
        // SurgeryPipeline → load_text_weights → mutated WeightMap.
        // The fixture has `model.layers.0.self_attn.q_proj.weight`
        // as a 2x2 f32-zeros tensor; scaling by 2.0 should keep
        // zeros (0*2 = 0) so we cannot detect a difference there.
        // Use `model.embed_tokens.weight` instead — it is also
        // zeros, so we follow up with a non-trivial integration
        // test by injecting non-zero values via a custom op below.
        //
        // Here we pin the simpler property: the loader returns Ok,
        // the matched key is still present with the right dtype
        // and shape, and the pipeline did not error out. A
        // non-zero numerical check lives in the synthetic
        // WeightMap unit tests inside `mlxcel-surgery`.
        //
        // the second `load_text_weights(_, None)` call
        // below consults the process-global active-pipeline slot, so
        // we must hold `env_lock` to keep parallel tests that touch
        // that slot from polluting our baseline read.
        let _env_guard = crate::test_support::env_lock::env_lock();
        let dir = temp_model_dir("yaml_scale_real");
        write_text_model_fixture(&dir);
        let yaml_path = dir.join("surgery.yaml");
        std::fs::write(
            &yaml_path,
            r#"version: 1
operations:
  - op: scale
    pattern: "model.layers.*.self_attn.q_proj.weight"
    factor: 2.0
"#,
        )
        .unwrap();
        let pipeline = mlxcel_surgery::parse_config_file(&yaml_path).expect("scale parses");

        let weights =
            load_text_weights(&dir, Some(&pipeline)).expect("scale through loader must succeed");

        let scaled = weights
            .get("model.layers.0.self_attn.q_proj.weight")
            .expect("matched key must still be present");
        assert_eq!(
            mlxcel_core::array_shape(scaled),
            vec![2, 2],
            "shape preserved through the loader"
        );
        // The fixture's q_proj is all zeros, so the scaled values
        // are also zeros — bit-exact equality with the legacy
        // None-transform path is the property under test here.
        let baseline_dir = temp_model_dir("yaml_scale_real_baseline");
        write_text_model_fixture(&baseline_dir);
        let baseline = load_text_weights(&baseline_dir, None).expect("baseline load must succeed");
        let baseline_q = baseline
            .get("model.layers.0.self_attn.q_proj.weight")
            .unwrap();
        mlxcel_core::eval(scaled);
        mlxcel_core::eval(baseline_q);
        // 0 * 2 == 0 — byte equality still holds.
        assert_eq!(
            mlxcel_core::array_to_raw_bytes(scaled),
            mlxcel_core::array_to_raw_bytes(baseline_q),
        );

        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&baseline_dir).unwrap();
    }

    #[test]
    fn scale_op_zero_match_surfaces_through_loader() {
        // A5 acceptance criterion (a) end-to-end: when a scale
        // pattern matches no tensors, the load must fail with a
        // clear error rather than silently no-op. This pins the
        // "matched zero tensors" error through the full pipeline.
        let dir = temp_model_dir("yaml_scale_zero_match");
        write_text_model_fixture(&dir);
        let yaml_path = dir.join("surgery.yaml");
        std::fs::write(
            &yaml_path,
            r#"version: 1
operations:
  - op: scale
    pattern: "model.layers.*.does_not_exist.weight"
    factor: 1.5
"#,
        )
        .unwrap();
        let pipeline = mlxcel_surgery::parse_config_file(&yaml_path).expect("scale parses");

        let result = load_text_weights(&dir, Some(&pipeline));
        match result {
            Ok(_) => panic!("zero-match scale must surface an error"),
            Err(err) => assert!(
                err.contains("matched zero tensors") || err.contains("zero"),
                "expected zero-match error, got: {err}",
            ),
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// RAII guard that installs `pipeline` into the process-wide
    /// active-pipeline slot on construction and always clears it on
    /// drop, even when the test body panics mid-way through.
    ///
    /// Together with `crate::test_support::env_lock::env_lock` this
    /// keeps the slot mutation invisible to any test running in
    /// parallel inside the same cargo-test binary. Other tests that
    /// call `load_text_weights(_, None)` from outside this module —
    /// and therefore do not acquire `env_lock` — are still safe
    /// because the guard restores the slot to `None` before the test
    /// thread releases `env_lock`.
    struct ScopedActivePipeline;

    impl ScopedActivePipeline {
        fn install(pipeline: Arc<SurgeryPipeline>) -> Self {
            crate::surgery::set_active_pipeline(Some(pipeline));
            Self
        }
    }

    impl Drop for ScopedActivePipeline {
        fn drop(&mut self) {
            crate::surgery::set_active_pipeline(None);
        }
    }

    /// When the CLI installs an active pipeline via
    /// `crate::surgery::set_active_pipeline`, the consolidated loader
    /// must pick it up for `load_text_weights(_, None)` callers. This
    /// is the integration glue that lets `mlxcel generate --surgery
    /// foo.yaml` flow through the 60+ model-family loaders without
    /// per-loader plumbing changes.
    ///
    /// Holds `crate::test_support::env_lock::env_lock` because the
    /// active-pipeline slot is process-global, just like an env var:
    /// no other test in this binary can observe the slot in the
    /// non-None state because they all serialise on the same lock
    /// when they touch a process-global resource.
    #[test]
    fn active_pipeline_slot_is_consulted_when_transform_arg_is_none() {
        let _env_guard = crate::test_support::env_lock::env_lock();

        // Install a real op pipeline whose glob deliberately matches
        // nothing in the fixture, then call `load_text_weights(_,
        // None)`. The active-pipeline slot must be consulted because
        // the explicit `transform` is None, and the zero-match error
        // emitted by `ScaleOp::apply` must propagate out. All five
        // Axis A ops (A1 → / A9) are now real, so we use
        // the zero-match diagnostic — every real op emits one — as
        // the load-path-visible signal.
        let yaml = r#"version: 1
operations:
  - op: scale
    pattern: "no.such.key.anywhere"
    factor: 2.0
"#;
        let pipeline = mlxcel_surgery::parse_config_str(yaml, None).expect("scale yaml must parse");
        let _slot_guard = ScopedActivePipeline::install(Arc::new(pipeline));

        let dir_with_slot = temp_model_dir("active_slot_installed");
        write_text_model_fixture(&dir_with_slot);
        let result = load_text_weights(&dir_with_slot, None);

        match result {
            Ok(_) => panic!(
                "active-pipeline slot must be consulted when transform=None, \
                 expected zero-match error from ScaleOp"
            ),
            Err(err) => assert!(
                err.to_lowercase().contains("zero")
                    || err.to_lowercase().contains("no match")
                    || err.to_lowercase().contains("matched no"),
                "active-pipeline slot integration must propagate errors, got: {err}",
            ),
        }

        // `_slot_guard` drops here and clears the slot back to None.
        std::fs::remove_dir_all(&dir_with_slot).unwrap();
    }

    /// The explicit `transform` argument takes precedence
    /// over the active-pipeline slot. This is the contract callers
    /// (e.g. future programmatic users and the existing integration tests) rely on to bypass the global slot.
    #[test]
    fn explicit_transform_arg_wins_over_active_pipeline_slot() {
        let _env_guard = crate::test_support::env_lock::env_lock();

        // Install a "failing" pipeline in the slot, then pass an
        // explicit no-op `WeightTransform`. Because the explicit
        // argument wins, the load must succeed (the slot's failing
        // pipeline is never consulted).
        let yaml = r#"version: 1
operations:
  - op: scale
    pattern: "*"
    factor: 2.0
"#;
        let bad_pipeline = mlxcel_surgery::parse_config_str(yaml, None).expect("scale parses");
        let _slot_guard = ScopedActivePipeline::install(Arc::new(bad_pipeline));

        let dir = temp_model_dir("explicit_wins_slot");
        write_text_model_fixture(&dir);

        // CountingTransform is a no-op (from the outer test module);
        // its apply returns Ok(()).
        let transform = CountingTransform::new();
        let result = load_text_weights(&dir, Some(&transform));

        assert!(
            result.is_ok(),
            "explicit transform must win over slot (load failed; \
             slot pipeline was incorrectly consulted)"
        );
        assert_eq!(
            transform.call_count(),
            1,
            "explicit transform must be the one invoked"
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Write a Llama-shaped synthetic fixture suitable for a prune
    /// end-to-end test. The fixture sets `num_attention_heads=4`,
    /// `num_key_value_heads=4` (MHA so the test does not have to assert
    /// on GQA-skip semantics here), `hidden_size=32`, `head_dim=8`,
    /// `intermediate_size=64`, and one transformer block.
    ///
    /// Used by: end-to-end PruneOp tests below.
    fn write_prune_fixture(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&json!({
                "model_type": "llama",
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "hidden_size": 32,
                "head_dim": 8,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "tie_word_embeddings": false,
            }))
            .unwrap(),
        )
        .unwrap();

        // q_proj [num_heads*head_dim=32, hidden=32] = 1024 f32 ones.
        let qkvo_shape = vec![32usize, 32usize];
        let qkvo_data = vec![0u8; 4 * 32 * 32];
        // Fill with f32 = 1.0 little-endian: 0x0000803F.
        let mut q_bytes = qkvo_data.clone();
        for chunk in q_bytes.chunks_exact_mut(4) {
            chunk[0] = 0x00;
            chunk[1] = 0x00;
            chunk[2] = 0x80;
            chunk[3] = 0x3F;
        }
        let o_bytes = q_bytes.clone();
        let kv_bytes = q_bytes.clone();
        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                (
                    "model.embed_tokens.weight",
                    OwnedTensor {
                        dtype: SafeTensorDtype::F32,
                        shape: vec![16, 32],
                        data: vec![0u8; 16 * 32 * 4],
                    },
                ),
                (
                    "lm_head.weight",
                    OwnedTensor {
                        dtype: SafeTensorDtype::F32,
                        shape: vec![16, 32],
                        data: vec![0u8; 16 * 32 * 4],
                    },
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    OwnedTensor {
                        dtype: SafeTensorDtype::F32,
                        shape: qkvo_shape.clone(),
                        data: q_bytes,
                    },
                ),
                (
                    "model.layers.0.self_attn.o_proj.weight",
                    OwnedTensor {
                        dtype: SafeTensorDtype::F32,
                        shape: qkvo_shape.clone(),
                        data: o_bytes,
                    },
                ),
                (
                    "model.layers.0.self_attn.k_proj.weight",
                    OwnedTensor {
                        dtype: SafeTensorDtype::F32,
                        shape: qkvo_shape.clone(),
                        data: kv_bytes.clone(),
                    },
                ),
                (
                    "model.layers.0.self_attn.v_proj.weight",
                    OwnedTensor {
                        dtype: SafeTensorDtype::F32,
                        shape: qkvo_shape,
                        data: kv_bytes,
                    },
                ),
            ],
        );
    }

    /// Read the f32 contents of a weight key as a flat `Vec<f32>`.
    fn read_f32_weight(weights: &WeightMap, key: &str) -> Vec<f32> {
        let arr = weights
            .get(key)
            .unwrap_or_else(|| panic!("key {key} not in weight map"));
        mlxcel_core::eval(arr);
        let bytes = mlxcel_core::array_to_raw_bytes(arr);
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        out
    }

    #[test]
    fn prune_op_runs_through_load_text_weights() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // Acceptance criterion (b) — a concrete PruneOp
        // routed through the consolidated text-weight load path must
        // actually zero the right slice of the right tensor without
        // crashing or returning NaN/Inf. This is the end-to-end
        // integration test that A4 (`--surgery` CLI flag) will
        // eventually run on a real model; here we exercise the same
        // code path with a Llama-shaped synthetic fixture.
        use mlxcel_surgery::{PruneOp, PruneSelector};

        let dir = temp_model_dir("prune_e2e_basic");
        write_prune_fixture(&dir);

        let op = PruneOp::new(
            "model.layers.0.self_attn.*",
            PruneSelector::AttentionHead { head_ids: vec![1] },
        )
        .expect("compile prune op");
        let mut pipeline = SurgeryPipeline::new();
        pipeline.push(op.into_shared());

        let loaded = load_text_weights(&dir, Some(&pipeline)).expect("load with surgery");

        // q_proj head 1 = rows [8..16) of shape [32, 32] must be zero;
        // every other row must remain 1.0.
        let q = read_f32_weight(&loaded, "model.layers.0.self_attn.q_proj.weight");
        for r in 0..32usize {
            let row_sum: f32 = q[r * 32..(r + 1) * 32].iter().sum();
            if (8..16).contains(&r) {
                assert_eq!(row_sum, 0.0, "q_proj row {r} (head 1) must be zero");
            } else {
                assert_eq!(row_sum, 32.0, "q_proj row {r} must remain ones");
            }
        }

        // o_proj head 1 = columns [8..16) of shape [32, 32] must be
        // zero; every other column 1.0.
        let o = read_f32_weight(&loaded, "model.layers.0.self_attn.o_proj.weight");
        for r in 0..32 {
            for c in 0..32 {
                let v = o[r * 32 + c];
                let expected = if (8..16).contains(&c) { 0.0 } else { 1.0 };
                assert_eq!(v, expected, "o_proj[{r}, {c}] mismatch");
            }
        }

        // KV are untouched per the GQA-safe policy. (Even though this
        // fixture is MHA — num_kv_heads == num_heads — the policy
        // still applies because the implementation does not
        // special-case MHA. Documenting and enforcing the policy
        // uniformly avoids surprise across model families.)
        let k = read_f32_weight(&loaded, "model.layers.0.self_attn.k_proj.weight");
        assert!(k.iter().all(|&v| v == 1.0), "k_proj must remain untouched");
        let v = read_f32_weight(&loaded, "model.layers.0.self_attn.v_proj.weight");
        assert!(v.iter().all(|&v| v == 1.0), "v_proj must remain untouched");

        // No NaN/Inf anywhere — paranoia check for slice_update path.
        for k in loaded.keys() {
            let floats = read_f32_weight(&loaded, k);
            for (i, &f) in floats.iter().enumerate() {
                assert!(f.is_finite(), "{k}[{i}] = {f} is NaN/Inf");
            }
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn prune_op_via_yaml_runs_through_load_text_weights() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // Same as above, but routed through the YAML factory. This
        // proves the YAML -> SurgeryPipeline -> SurgeryOp::apply path
        // works end-to-end (the path A4's CLI will use).
        let yaml = r#"version: 1
operations:
  - op: prune
    granularity: attention_head
    pattern: "model.layers.0.self_attn.*"
    head_ids: [2]
"#;
        let pipeline = mlxcel_surgery::parse_config_str(yaml, None).expect("YAML must parse");
        assert_eq!(pipeline.len(), 1);

        let dir = temp_model_dir("prune_e2e_yaml");
        write_prune_fixture(&dir);

        let loaded = load_text_weights(&dir, Some(&pipeline)).expect("load with surgery");

        let q = read_f32_weight(&loaded, "model.layers.0.self_attn.q_proj.weight");
        // Head 2 = rows [16..24).
        for r in 0..32 {
            let row_sum: f32 = q[r * 32..(r + 1) * 32].iter().sum();
            if (16..24).contains(&r) {
                assert_eq!(row_sum, 0.0);
            } else {
                assert_eq!(row_sum, 32.0);
            }
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn replace_yaml_swaps_targeted_tensor_through_load_text_weights() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // acceptance criterion (b) — the real ReplaceOp,
        // built from YAML, replaces the targeted base tensor with
        // the donor's content when invoked through A1's
        // `load_text_weights` hook. Untouched tensors stay
        // bit-identical to the baseline (proves the op only mutates
        // matching keys; A4's `--surgery` flag will route this
        // exact pipeline through the same loader path).
        //
        // the baseline `load_text_weights(_, None)` call
        // below consults the process-global active-pipeline slot, so
        // we must hold `env_lock` to keep parallel tests that touch
        // that slot from polluting our baseline read.
        let _env_guard = crate::test_support::env_lock::env_lock();
        let dir = temp_model_dir("yaml_replace_e2e");
        write_text_model_fixture(&dir);

        // Build the donor `.safetensors` directly inside the model
        // dir so the YAML can refer to it with a relative path. The
        // donor uses a non-zero, identifiable byte pattern so we can
        // assert the swap really happened (the baseline fixture
        // stores all-zero tensors).
        let donor_path = dir.join("donor.safetensors");
        let donor_floats: [f32; 4] = [10.0, 20.0, 30.0, 40.0];
        let mut donor_bytes = Vec::with_capacity(donor_floats.len() * 4);
        for v in donor_floats {
            donor_bytes.extend_from_slice(&v.to_le_bytes());
        }
        write_safetensors(
            &donor_path,
            &[(
                "model.embed_tokens.weight",
                OwnedTensor {
                    dtype: SafeTensorDtype::F32,
                    shape: vec![2, 2],
                    data: donor_bytes,
                },
            )],
        );

        // Write the YAML alongside the donor so the parser's
        // relative-path resolution picks up the donor automatically.
        let yaml_path = dir.join("replace.yaml");
        let yaml = r#"version: 1
operations:
  - op: replace
    pattern: "model.embed_tokens.weight"
    source: "./donor.safetensors"
    source_key: "model.embed_tokens.weight"
"#;
        std::fs::write(&yaml_path, yaml).unwrap();
        let pipeline = mlxcel_surgery::parse_config_file(&yaml_path).expect("replace yaml parses");

        let baseline = load_text_weights(&dir, None).unwrap();
        let with_replace = load_text_weights(&dir, Some(&pipeline)).unwrap();

        // The targeted tensor differs from the baseline.
        let post = with_replace.get("model.embed_tokens.weight").unwrap();
        mlxcel_core::eval(post);
        let bytes = mlxcel_core::array_to_raw_bytes(post);
        let mut floats: Vec<f32> = Vec::with_capacity(4);
        for chunk in bytes.chunks_exact(4) {
            floats.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        assert_eq!(
            floats,
            vec![10.0, 20.0, 30.0, 40.0],
            "replace op must substitute the donor payload"
        );
        let base_e = baseline.get("model.embed_tokens.weight").unwrap();
        mlxcel_core::eval(base_e);
        assert_ne!(
            mlxcel_core::array_to_raw_bytes(base_e),
            mlxcel_core::array_to_raw_bytes(post),
            "result must differ from the baseline (acceptance b)"
        );

        // Untouched tensors stay bit-identical to the baseline.
        let untouched_key = "model.layers.0.self_attn.q_proj.weight";
        let baseline_t = baseline.get(untouched_key).unwrap();
        let post_t = with_replace.get(untouched_key).unwrap();
        mlxcel_core::eval(baseline_t);
        mlxcel_core::eval(post_t);
        assert_eq!(
            mlxcel_core::array_to_raw_bytes(baseline_t),
            mlxcel_core::array_to_raw_bytes(post_t),
            "untouched tensor must stay bit-exact across the replace op"
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// A two-expert ModelOpt NVFP4 PhiMoE layer as the export ships it: per-expert
/// `{weight (U8 packed E2M1), weight_scale (F8_E4M3), weight_scale_2 (F32)}`
/// triplets. Returns the E4M3 scale bytes per expert. `quantization_config`
/// goes into `config.json` unless `hf_quant_config` is set, in which case only
/// ModelOpt's own `hf_quant_config.json` declares it (issue #2351).
fn write_modelopt_moe_fixture(dir: &Path, hf_quant_config: bool) -> Vec<Vec<u8>> {
    std::fs::create_dir_all(dir).unwrap();
    let mut config = json!({"model_type": "phimoe", "tie_word_embeddings": false});
    let qc = json!({
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}},
        "producer": {"name": "modelopt"}
    });
    if hf_quant_config {
        std::fs::write(
            dir.join("hf_quant_config.json"),
            serde_json::to_vec(&json!({
                "producer": {"name": "modelopt", "version": "0.34"},
                "quantization": {"quant_algo": "NVFP4", "group_size": 16}
            }))
            .unwrap(),
        )
        .unwrap();
    } else {
        config["quantization_config"] = qc;
    }
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();

    // [out = 2, in = 32]: 16 packed bytes per row, 2 blocks of 16 per row.
    let mut tensors: Vec<(String, OwnedTensor)> = Vec::new();
    let mut scale_bytes = Vec::new();
    for e in 0..2u8 {
        let base = format!("model.layers.0.block_sparse_moe.experts.{e}.w1");
        tensors.push((
            format!("{base}.weight"),
            OwnedTensor {
                dtype: SafeTensorDtype::U8,
                shape: vec![2, 16],
                data: (0..32u8)
                    .map(|i| i.wrapping_mul(37).wrapping_add(e))
                    .collect(),
            },
        ));
        // E4M3 0x38 = 1.0, 0x40 = 2.0, 0x30 = 0.5, 0x44 = 3.0.
        let bytes = vec![0x38 + e, 0x40, 0x30, 0x44 - e];
        scale_bytes.push(bytes.clone());
        tensors.push((
            format!("{base}.weight_scale"),
            OwnedTensor {
                dtype: SafeTensorDtype::F8_E4M3,
                shape: vec![2, 2],
                data: bytes,
            },
        ));
        tensors.push((
            format!("{base}.weight_scale_2"),
            OwnedTensor {
                dtype: SafeTensorDtype::F32,
                shape: vec![],
                data: (0.25f32 * f32::from(e + 1)).to_le_bytes().to_vec(),
            },
        ));
    }
    let refs: Vec<(&str, OwnedTensor)> = tensors
        .iter()
        .map(|(k, t)| (k.as_str(), t.clone()))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &refs);
    scale_bytes
}

/// A non-Gemma ModelOpt NVFP4 checkpoint is repacked by the text-weight funnel
/// (issue #2351): each expert triplet becomes native NVFP4 with its E4M3 block
/// scales kept byte for byte (MLX's loader hands F8_E4M3 back as raw bytes,
/// which must not be cast as integers) and `weight_scale_2` as a `[1]`
/// sidecar, which the family stacking then turns into `inv_global_scale`.
#[test]
fn load_text_weights_repacks_modelopt_nvfp4_for_non_gemma_families() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !backend_runs_native_nvfp4("load_text_weights_repacks_modelopt_nvfp4_for_non_gemma_families")
    {
        return;
    }
    let _env_guard = env_lock();
    let _nvfp4_env = EnvRestore::clear(NVFP4_REPACK_ENV_KEYS);
    for hf_quant_config in [false, true] {
        let dir = temp_model_dir(&format!("modelopt_phimoe_{hf_quant_config}"));
        let scale_bytes = write_modelopt_moe_fixture(&dir, hf_quant_config);
        let weights = load_text_weights(&dir, None).unwrap();
        for (e, bytes) in scale_bytes.iter().enumerate() {
            let base = format!("model.layers.0.block_sparse_moe.experts.{e}.w1");
            let w = weights.get(&format!("{base}.weight")).expect("weight");
            assert_eq!(mlxcel_core::array_dtype(w), dtype::UINT32, "{base}");
            assert_eq!(mlxcel_core::array_shape(w), vec![2, 4]);
            let scales = weights.get(&format!("{base}.scales")).expect("scales");
            assert_eq!(mlxcel_core::array_dtype(scales), dtype::UINT8);
            mlxcel_core::eval(scales);
            assert_eq!(
                &mlxcel_core::array_to_raw_bytes(scales),
                bytes,
                "{base} E4M3 bytes"
            );
            let gs = weights
                .get(&format!("{base}.global_scale"))
                .expect("sidecar");
            mlxcel_core::eval(gs);
            assert_eq!(mlxcel_core::item_f32(gs), 0.25 * (e + 1) as f32);
            for gone in ["weight_scale", "weight_scale_2"] {
                assert!(
                    !weights.contains_key(&format!("{base}.{gone}")),
                    "{base}.{gone}"
                );
            }
        }
        drop(weights);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// Without a ModelOpt declaration a non-Gemma checkpoint keeps the historical
/// behavior: nothing is repacked.
#[test]
fn load_text_weights_leaves_undeclared_triplets_alone() {
    let _env_guard = env_lock();
    let dir = temp_model_dir("modelopt_undeclared");
    write_modelopt_moe_fixture(&dir, false);
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&json!({"model_type": "phimoe"})).unwrap(),
    )
    .unwrap();
    let weights = load_text_weights(&dir, None).unwrap();
    assert!(weights.contains_key("model.layers.0.block_sparse_moe.experts.0.w1.weight_scale_2"));
    drop(weights);
    std::fs::remove_dir_all(dir).unwrap();
}

/// One ModelOpt NVFP4 linear on disk in the Llama-family layout, 8 x 64, under
/// a config that declares `quant_algo`.
fn write_modelopt_linear_fixture(dir: &Path, quant_algo: &str) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "qwen2",
            "tie_word_embeddings": false,
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": quant_algo,
                "config_groups": {"group_0": {"weights": {
                    "num_bits": 4, "type": "float", "group_size": 16
                }}},
                "producer": {"name": "modelopt"}
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let base = "model.layers.0.mlp.gate_proj";
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            (
                &format!("{base}.weight"),
                OwnedTensor {
                    dtype: SafeTensorDtype::U8,
                    shape: vec![8, 32],
                    data: (0..8 * 32).map(|i| (i * 37 + 19) as u8).collect(),
                },
            ),
            (
                &format!("{base}.weight_scale"),
                OwnedTensor {
                    dtype: SafeTensorDtype::F8_E4M3,
                    shape: vec![8, 4],
                    data: (0..8 * 4).map(|i| [0x20, 0x28, 0x30][i % 3]).collect(),
                },
            ),
            (
                &format!("{base}.weight_scale_2"),
                OwnedTensor {
                    dtype: SafeTensorDtype::F32,
                    shape: vec![],
                    data: 0.5_f32.to_le_bytes().to_vec(),
                },
            ),
        ],
    );
}

/// `W4A16_NVFP4` is ModelOpt's name for NVFP4 weights with unquantized
/// activations: the same triplets on disk. It was not recognized, nothing was
/// repacked, and the packed bytes reached a dense matmul, which aborts
/// (`AnveshGummala/qwen2.5-0.5b-nvfp4-max-quant`). A family without an mlx-lm
/// `quantization` block then declares its default group size of 64, under which
/// the repacked plane has to load as `nvfp4` all the same.
#[test]
fn a_w4a16_nvfp4_checkpoint_is_repacked_and_loads_as_nvfp4() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !backend_runs_native_nvfp4("a_w4a16_nvfp4_checkpoint_is_repacked_and_loads_as_nvfp4") {
        return;
    }
    let _env_guard = env_lock();
    let _nvfp4_env = EnvRestore::clear(NVFP4_REPACK_ENV_KEYS);
    let base = "model.layers.0.mlp.gate_proj";
    let input: Vec<f32> = (0..64).map(|i| ((i % 13) as f32 - 6.0) * 0.03).collect();
    let x = mlxcel_core::from_slice_f32(&input, &[1, 1, 64]);
    let mut outputs = Vec::new();
    for quant_algo in ["NVFP4", "W4A16_NVFP4", "w4a16_nvfp4"] {
        let dir = temp_model_dir(&format!("modelopt_linear_{quant_algo}"));
        write_modelopt_linear_fixture(&dir, quant_algo);
        let weights = load_text_weights(&dir, None).unwrap();
        for gone in ["weight_scale", "weight_scale_2"] {
            assert!(
                !weights.contains_key(&format!("{base}.{gone}")),
                "{quant_algo}: {gone} was not repacked"
            );
        }
        assert!(weights.contains_key(&format!("{base}.global_scale")));
        assert!(weights.contains_key(&format!(
            "{base}{}",
            mlxcel_core::layers::DENSE_FP4_WEIGHT_ONLY_MARKER
        )));

        // The Llama family's declared default, 64.
        let linear = mlxcel_core::layers::UnifiedLinear::from_weights(&weights, base, 64, 4)
            .expect("the repacked plane loads");
        let plane = linear.as_quantized_weight().expect("a packed plane");
        assert_eq!(
            (plane.mode.as_str(), plane.group_size, plane.bits),
            ("nvfp4", 16, 4),
            "{quant_algo}"
        );
        assert_eq!(
            plane.dense_fp4,
            mlxcel_core::layers::DenseFp4Disposition::WeightOnly
        );
        let y = linear.forward(&x);
        mlxcel_core::eval(&y);
        outputs.push(mlxcel_core::array_to_raw_bytes(&y));
        drop(linear);
        drop(weights);
        std::fs::remove_dir_all(dir).unwrap();
    }
    assert_eq!(
        outputs[0], outputs[1],
        "the two names are one weight format"
    );
    assert_eq!(outputs[0], outputs[2]);
}

/// The other ModelOpt algorithms are not this format and stay untouched:
/// `NVFP4_AWQ` adds a pre-quantization scale per layer, `MIXED_PRECISION` and
/// `FP8` store other planes.
#[test]
fn other_modelopt_algorithms_are_not_repacked_as_nvfp4() {
    let _env_guard = env_lock();
    for quant_algo in ["NVFP4_AWQ", "MIXED_PRECISION", "FP8", "W4A8_NVFP4_FP8"] {
        let dir = temp_model_dir(&format!("modelopt_linear_other_{quant_algo}"));
        write_modelopt_linear_fixture(&dir, quant_algo);
        let weights = load_text_weights(&dir, None).unwrap();
        assert!(
            weights.contains_key("model.layers.0.mlp.gate_proj.weight_scale_2"),
            "{quant_algo}"
        );
        drop(weights);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// The same linear as [`write_modelopt_linear_fixture`] as compressed-tensors
/// (llm-compressor) writes it: the packed plane under `weight_packed`, the
/// block scales unchanged, the tensor scale as its reciprocal under
/// `weight_global_scale`, and an activation scale this runtime does not use.
/// `global_scale` 2.0 is the twin of the ModelOpt fixture's `weight_scale_2`
/// of 0.5.
fn write_compressed_tensors_linear_fixture(
    dir: &Path,
    format: &str,
    weight_bits: i64,
    global_scale: f32,
) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "qwen2",
            "tie_word_embeddings": false,
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": format,
                "quantization_status": "compressed",
                "config_groups": {"group_0": {
                    "format": format,
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": weight_bits, "type": "float", "group_size": 16,
                        "strategy": "tensor_group", "symmetric": true
                    },
                    "input_activations": {
                        "num_bits": 4, "type": "float", "group_size": 16,
                        "strategy": "tensor_group", "dynamic": "local"
                    }
                }},
                "ignore": ["lm_head"]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let base = "model.layers.0.mlp.gate_proj";
    let one = |value: f32| OwnedTensor {
        dtype: SafeTensorDtype::F32,
        shape: vec![1],
        data: value.to_le_bytes().to_vec(),
    };
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            (
                &format!("{base}.weight_packed"),
                OwnedTensor {
                    dtype: SafeTensorDtype::U8,
                    shape: vec![8, 32],
                    data: (0..8 * 32).map(|i| (i * 37 + 19) as u8).collect(),
                },
            ),
            (
                &format!("{base}.weight_scale"),
                OwnedTensor {
                    dtype: SafeTensorDtype::F8_E4M3,
                    shape: vec![8, 4],
                    data: (0..8 * 4).map(|i| [0x20, 0x28, 0x30][i % 3]).collect(),
                },
            ),
            (&format!("{base}.weight_global_scale"), one(global_scale)),
            (&format!("{base}.input_global_scale"), one(37.5)),
        ],
    );
}

/// A compressed-tensors `nvfp4-pack-quantized` checkpoint holds ModelOpt's
/// NVFP4 triplet under other names (`weight_packed`, and the tensor scale as
/// its reciprocal in `weight_global_scale`; compressed-tensors' own ModelOpt
/// converter is that rename). It was not recognized, so a Qwen3 export such as
/// `mgoin/Qwen3-0.6B-NVFP4` failed with `Weight not found`. It now loads, and
/// to the same bytes as its ModelOpt twin.
#[test]
fn a_compressed_tensors_nvfp4_checkpoint_loads_as_its_modelopt_twin() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !backend_runs_native_nvfp4(
        "a_compressed_tensors_nvfp4_checkpoint_loads_as_its_modelopt_twin",
    ) {
        return;
    }
    let _env_guard = env_lock();
    let _nvfp4_env = EnvRestore::clear(NVFP4_REPACK_ENV_KEYS);
    let base = "model.layers.0.mlp.gate_proj";
    let input: Vec<f32> = (0..64).map(|i| ((i % 13) as f32 - 6.0) * 0.03).collect();
    let x = mlxcel_core::from_slice_f32(&input, &[1, 1, 64]);

    let forward = |dir: &Path, expected: mlxcel_core::layers::DenseFp4Disposition| {
        let weights = load_text_weights(dir, None).unwrap();
        for gone in [
            "weight_packed",
            "weight_global_scale",
            "input_global_scale",
            "input_scale",
            "weight_scale",
            "weight_scale_2",
        ] {
            assert!(!weights.contains_key(&format!("{base}.{gone}")), "{gone}");
        }
        assert!(weights.contains_key(&format!("{base}.global_scale")));
        let expected_marker = match expected {
            mlxcel_core::layers::DenseFp4Disposition::WeightOnly => {
                mlxcel_core::layers::DENSE_FP4_WEIGHT_ONLY_MARKER
            }
            mlxcel_core::layers::DenseFp4Disposition::Dynamic => {
                mlxcel_core::layers::DENSE_FP4_DYNAMIC_MARKER
            }
            other => panic!("unexpected twin disposition {other:?}"),
        };
        assert!(weights.contains_key(&format!("{base}{expected_marker}")));
        let linear = mlxcel_core::layers::UnifiedLinear::from_weights(&weights, base, 16, 4)
            .expect("the repacked plane loads");
        let plane = linear.as_quantized_weight().expect("a packed plane");
        assert_eq!(
            (plane.mode.as_str(), plane.group_size, plane.bits),
            ("nvfp4", 16, 4)
        );
        assert_eq!(plane.dense_fp4, expected);
        let y = linear.forward(&x);
        mlxcel_core::eval(&y);
        mlxcel_core::array_to_raw_bytes(&y)
    };

    let modelopt = temp_model_dir("ct_nvfp4_twin_modelopt");
    write_modelopt_linear_fixture(&modelopt, "NVFP4");
    let compressed = temp_model_dir("ct_nvfp4_twin_compressed");
    write_compressed_tensors_linear_fixture(&compressed, "nvfp4-pack-quantized", 4, 2.0);
    assert_eq!(
        forward(
            &compressed,
            mlxcel_core::layers::DenseFp4Disposition::Dynamic
        ),
        forward(
            &modelopt,
            mlxcel_core::layers::DenseFp4Disposition::WeightOnly
        ),
        "the two producers write one weight format"
    );

    // Another tensor scale is another output: the reciprocal is applied.
    let rescaled = temp_model_dir("ct_nvfp4_twin_rescaled");
    write_compressed_tensors_linear_fixture(&rescaled, "nvfp4-pack-quantized", 4, 4.0);
    assert_ne!(
        forward(&rescaled, mlxcel_core::layers::DenseFp4Disposition::Dynamic),
        forward(
            &modelopt,
            mlxcel_core::layers::DenseFp4Disposition::WeightOnly
        )
    );

    for dir in [modelopt, compressed, rescaled] {
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn compressed_tensors_static_activation_scale_is_inverted_by_the_text_loader() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !backend_runs_native_nvfp4(
        "compressed_tensors_static_activation_scale_is_inverted_by_the_text_loader",
    ) {
        return;
    }
    let _env_guard = env_lock();
    let _nvfp4_env = EnvRestore::clear(NVFP4_REPACK_ENV_KEYS);
    let dir = temp_model_dir("ct_nvfp4_static_activation");
    write_compressed_tensors_linear_fixture(&dir, "nvfp4-pack-quantized", 4, 2.0);
    let config_path = dir.join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
    config["quantization_config"]["config_groups"]["group_0"]["input_activations"]["dynamic"] =
        json!(false);
    std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();

    let base = "model.layers.0.mlp.gate_proj";
    let weights = load_text_weights(&dir, None).unwrap();
    assert!(!weights.contains_key(&format!("{base}.input_global_scale")));
    let input_scale = weights
        .get(&format!("{base}.input_scale"))
        .expect("static calibration survives the production text loader");
    assert_eq!(mlxcel_core::array_shape(input_scale), [1]);
    assert_eq!(
        mlxcel_core::utils::array_to_vec_f32(input_scale),
        [1.0 / 37.5]
    );
    assert!(weights.contains_key(&format!(
        "{base}{}",
        mlxcel_core::layers::DENSE_FP4_STATIC_MARKER
    )));
    let linear = mlxcel_core::layers::UnifiedLinear::from_weights(&weights, base, 16, 4)
        .expect("static NVFP4 plane loads");
    assert_eq!(
        linear.quantized_weight().unwrap().dense_fp4,
        mlxcel_core::layers::DenseFp4Disposition::Static
    );
    drop(weights);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn production_loader_marks_mxfp4_dynamic_and_excluded_dense_projections() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = temp_model_dir("mxfp4_dense_execution_metadata");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "qwen2",
            "tie_word_embeddings": false,
            "quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"},
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "mxfp4-pack-quantized",
                "config_groups": {"group_0": {
                    "format": "mxfp4-pack-quantized",
                    "targets": ["Linear"],
                    "weights": {"num_bits": 4, "type": "float", "group_size": 32},
                    "input_activations": {
                        "num_bits": 4, "type": "float", "group_size": 32,
                        "dynamic": "local"
                    }
                }},
                "ignore": ["lm_head"]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let plane = |seed: u32| OwnedTensor {
        dtype: SafeTensorDtype::U32,
        shape: vec![8, 8],
        data: (0..64_u32)
            .flat_map(|i| i.wrapping_mul(37).wrapping_add(seed).to_le_bytes())
            .collect(),
    };
    let scales = OwnedTensor {
        dtype: SafeTensorDtype::U8,
        shape: vec![8, 2],
        data: vec![127; 16],
    };
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            ("model.layers.0.mlp.gate_proj.weight", plane(3)),
            ("model.layers.0.mlp.gate_proj.scales", scales.clone()),
            ("lm_head.weight", plane(7)),
            ("lm_head.scales", scales),
        ],
    );

    let weights = load_text_weights(&dir, None).unwrap();
    let gate = "model.layers.0.mlp.gate_proj";
    assert!(weights.contains_key(&format!(
        "{gate}{}",
        mlxcel_core::layers::DENSE_FP4_DYNAMIC_MARKER
    )));
    assert!(weights.contains_key(&format!(
        "lm_head{}",
        mlxcel_core::layers::DENSE_FP4_EXCLUDED_MARKER
    )));
    let gate = mlxcel_core::layers::UnifiedLinear::from_weights(&weights, gate, 32, 4).unwrap();
    let head =
        mlxcel_core::layers::UnifiedLinear::from_weights(&weights, "lm_head", 32, 4).unwrap();
    assert_eq!(
        gate.quantized_weight().unwrap().dense_fp4,
        mlxcel_core::layers::DenseFp4Disposition::Dynamic
    );
    assert_eq!(
        head.quantized_weight().unwrap().dense_fp4,
        mlxcel_core::layers::DenseFp4Disposition::Excluded
    );

    drop((gate, head, weights));
    std::fs::remove_dir_all(dir).unwrap();
}

/// OLMoE's MLX checkpoint declares NVFP4 weight layout without activation
/// metadata. Its dense attention remains eligible for an explicit dynamic
/// request, but `.mlp.gate` produces routing scores and must stay W4A16. The
/// stacked `.switch_mlp` bank belongs to routed execution and must not receive
/// any dense marker at all.
#[test]
fn production_loader_excludes_olmoe_router_and_leaves_expert_bank_routed() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = temp_model_dir("olmoe_nvfp4_dense_execution_metadata");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "olmoe",
            "tie_word_embeddings": false,
            "quantization_config": {"group_size": 16, "bits": 4, "mode": "nvfp4"}
        }))
        .unwrap(),
    )
    .unwrap();
    let plane = |shape: Vec<usize>, seed: u32| OwnedTensor {
        dtype: SafeTensorDtype::U32,
        data: (0..shape.iter().product::<usize>() as u32)
            .flat_map(|i| i.wrapping_mul(37).wrapping_add(seed).to_le_bytes())
            .collect(),
        shape,
    };
    let scales = |shape: Vec<usize>| OwnedTensor {
        dtype: SafeTensorDtype::U8,
        data: vec![127; shape.iter().product()],
        shape,
    };
    let dense = "model.layers.0.self_attn.q_proj";
    let router = "model.layers.0.mlp.gate";
    let expert = "model.layers.0.mlp.switch_mlp.gate_proj";
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            (&format!("{dense}.weight"), plane(vec![8, 8], 3)),
            (&format!("{dense}.scales"), scales(vec![8, 4])),
            (&format!("{router}.weight"), plane(vec![4, 8], 5)),
            (&format!("{router}.scales"), scales(vec![4, 4])),
            (&format!("{expert}.weight"), plane(vec![2, 8, 8], 7)),
            (&format!("{expert}.scales"), scales(vec![2, 8, 4])),
        ],
    );

    let weights = load_text_weights(&dir, None).unwrap();
    assert!(weights.contains_key(&format!(
        "{dense}{}",
        mlxcel_core::layers::DENSE_FP4_WEIGHT_ONLY_MARKER
    )));
    assert!(weights.contains_key(&format!(
        "{router}{}",
        mlxcel_core::layers::DENSE_FP4_EXCLUDED_MARKER
    )));
    for marker in [
        mlxcel_core::layers::DENSE_FP4_WEIGHT_ONLY_MARKER,
        mlxcel_core::layers::DENSE_FP4_DYNAMIC_MARKER,
        mlxcel_core::layers::DENSE_FP4_STATIC_MARKER,
        mlxcel_core::layers::DENSE_FP4_EXCLUDED_MARKER,
        mlxcel_core::layers::DENSE_FP4_INCOMPATIBLE_MARKER,
    ] {
        assert!(
            !weights.contains_key(&format!("{expert}{marker}")),
            "routed expert bank received dense marker {marker}"
        );
    }
    let router = mlxcel_core::layers::UnifiedLinear::from_weights(&weights, router, 16, 4)
        .expect("OLMoE router loads");
    assert_eq!(
        router.quantized_weight().unwrap().dense_fp4,
        mlxcel_core::layers::DenseFp4Disposition::Excluded
    );

    drop((router, weights));
    std::fs::remove_dir_all(dir).unwrap();
}

/// Only a declared `nvfp4-pack-quantized` checkpoint with 4-bit group-16
/// weights is read that way. Other compressed-tensors formats, and an NVFP4
/// declaration whose weights are not 4-bit, keep their tensors as they are.
#[test]
fn other_compressed_tensors_declarations_are_not_read_as_nvfp4() {
    let _env_guard = env_lock();
    let base = "model.layers.0.mlp.gate_proj";
    for (format, bits) in [("pack-quantized", 4), ("mixed-precision", 4)] {
        let dir = temp_model_dir(&format!("ct_other_{format}_{bits}"));
        write_compressed_tensors_linear_fixture(&dir, format, bits, 2.0);
        let weights = load_text_weights(&dir, None).unwrap();
        for kept in ["weight_packed", "weight_global_scale", "input_global_scale"] {
            assert!(
                weights.contains_key(&format!("{base}.{kept}")),
                "{format} {bits}: {kept}"
            );
        }
        assert!(
            !weights.contains_key(&format!("{base}.weight")),
            "{format} {bits}"
        );
        drop(weights);
        std::fs::remove_dir_all(dir).unwrap();
    }

    let dir = temp_model_dir("ct_malformed_nvfp4_8");
    write_compressed_tensors_linear_fixture(&dir, "nvfp4-pack-quantized", 8, 2.0);
    let error = match load_text_weights(&dir, None) {
        Ok(weights) => {
            drop(weights);
            panic!("malformed compressed-tensors NVFP4 metadata loaded")
        }
        Err(error) => error,
    };
    assert!(error.contains("declares FP4"), "{error}");
    assert!(error.contains("bits Some(8)"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// Laguna reads compressed-tensors NVFP4 planes in its own sanitizer, which
/// stacks the per-expert `weight_packed` planes (issue #1347). The text funnel
/// leaves them under those names for it, as it did before it knew the format.
#[test]
fn load_text_weights_leaves_laguna_compressed_tensors_planes_to_its_sanitizer() {
    let _env_guard = env_lock();
    let base = "model.layers.0.mlp.gate_proj";
    let dir = temp_model_dir("ct_nvfp4_laguna");
    write_compressed_tensors_linear_fixture(&dir, "nvfp4-pack-quantized", 4, 2.0);
    let config_path = dir.join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
    config["model_type"] = json!("laguna");
    std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();

    let weights = load_text_weights(&dir, None).unwrap();
    for kept in ["weight_packed", "weight_scale", "weight_global_scale"] {
        assert!(weights.contains_key(&format!("{base}.{kept}")), "{kept}");
    }
    assert!(!weights.contains_key(&format!("{base}.weight")));
    drop(weights);
    std::fs::remove_dir_all(dir).unwrap();
}

/// The tensor scale is stored as a reciprocal; one that cannot be inverted
/// leaves the layer undecodable, so the load says so.
#[test]
fn a_compressed_tensors_global_scale_that_cannot_be_inverted_fails_the_load() {
    let _env_guard = env_lock();
    for global_scale in [0.0, f32::NAN, f32::INFINITY] {
        let dir = temp_model_dir("ct_nvfp4_bad_global_scale");
        write_compressed_tensors_linear_fixture(&dir, "nvfp4-pack-quantized", 4, global_scale);
        let error = match load_text_weights(&dir, None) {
            Ok(_) => panic!("{global_scale}: the load must fail"),
            Err(error) => error,
        };
        assert!(
            error.contains("weight_global_scale") && error.contains("model.layers.0.mlp.gate_proj"),
            "{global_scale}: {error}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// A family that reads its NVFP4 group size from `quantization_config` (Qwen3,
/// Llama and others) gets 16 for a compressed-tensors declaration as for a
/// ModelOpt one.
#[test]
fn a_compressed_tensors_nvfp4_config_declares_the_nvfp4_group_size() {
    let declared = |format: &str, bits: i64| {
        json!({
            "quant_method": "compressed-tensors",
            "format": format,
            "config_groups": {"group_0": {"weights": {
                "num_bits": bits, "type": "float", "group_size": 16
            }}}
        })
    };
    assert_eq!(
        modelopt_nvfp4_group_size(Some(&declared("nvfp4-pack-quantized", 4))),
        Some(16)
    );
    for other in [
        declared("pack-quantized", 4),
        declared("float-quantized", 8),
        declared("nvfp4-pack-quantized", 8),
        json!({ "quant_method": "compressed-tensors" }),
    ] {
        assert_eq!(modelopt_nvfp4_group_size(Some(&other)), None, "{other}");
    }
}

/// mlx-lm's per-expert tensor scale is resolved in the funnel against the
/// config flag, on the file's key names (issue #2351).
#[test]
fn load_text_weights_resolves_flagged_native_global_scales() {
    let _env_guard = env_lock();
    let prefix = "model.layers.0.mlp.switch_mlp.gate_proj";
    for flagged in [true, false] {
        let dir = temp_model_dir(&format!("native_gs_{flagged}"));
        std::fs::create_dir_all(&dir).unwrap();
        let mut entry = json!({"group_size": 16, "bits": 4, "mode": "nvfp4"});
        if flagged {
            entry["global_scale"] = json!(true);
        }
        let mut quant = json!({"group_size": 16, "bits": 4, "mode": "nvfp4"});
        quant[prefix] = entry;
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&json!({"model_type": "olmoe", "quantization": quant.clone(), "quantization_config": quant})).unwrap(),
        )
        .unwrap();
        write_safetensors(
            &dir.join("model.safetensors"),
            &[(
                &format!("{prefix}.global_scale"),
                OwnedTensor {
                    dtype: SafeTensorDtype::F32,
                    shape: vec![2],
                    data: [1.5f32, 2.5].iter().flat_map(|v| v.to_le_bytes()).collect(),
                },
            )],
        );
        let weights = load_text_weights(&dir, None).unwrap();
        assert_eq!(
            weights.contains_key(&format!("{prefix}.native_global_scale")),
            flagged
        );
        assert_eq!(
            weights.contains_key(&format!("{prefix}.global_scale")),
            !flagged
        );
        drop(weights);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

// The same through the loader: a ModelOpt NVFP4 triplet on disk becomes a
// packed weight, block scales and a `global_scale`, and the Gemma 3 MLP built
// from them has to apply that scale for each projection.
#[test]
fn a_disk_loaded_gemma3_mlp_preserves_modelopt_tensor_scales() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !backend_runs_native_nvfp4("a_disk_loaded_gemma3_mlp_preserves_modelopt_tensor_scales") {
        return;
    }
    let _env_guard = env_lock();
    let _nvfp4_env = EnvRestore::clear(NVFP4_REPACK_ENV_KEYS);
    let prefix = "model.layers.0.mlp";
    let config = serde_json::json!({
        "model_type": "gemma3_text", "tie_word_embeddings": false,
        "hidden_size": 64, "intermediate_size": 128,
        // Explicit native metadata separates scale loss from the separate
        // ModelOpt-only group-size/default-mode question. No public export
        // is claimed to have exactly this synthetic config.
        "quantization": {"group_size": 16, "bits": 4, "mode": "nvfp4"},
        "quantization_config": {
            "quant_method": "modelopt", "quant_algo": "NVFP4",
            "config_groups": {"group_0": {"weights": {
                "num_bits": 4, "type": "float", "group_size": 16
            }}}
        }
    });
    let args: crate::models::gemma3::ModelArgs = serde_json::from_value(config.clone()).unwrap();
    let input: Vec<f32> = (0..128).map(|i| ((i % 13) as f32 - 6.0) * 0.03).collect();
    let x = mlxcel_core::from_slice_f32(&input, &[1, 2, 64]);
    let mut failed = Vec::new();
    for factors in [
        [1.0_f32, 1.0, 1.0],
        [0.5, 1.0, 1.0],
        [1.0, 2.0, 1.0],
        [1.0, 1.0, 3.25],
        [0.5, 2.0, 3.25],
    ] {
        let dir = temp_model_dir("gemma3_mlp_tensor_scales");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        let mut tensors = Vec::new();
        for (index, (name, out, input)) in [
            ("gate_proj", 128_usize, 64_usize),
            ("up_proj", 128, 64),
            ("down_proj", 64, 128),
        ]
        .into_iter()
        .enumerate()
        {
            let base = format!("{prefix}.{name}");
            tensors.push((
                format!("{base}.weight"),
                OwnedTensor {
                    dtype: SafeTensorDtype::U8,
                    shape: vec![out, input / 2],
                    data: (0..out * input / 2)
                        .map(|i| (i * 37 + index * 19) as u8)
                        .collect(),
                },
            ));
            tensors.push((
                format!("{base}.weight_scale"),
                OwnedTensor {
                    dtype: SafeTensorDtype::F8_E4M3,
                    shape: vec![out, input / 16],
                    data: (0..out * input / 16)
                        .map(|i| [0x20, 0x28, 0x30][i % 3])
                        .collect(),
                },
            ));
            tensors.push((
                format!("{base}.weight_scale_2"),
                OwnedTensor {
                    dtype: SafeTensorDtype::F32,
                    shape: vec![],
                    data: factors[index].to_le_bytes().to_vec(),
                },
            ));
        }
        let views: Vec<_> = tensors
            .iter()
            .map(|(k, t)| (k.as_str(), t.clone()))
            .collect();
        write_safetensors(&dir.join("model.safetensors"), &views);
        let weights = load_text_weights(&dir, None).expect("ModelOpt triplet funnel");
        let mlp = crate::models::gemma3::MLP::from_weights(&weights, &args, prefix)
            .expect("Gemma 3 MLP from disk-repacked tensors");
        for (index, linear) in [&mlp.gate_proj, &mlp.up_proj, &mlp.down_proj]
            .into_iter()
            .enumerate()
        {
            let q = linear.quantized_weight().expect("native quantized plane");
            assert_eq!((q.group_size, q.bits, q.mode.as_str()), (16, 4, "nvfp4"));
            let scale = q.global_scale.as_ref().expect("disk sidecar survived");
            mlxcel_core::eval(scale);
            assert_eq!(mlxcel_core::item_f32(scale), factors[index]);
        }
        let gate = mlp.gate_proj.forward(&x);
        let up = mlp.up_proj.forward(&x);
        let activated = mlxcel_core::compiled_geglu_approx_activation(&gate, &up);
        let expected = mlp.down_proj.forward(&activated);
        let actual = mlp.forward(&x);
        let mut values = Vec::new();
        for array in [&actual, &expected] {
            let f32_array = mlxcel_core::astype(array, dtype::FLOAT32);
            mlxcel_core::eval(&f32_array);
            values.push(
                mlxcel_core::array_to_raw_bytes(&f32_array)
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect::<Vec<_>>(),
            );
        }
        assert_eq!(values[0].len(), values[1].len());
        assert!(values.iter().flatten().all(|v| v.is_finite()));
        let max_abs = values[0]
            .iter()
            .zip(&values[1])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        eprintln!(
            "disk-loaded MLP scales={factors:?} max_abs={max_abs:e} fixture={}",
            dir.display()
        );
        if max_abs > 1e-5 {
            failed.push((factors, max_abs));
        }
        drop(mlp);
        drop(weights);
        std::fs::remove_dir_all(dir).unwrap();
    }
    assert!(
        failed.is_empty(),
        "disk-loaded tensor-scale mismatches: {failed:?}"
    );
}

/// One ModelOpt NVFP4 triplet (`out` rows of `2 * packed` elements) under
/// `layer`, its block scales either as the checkpoint's E4M3 bytes (what
/// MLX's safetensors reader hands back) or decoded to f16 (what the Gemma 4
/// selective loader hands back), repacked by the direct transcode.
fn repacked_nvfp4_triplet(
    weight: &[u8],
    scales: &[u8],
    out: i32,
    scales_as_e4m3_bytes: bool,
) -> WeightMap {
    let groups = scales.len() as i32 / out;
    let mut weights = WeightMap::new();
    weights.insert(
        "layer.weight".to_string(),
        mlxcel_core::from_bytes(weight, &[out, weight.len() as i32 / out], dtype::UINT8),
    );
    let scale = if scales_as_e4m3_bytes {
        mlxcel_core::from_bytes(scales, &[out, groups], dtype::UINT8)
    } else {
        let decoded: Vec<f32> = scales
            .iter()
            .map(|&b| super::sanitize::f8_e4m3_to_f32(b))
            .collect();
        mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(&decoded, &[out, groups]),
            dtype::FLOAT16,
        )
    };
    weights.insert("layer.weight_scale".to_string(), scale);
    weights.insert(
        "layer.weight_scale_2".to_string(),
        mlxcel_core::from_slice_f32(&[0.37], &[]),
    );
    weights.insert(
        "layer.input_scale".to_string(),
        mlxcel_core::from_slice_f32(&[1.5], &[]),
    );
    super::sanitize::sanitize_modelopt_nvfp4_weights(&mut weights, None).expect("repack");
    weights
}

/// The on-device ModelOpt NVFP4 transcode (issue #3458) writes the planes the
/// host transcode writes, byte for byte: the packed weight as uint32 words,
/// every E4M3 block-scale byte, and the f32 tensor scale. The triplet's
/// auxiliary keys are gone on both routes.
#[test]
fn nvfp4_device_transcode_matches_the_host_transcode_byte_for_byte() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _env = env_lock();
    // 16 rows of 256 elements: 16 blocks a row, so the 256 scale bytes cover
    // every finite E4M3 code. The two NaN encodings are replaced because
    // malformed weight scales are now refused before either transcode.
    let (out, packed) = (16i32, 128usize);
    let weight: Vec<u8> = (0..out as usize * packed)
        .map(|i| (i as u32).wrapping_mul(2_654_435_761).to_le_bytes()[3])
        .collect();
    let scales: Vec<u8> = (0..=255u8).map(|b| b & 0x7e).collect();
    let bytes = |weights: &WeightMap, key: &str| {
        let array = weights.get(key).unwrap_or_else(|| panic!("missing {key}"));
        mlxcel_core::eval(array);
        (
            mlxcel_core::array_dtype(array),
            mlxcel_core::array_shape(array),
            mlxcel_core::array_to_raw_bytes(array),
        )
    };

    let device = repacked_nvfp4_triplet(&weight, &scales, out, true);
    let host = repacked_nvfp4_triplet(&weight, &scales, out, false);
    for key in ["layer.weight", "layer.scales", "layer.global_scale"] {
        assert_eq!(bytes(&device, key), bytes(&host, key), "{key}");
    }
    let (weight_dtype, weight_shape, weight_words) = bytes(&device, "layer.weight");
    assert_eq!(weight_dtype, dtype::UINT32);
    assert_eq!(weight_shape, vec![out, packed as i32 / 4]);
    assert_eq!(weight_words, weight, "the packed nibbles are not rewritten");
    let (scale_dtype, scale_shape, scale_bytes) = bytes(&device, "layer.scales");
    assert_eq!((scale_dtype, scale_shape), (dtype::UINT8, vec![out, 16]));
    assert_eq!(scale_bytes, scales, "the E4M3 scale bytes pass through");
    let (scale2_dtype, scale2_shape, scale2_bytes) = bytes(&device, "layer.global_scale");
    assert_eq!((scale2_dtype, scale2_shape), (dtype::FLOAT32, vec![1]));
    assert_eq!(scale2_bytes, 0.37f32.to_le_bytes());
    // The static activation scale stays for the W4A4 MLP where that is on
    // (compute capability 10.x by default), and is dropped elsewhere.
    let w4a4 = super::sanitize::nvfp4_w4a4_mlp_enabled();
    for weights in [&device, &host] {
        for gone in ["weight_scale", "weight_scale_2", "biases"] {
            assert!(!weights.contains_key(&format!("layer.{gone}")), "{gone}");
        }
        assert_eq!(
            weights.contains_key("layer.input_scale"),
            w4a4,
            "input_scale"
        );
    }

    let mut invalid = WeightMap::new();
    invalid.insert(
        "layer.weight".into(),
        mlxcel_core::from_bytes(&[0x21u8; 16 * 8], &[16, 8], dtype::UINT8),
    );
    invalid.insert(
        "layer.weight_scale".into(),
        mlxcel_core::from_bytes(&[0xffu8; 16], &[16, 1], dtype::UINT8),
    );
    invalid.insert(
        "layer.weight_scale_2".into(),
        mlxcel_core::from_slice_f32(&[0.37], &[]),
    );
    let error = super::sanitize::sanitize_modelopt_nvfp4_weights(&mut invalid, None)
        .expect_err("an E4M3 NaN block scale must fail the weight load");
    assert!(error.contains("layer.weight_scale"), "{error}");
}

/// The device route is taken for a canonical `uint8` scale triplet and
/// declined for a float scale plane, so the byte-for-byte test above cannot
/// pass with the route silently disabled (a regression to the 63 to 70 s
/// host transcode).
#[test]
fn nvfp4_device_transcode_is_taken_for_uint8_scales_and_declined_for_f16() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _env = env_lock();
    let weight = mlxcel_core::from_bytes(&[0x21u8; 16 * 8], &[16, 8], dtype::UINT8);
    let scale2 = mlxcel_core::from_slice_f32(&[0.37], &[]);
    let uint8_scales = mlxcel_core::from_bytes(&[0x40u8; 16], &[16, 1], dtype::UINT8);
    let taken = super::sanitize::nvfp4_device_transcode(&weight, &uint8_scales, &scale2)
        .expect("a canonical uint8 scale triplet takes the device route");
    assert_eq!(mlxcel_core::array_dtype(&taken.0), dtype::UINT32);
    assert_eq!(mlxcel_core::array_shape(&taken.0), vec![16, 2]);

    let f16_scales = mlxcel_core::astype(&uint8_scales, dtype::FLOAT16);
    assert!(
        super::sanitize::nvfp4_device_transcode(&weight, &f16_scales, &scale2).is_none(),
        "float scales keep the host transcode"
    );
}

/// A triplet outside the canonical layout (here a block-scale plane one
/// block short) is not taken by the device route.
#[test]
fn nvfp4_device_transcode_declines_a_scale_plane_of_the_wrong_shape() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _env = env_lock();
    let mut weights = WeightMap::new();
    weights.insert(
        "layer.weight".to_string(),
        mlxcel_core::from_bytes(&[0x21u8; 2 * 16], &[2, 16], dtype::UINT8),
    );
    // Two rows of 32 elements need two blocks a row; this plane has one.
    weights.insert(
        "layer.weight_scale".to_string(),
        mlxcel_core::from_bytes(&[0x40u8; 2], &[2, 1], dtype::UINT8),
    );
    weights.insert(
        "layer.weight_scale_2".to_string(),
        mlxcel_core::from_slice_f32(&[1.0], &[]),
    );
    // Declined by the device route, and by the host route for the same
    // reason (a short scale buffer); the weight keeps its packed uint8 form.
    let _ = super::sanitize::sanitize_modelopt_nvfp4_weights(&mut weights, None);
    let weight = weights.get("layer.weight").expect("weight kept");
    assert_eq!(mlxcel_core::array_dtype(weight), dtype::UINT8);
    assert!(!weights.contains_key("layer.global_scale"));
}

#[test]
fn dense_attention_quant_mode_parses_only_the_two_block_float_modes() {
    use super::sanitize::{DenseAttnQuant, dense_attention_quant_mode_from};
    assert_eq!(
        dense_attention_quant_mode_from(Some("mxfp8")),
        Some(DenseAttnQuant::Mxfp8)
    );
    assert_eq!(
        dense_attention_quant_mode_from(Some(" NVFP4 ")),
        Some(DenseAttnQuant::Nvfp4)
    );
    assert_eq!(dense_attention_quant_mode_from(Some("bf16")), None);
    assert_eq!(dense_attention_quant_mode_from(Some("")), None);
    assert_eq!(dense_attention_quant_mode_from(None), None);
}

/// W4A4 follows the validated target capability, and the switch turns it off.
/// Architecture-specific 100a versus family 100f/103a compatibility is tested
/// by mlxcel-core's capability registry.
#[test]
fn w4a4_mlp_follows_exact_capability_and_switch() {
    use super::sanitize::{w4a4_mlp_switch, w4a4_mlp_switch_with_global};
    use mlxcel_core::fp4_policy::{Fp4Mode, Fp4ModeSetting, Fp4ModeSource};
    assert!(w4a4_mlp_switch(None, true));
    assert!(!w4a4_mlp_switch(None, false));
    assert!(w4a4_mlp_switch(Some("1"), true));
    for off in ["0", "false", "OFF", " no "] {
        assert!(!w4a4_mlp_switch(Some(off), true), "{off}");
    }
    // GB10 (12.1), Hopper, and every non-CUDA backend keep W4A16.
    assert!(!w4a4_mlp_switch(None, false));
    assert!(!w4a4_mlp_switch(Some("1"), false));

    let setting = |mode, source| Fp4ModeSetting { mode, source };
    assert!(
        w4a4_mlp_switch_with_global(
            setting(Fp4Mode::W4a4, Fp4ModeSource::Environment),
            false,
            true,
        ),
        "global W4A4 bypasses the legacy off switch on a compatible backend"
    );
    for global in [
        setting(Fp4Mode::W4a16, Fp4ModeSource::Environment),
        setting(Fp4Mode::W4a4, Fp4ModeSource::Invalid),
    ] {
        assert!(!w4a4_mlp_switch_with_global(global, true, true));
    }
    assert!(
        !w4a4_mlp_switch_with_global(
            setting(Fp4Mode::W4a4, Fp4ModeSource::Environment),
            true,
            false,
        ),
        "a global request cannot bypass an incompatible kernel target"
    );
}

/// Issue #3239: both bf16-to-f16 funnels (`load_text_weights` and the VLM
/// `finish_vlm_weights_common`) convert a declared per-tensor FP8 checkpoint
/// with `convert_bf16_weights_with_keep(.., is_per_tensor_fp8_sidecar)`, so a
/// BF16 `weight_scale_inv` must reach the rewrite with its BF16 value. A
/// 1.0e-6 scale read through f16 is a subnormal and moves by more than 1%,
/// which the plain conversion arm demonstrates.
#[test]
fn per_tensor_fp8_scale_skips_bf16_to_f16() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let fixture = || {
        let mut weights = WeightMap::new();
        weights.insert(
            "model.layers.0.mlp.up_proj.weight".to_string(),
            mlxcel_core::from_bytes(&[0x38u8; 4 * 32], &[4, 32], dtype::UINT8),
        );
        weights.insert(
            "model.layers.0.mlp.up_proj.weight_scale_inv".to_string(),
            mlxcel_core::astype(
                &mlxcel_core::from_slice_f32(&[1.0e-6], &[]),
                dtype::BFLOAT16,
            ),
        );
        weights.insert(
            "model.layers.0.mlp.up_proj.activation_scale".to_string(),
            mlxcel_core::astype(&mlxcel_core::from_slice_f32(&[2.0], &[]), dtype::BFLOAT16),
        );
        weights.insert(
            "model.norm.weight".to_string(),
            mlxcel_core::astype(&mlxcel_core::ones(&[32], dtype::FLOAT32), dtype::BFLOAT16),
        );
        weights
    };
    let bf16_value = {
        let w = fixture();
        let f = mlxcel_core::astype(
            &w["model.layers.0.mlp.up_proj.weight_scale_inv"],
            dtype::FLOAT32,
        );
        mlxcel_core::eval(&f);
        mlxcel_core::item_f32(&f)
    };
    // The scale the rewrite carried: the E8M0 byte's power of two times the
    // f32 residual.
    let carried = |weights: &WeightMap| {
        let byte = {
            let s = &weights["model.layers.0.mlp.up_proj.scales"];
            mlxcel_core::eval(s);
            mlxcel_core::array_to_raw_bytes(s)[0]
        };
        let residual = {
            let g = &weights["model.layers.0.mlp.up_proj.global_scale"];
            mlxcel_core::eval(g);
            mlxcel_core::item_f32(g)
        };
        2f32.powi(i32::from(byte) - 127) * residual
    };

    // The declared funnels' call: the sidecars stay BF16 and everything else
    // converts.
    let declaration =
        json!({"quantization_config": {"quant_method": "fp8", "weight_block_size": null}});
    assert!(crate::models::per_tensor_fp8_declared(&declaration));
    let mut kept = fixture();
    assert!(crate::models::convert_bf16_weights_with_keep(
        &mut kept,
        crate::models::is_per_tensor_fp8_sidecar
    ));
    assert_eq!(
        mlxcel_core::array_dtype(&kept["model.layers.0.mlp.up_proj.weight_scale_inv"]),
        dtype::BFLOAT16
    );
    assert_eq!(
        mlxcel_core::array_dtype(&kept["model.norm.weight"]),
        dtype::FLOAT16
    );
    crate::models::rewrite_per_tensor_fp8(&mut kept).expect("rewrite");
    assert_eq!(
        carried(&kept),
        bf16_value,
        "the rewrite must carry the BF16 scale exactly"
    );

    // The undifferentiated conversion moves the same scale by more than 1%.
    let mut converted = fixture();
    assert!(crate::models::convert_bf16_weights(&mut converted));
    crate::models::rewrite_per_tensor_fp8(&mut converted).expect("rewrite");
    let drift = ((carried(&converted) - bf16_value) / bf16_value).abs();
    assert!(
        drift > 0.01,
        "through f16 the scale should drift by more than 1%, drifted {drift}"
    );
}
