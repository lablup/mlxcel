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

//! Prism Hadamard Qwen3.5 (`prism_hadamard_qwen35`) unit tests.
//!
//! Covers the rotation itself, the rotated linear and embedding layers against
//! a dense matmul built from the same packed plane, the `block == 0` case,
//! every manifest and sign violation, the tied head, and schema routing.
//! No checkpoint is loaded; the packed planes are built by hand because the
//! bridge has no `quantize` entry point.
//!
//! Run with: `cargo test --lib models::prism_hadamard`

use crate::models::ModelType;
use crate::models::detection::get_model_type;
use mlxcel_core::dtype::{FLOAT16, FLOAT32};
use mlxcel_core::hadamard::{
    HadamardManifest, HadamardModule, manifest_from_config, prism_hadamard_rotate, stage,
};
use mlxcel_core::layers::{UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{
    MlxArray, UniquePtr, allclose, astype, dequantize, eval, from_slice_f32, from_slice_i32,
    from_slice_u32, item_bool, matmul, sqrt, square, sum_all, take, transpose,
};
use serde_json::{Value, json};

const GROUP_SIZE: i32 = 128;
const BITS: i32 = 2;

fn f16_array(values: &[f32], shape: &[i32]) -> UniquePtr<MlxArray> {
    astype(&from_slice_f32(values, shape), FLOAT16)
}

fn sign_vector(width: usize, seed: u32) -> Vec<f32> {
    (0..width)
        .map(|i| {
            if (i as u32)
                .wrapping_mul(7)
                .wrapping_add(seed)
                .is_multiple_of(2)
            {
                1.0
            } else {
                -1.0
            }
        })
        .collect()
}

fn packed_words(rows: usize, width: usize, seed: u32) -> Vec<u32> {
    (0..rows * width / 16)
        .map(|i| {
            seed.wrapping_mul(747_796_405)
                .wrapping_add((i as u32).wrapping_mul(2_654_435_761))
        })
        .collect()
}

fn small_scales(count: usize, seed: u32) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let step = ((i as u32).wrapping_mul(31).wrapping_add(seed * 17)) % 97;
            0.001 + step as f32 * 0.000_01
        })
        .collect()
}

fn small_biases(count: usize, seed: u32) -> Vec<f32> {
    (0..count)
        .map(|i| ((i as u32).wrapping_add(seed) % 13) as f32 * 0.000_01)
        .collect()
}

fn packed_weights(
    prefix: &str,
    rows: usize,
    width: usize,
    seed: u32,
    with_signs: bool,
) -> WeightMap {
    let mut weights = WeightMap::new();
    weights.insert(
        format!("{prefix}.weight"),
        from_slice_u32(
            &packed_words(rows, width, seed),
            &[rows as i32, (width / 16) as i32],
        ),
    );
    weights.insert(
        format!("{prefix}.scales"),
        f16_array(
            &small_scales(rows * width / GROUP_SIZE as usize, seed),
            &[rows as i32, (width / GROUP_SIZE as usize) as i32],
        ),
    );
    weights.insert(
        format!("{prefix}.biases"),
        f16_array(
            &small_biases(rows * width / GROUP_SIZE as usize, seed),
            &[rows as i32, (width / GROUP_SIZE as usize) as i32],
        ),
    );
    if with_signs {
        weights.insert(
            format!("{prefix}.signs"),
            from_slice_f32(&sign_vector(width, seed), &[width as i32]),
        );
    }
    weights
}

fn single_module(path: &str, block: i32, embedding: bool) -> HadamardManifest {
    HadamardManifest {
        schema_version: 2,
        modules: vec![HadamardModule {
            path: path.to_string(),
            block,
            embedding,
        }],
    }
}

/// The effective dense `[out, in]` plane of a packed projection, read through
/// the same bridge call the layer uses.
fn dense_weight(weights: &WeightMap, prefix: &str) -> UniquePtr<MlxArray> {
    let weight = weights
        .get(&format!("{prefix}.weight"))
        .expect("packed weight");
    let scales = weights
        .get(&format!("{prefix}.scales"))
        .expect("packed scales");
    let biases = weights
        .get(&format!("{prefix}.biases"))
        .expect("packed biases");
    let biases_ptr = &**biases as *const MlxArray;
    unsafe { dequantize(weight, scales, biases_ptr, GROUP_SIZE, BITS, "affine") }
}

fn load_linear(
    manifest: &HadamardManifest,
    weights: &WeightMap,
    prefix: &str,
) -> Result<UnifiedLinear, String> {
    let scope = stage(manifest);
    let loaded = UnifiedLinear::from_weights(weights, prefix, GROUP_SIZE, BITS);
    let finished = scope.finish();
    match loaded {
        Ok(linear) => {
            finished?;
            Ok(linear)
        }
        Err(error) => Err(error),
    }
}

fn load_embedding(
    manifest: &HadamardManifest,
    weights: &WeightMap,
    prefix: &str,
) -> Result<UnifiedEmbedding, String> {
    let scope = stage(manifest);
    let loaded = UnifiedEmbedding::from_weights(weights, prefix, GROUP_SIZE, BITS);
    let finished = scope.finish();
    match loaded {
        Ok(table) => {
            finished?;
            Ok(table)
        }
        Err(error) => Err(error),
    }
}

fn load_linear_error(manifest: &HadamardManifest, weights: &WeightMap, prefix: &str) -> String {
    match load_linear(manifest, weights, prefix) {
        Ok(_) => panic!("expected the load to fail"),
        Err(error) => error,
    }
}

fn assert_close(actual: &MlxArray, expected: &MlxArray, rtol: f64, atol: f64, what: &str) {
    let close = allclose(actual, expected, rtol, atol);
    eval(&close);
    assert!(item_bool(&close), "{what}: tensors differ beyond tolerance");
}

fn small_activation(width: usize) -> Vec<f32> {
    (0..width).map(|i| 0.01 * (i as f32 * 0.11).sin()).collect()
}

#[test]
fn rotation_round_trip_is_identity_and_preserves_norm() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let width = 512;
    let values: Vec<f32> = (0..width).map(|i| (i as f32 * 0.37).sin()).collect();
    let x = from_slice_f32(&values, &[1, width as i32]);
    let signs = from_slice_f32(&sign_vector(width, 1), &[width as i32]);

    let forward = prism_hadamard_rotate(&x, 512, &signs, false);
    let back = prism_hadamard_rotate(&forward, 512, &signs, true);
    assert_close(&back, &x, 1e-5, 1e-5, "forward then inverse");

    let norm = |array: &MlxArray| sqrt(&sum_all(&square(&astype(array, FLOAT32))));
    assert_close(&norm(&forward), &norm(&x), 1e-5, 1e-5, "norm preservation");
}

#[test]
fn rotated_linear_matches_a_dense_matmul() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (rows, width, block) = (2, 512, 512);
    let prefix = "model.layers.0.mlp.up_proj";
    let weights = packed_weights(prefix, rows, width, 7, true);
    let linear = load_linear(&single_module(prefix, block, false), &weights, prefix)
        .expect("rotated linear loads");

    assert!(matches!(linear, UnifiedLinear::HadamardQuantized { .. }));
    assert!(linear.quantized_weight().is_none());
    assert!(linear.as_quantized_weight().is_none());
    assert!(linear.is_quantized());

    let x = f16_array(&small_activation(width), &[1, width as i32]);
    let signs = weights.get(&format!("{prefix}.signs")).expect("signs");
    let rotated = astype(&prism_hadamard_rotate(&x, block, signs, false), FLOAT16);
    let expected = matmul(&rotated, &transpose(&dense_weight(&weights, prefix)));
    assert_close(
        &linear.forward(&x),
        &expected,
        1e-2,
        2e-3,
        "rotated linear vs dense matmul",
    );
}

#[test]
fn block_zero_skips_the_rotation() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (rows, width) = (2, 512);
    let prefix = "model.layers.0.mlp.down_proj";
    let weights = packed_weights(prefix, rows, width, 3, false);
    let linear = load_linear(&single_module(prefix, 0, false), &weights, prefix)
        .expect("block-0 linear loads");

    match &linear {
        UnifiedLinear::HadamardQuantized { block, signs, .. } => {
            assert_eq!(*block, 0);
            assert!(signs.is_none());
        }
        _ => panic!("expected a HadamardQuantized linear"),
    }

    let x = f16_array(&small_activation(width), &[1, width as i32]);
    let expected = matmul(&x, &transpose(&dense_weight(&weights, prefix)));
    assert_close(
        &linear.forward(&x),
        &expected,
        1e-2,
        2e-3,
        "block-0 linear vs plain quantized matmul",
    );
}

fn base_config() -> Value {
    json!({
        "model_type": "prism_hadamard_qwen35",
        "schema_version": 2,
        "tensor_namespace": "mlx-vlm-qwen3_5",
        "base_model_type": "qwen3_5",
        "gdn_activation_layout": "grouped",
        "quantization": {"bits": 2, "group_size": 128, "mode": "affine"},
        "modules": [
            {"path": "model.layers.0.mlp.up_proj", "block": 512, "embedding": false, "dtype": "float16"}
        ]
    })
}

fn manifest_error(config: &Value) -> String {
    match manifest_from_config(config) {
        Ok(_) => panic!("expected the manifest to be rejected: {config}"),
        Err(error) => error,
    }
}

#[test]
fn manifest_violations_are_named_errors() {
    let config = base_config();
    let parsed = manifest_from_config(&config)
        .expect("valid manifest")
        .expect("hadamard pack");
    assert_eq!(parsed.schema_version, 2);
    assert_eq!(parsed.modules[0].path, "model.layers.0.mlp.up_proj");

    let mut config = base_config();
    config["modules"] = json!([
        {"path": "model.layers.0.mlp.up_proj", "block": 512, "embedding": false, "dtype": "float16"},
        {"path": "language_model.model.layers.0.mlp.up_proj", "block": 512, "embedding": false, "dtype": "float16"}
    ]);
    assert!(manifest_error(&config).contains("Duplicate"));

    let mut config = base_config();
    config["modules"][0]["block"] = json!(256);
    assert!(manifest_error(&config).contains("block 256"));

    let mut config = base_config();
    config["tensor_namespace"] = json!("mlx-lm-text");
    assert!(manifest_error(&config).contains("tensor_namespace"));

    let mut config = base_config();
    config["quantization"] = json!({"bits": 4, "group_size": 128, "mode": "affine"});
    assert!(manifest_error(&config).contains("quantization"));

    let mut config = base_config();
    config["modules"][0]["dtype"] = json!("float32");
    assert!(manifest_error(&config).contains("float32"));

    let mut config = base_config();
    config["modules"] = json!([]);
    assert!(manifest_error(&config).contains("manifest"));

    // The two namespaced spellings normalize to the text model's keys.
    let mut config = base_config();
    config["modules"][0]["path"] = json!("language_model.model.layers.0.mlp.up_proj");
    let parsed = manifest_from_config(&config)
        .expect("valid manifest")
        .expect("hadamard pack");
    assert_eq!(parsed.modules[0].path, "model.layers.0.mlp.up_proj");

    // Schema 1 is the text-only layout.
    let mut config = base_config();
    config["schema_version"] = json!(1);
    config["tensor_namespace"] = json!("mlx-lm-text");
    config
        .as_object_mut()
        .expect("object")
        .remove("base_model_type");
    let parsed = manifest_from_config(&config)
        .expect("schema 1 manifest")
        .expect("hadamard pack");
    assert_eq!(parsed.schema_version, 1);

    // A schema-2 pack must be built on Qwen3.5.
    let mut config = base_config();
    config["base_model_type"] = json!("qwen2_5");
    assert!(manifest_error(&config).contains("base_model_type"));

    // GDN activations must use the grouped layout.
    let mut config = base_config();
    config["gdn_activation_layout"] = json!("interleaved");
    assert!(manifest_error(&config).contains("gdn_activation_layout"));

    // A present field of the wrong type is an error, not a fall back to the
    // accepted default.
    let mut config = base_config();
    config["gdn_activation_layout"] = json!(3);
    assert!(manifest_error(&config).contains("gdn_activation_layout"));

    let mut config = base_config();
    config["base_model_type"] = json!(true);
    assert!(manifest_error(&config).contains("base_model_type"));

    // A config that is not a Prism pack is not parsed at all, even when it
    // carries a stray schema_version.
    let mut config = base_config();
    config["model_type"] = json!("qwen3_5_text");
    assert!(
        manifest_from_config(&config)
            .expect("a non-Prism config is not a manifest error")
            .is_none()
    );
}

#[test]
fn sign_and_width_violations_are_named_errors() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (rows, width) = (2, 512);
    let prefix = "model.layers.0.mlp.up_proj";

    let weights = packed_weights(prefix, rows, width, 5, false);
    let error = load_linear_error(&single_module(prefix, 512, false), &weights, prefix);
    assert!(error.contains("Missing Hadamard sign vector"), "{error}");

    let mut weights = packed_weights(prefix, rows, width, 5, true);
    weights.insert(
        format!("{prefix}.signs"),
        from_slice_f32(&vec![0.5f32; width], &[width as i32]),
    );
    let error = load_linear_error(&single_module(prefix, 512, false), &weights, prefix);
    assert!(error.contains("only -1 and +1"), "{error}");

    let mut weights = packed_weights(prefix, rows, width, 5, true);
    weights.insert(
        format!("{prefix}.signs"),
        f16_array(&sign_vector(width, 5), &[width as i32]),
    );
    let error = load_linear_error(&single_module(prefix, 512, false), &weights, prefix);
    assert!(error.contains("float32"), "{error}");

    let mut weights = packed_weights(prefix, rows, width, 5, true);
    weights.insert(
        format!("{prefix}.signs"),
        from_slice_f32(&sign_vector(128, 5), &[128]),
    );
    let error = load_linear_error(&single_module(prefix, 512, false), &weights, prefix);
    assert!(error.contains("shape"), "{error}");

    // 512 is not divisible by 1024.
    let weights = packed_weights(prefix, rows, width, 5, true);
    let error = load_linear_error(&single_module(prefix, 1024, false), &weights, prefix);
    assert!(
        error.contains("not divisible by its rotation block"),
        "{error}"
    );

    // The manifest says embedding, but the linear loader claims it.
    let weights = packed_weights(prefix, rows, width, 5, true);
    let error = load_linear_error(&single_module(prefix, 512, true), &weights, prefix);
    assert!(error.contains("marked embedding=true"), "{error}");
}

#[test]
fn tied_head_rotates_the_lookup_and_the_projection() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (rows, width, block) = (2, 512, 512);
    let prefix = "model.embed_tokens";
    let weights = packed_weights(prefix, rows, width, 11, true);
    let table = load_embedding(&single_module(prefix, block, true), &weights, prefix)
        .expect("rotated embedding loads");

    assert!(table.is_quantized());
    assert!(table.quantized().is_some());

    let ids = from_slice_i32(&[0, 1], &[2]);
    let dense = dense_weight(&weights, prefix);
    let signs = weights.get(&format!("{prefix}.signs")).expect("signs");
    let expected_rows = take(&dense, &ids, 0);
    let expected = prism_hadamard_rotate(&expected_rows, block, signs, true);
    assert_close(
        &table.forward(&ids),
        &expected,
        1e-2,
        2e-3,
        "embedding lookup vs inverse rotation",
    );

    let x = f16_array(&small_activation(width), &[1, width as i32]);
    let rotated = astype(&prism_hadamard_rotate(&x, block, signs, false), FLOAT16);
    let expected_linear = matmul(&rotated, &transpose(&dense));
    assert_close(
        &table.as_linear(&x),
        &expected_linear,
        1e-2,
        2e-3,
        "tied head vs rotated matmul",
    );
}

#[test]
fn detection_routes_prism_packs_by_schema() {
    let dir = tempfile::tempdir().expect("temp dir");
    let write = |config: &Value| {
        std::fs::write(dir.path().join("config.json"), config.to_string())
            .expect("write config.json");
    };

    let mut schema1 = base_config();
    schema1["schema_version"] = json!(1);
    schema1["tensor_namespace"] = json!("mlx-lm-text");
    schema1
        .as_object_mut()
        .expect("object")
        .remove("base_model_type");
    write(&schema1);
    assert!(matches!(
        get_model_type(dir.path()).expect("schema 1 detection"),
        ModelType::Qwen35
    ));

    write(&base_config());
    assert!(matches!(
        get_model_type(dir.path()).expect("schema 2 detection"),
        ModelType::Qwen35VLM
    ));

    // No schema and no vision weights: the text model.
    let mut bare = base_config();
    bare.as_object_mut()
        .expect("object")
        .remove("schema_version");
    bare.as_object_mut()
        .expect("object")
        .remove("tensor_namespace");
    write(&bare);
    assert!(matches!(
        get_model_type(dir.path()).expect("schemaless detection"),
        ModelType::Qwen35
    ));
}

#[test]
fn unclaimed_manifest_paths_fail_the_scope() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (rows, width) = (2, 512);
    let loaded = "model.layers.0.mlp.up_proj";
    let unclaimed = "model.layers.1.mlp.up_proj";
    let mut weights = packed_weights(loaded, rows, width, 7, true);
    for (key, value) in packed_weights(unclaimed, rows, width, 9, true).iter() {
        weights.insert(key.clone(), mlxcel_core::copy(value));
    }
    let manifest = HadamardManifest {
        schema_version: 2,
        modules: vec![
            HadamardModule {
                path: loaded.to_string(),
                block: 512,
                embedding: false,
            },
            HadamardModule {
                path: unclaimed.to_string(),
                block: 512,
                embedding: false,
            },
        ],
    };

    let scope = stage(&manifest);
    UnifiedLinear::from_weights(&weights, loaded, GROUP_SIZE, BITS).expect("first module loads");
    let error = scope
        .finish()
        .expect_err("the unclaimed manifest path must fail the scope");
    assert!(error.contains(unclaimed), "{error}");
}

#[test]
fn dequantized_weight_applies_the_inverse_rotation() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (rows, width, block) = (2, 512, 512);
    let prefix = "model.layers.0.mlp.gate_proj";
    let weights = packed_weights(prefix, rows, width, 13, true);
    let linear = load_linear(&single_module(prefix, block, false), &weights, prefix)
        .expect("rotated linear loads");

    let signs = weights.get(&format!("{prefix}.signs")).expect("signs");
    let expected = prism_hadamard_rotate(&dense_weight(&weights, prefix), block, signs, true);
    assert_close(
        &linear.dequantized_weight(),
        &expected,
        1e-3,
        1e-3,
        "dequantized weight vs inverse rotation",
    );
}

#[test]
fn packed_linear_with_a_bias_is_rejected() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (rows, width) = (2, 512);
    let prefix = "model.layers.0.mlp.up_proj";
    let mut weights = packed_weights(prefix, rows, width, 17, true);
    weights.insert(
        format!("{prefix}.bias"),
        f16_array(&vec![0.0; rows], &[rows as i32]),
    );

    let error = load_linear_error(&single_module(prefix, 512, false), &weights, prefix);
    assert!(error.contains("bias"), "{error}");
}

#[test]
fn packed_linear_with_a_global_scale_is_rejected() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (rows, width) = (2, 512);
    let prefix = "model.layers.0.mlp.up_proj";
    let mut weights = packed_weights(prefix, rows, width, 23, true);
    // The rotated forward path does not apply the sidecar, so a claimed plane
    // that ships one must fail rather than decode unscaled.
    weights.insert(
        format!("{prefix}.global_scale"),
        from_slice_f32(&[1.0], &[1]),
    );

    let error = load_linear_error(&single_module(prefix, 512, false), &weights, prefix);
    assert!(error.contains("global_scale"), "{error}");
}

#[test]
fn hadamard_linear_refuses_runtime_lora() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (rows, width) = (2, 512);
    let prefix = "model.layers.0.mlp.up_proj";
    let weights = packed_weights(prefix, rows, width, 19, true);
    let mut linear = load_linear(&single_module(prefix, 512, false), &weights, prefix)
        .expect("rotated linear loads");

    let a = f16_array(&[1.0], &[1, 1]);
    let b = f16_array(&[1.0], &[1, 1]);
    let error = linear
        .set_lora_named("adapter", a, b, 1.0)
        .expect_err("a rotated plane must refuse a named adapter");
    assert!(error.contains("quantized"), "{error}");

    let error = linear
        .select_lora(Some("adapter"))
        .expect_err("a rotated plane must refuse adapter selection");
    assert!(error.contains("quantized"), "{error}");
}
