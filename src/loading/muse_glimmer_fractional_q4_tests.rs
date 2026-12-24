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
use crate::models::embedding_test_support::mlx_test_guard;

fn layer_types(n: usize) -> Vec<&'static str> {
    (0..n)
        .map(|i| {
            if i % 4 == 3 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect()
}

fn config_15() -> Value {
    json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "head_dim": 128,
            "num_hidden_layers": 8,
            "layer_types": layer_types(8),
        },
        "quantization_config": {
            "quant_method": "fractional_q4",
            "format": "packed",
            "bits": 4,
            "group_size": 256,
        }
    })
}

fn spec_15() -> Value {
    json!({
        "schema_version": "muse_glimmer_1_5_qat_spec_v1",
        "global_nope_layer_indices": [3, 7],
        "weights": {"format": "fractional_q4", "bits": 4, "group_size": 256},
        "activations": {
            "format": "int8",
            "granularity": "dynamic_per_token",
            "symmetry": "symmetric",
        },
        "kv_cache": {
            "format": "fractional_q4",
            "bits": 4,
            "group_size": 32,
            "layer_indices": [3, 7],
        },
    })
}

fn write_spec(spec: &Value) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(QAT_SPEC_FILE), spec.to_string()).unwrap();
    dir
}

#[test]
fn a_1_0_config_is_left_untouched() {
    let mut config = json!({
        "model_type": "muse_glimmer",
        "text_config": {"head_dim": 128},
        "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"},
    });
    let before = config.clone();
    let dir = tempfile::tempdir().unwrap();
    assert!(!declares_fractional_q4(&config));
    assert!(
        prepare_glimmer_15_config(dir.path(), &mut config)
            .unwrap()
            .is_none()
    );
    assert_eq!(config, before);
}

#[test]
fn the_1_5_release_yields_its_numerics_and_the_mlx_affine_contract() {
    let dir = write_spec(&spec_15());
    let mut config = config_15();
    assert!(declares_fractional_q4(&config));
    let numerics = prepare_glimmer_15_config(dir.path(), &mut config)
        .unwrap()
        .unwrap();
    assert_eq!(numerics, MuseNumerics::glimmer_1_5(32, false));
    assert_eq!(
        config["quantization_config"],
        json!({"group_size": 128, "bits": 4, "mode": "affine"})
    );

    let mut fp32_stream = config_15();
    fp32_stream["text_config"]["residual_fp32"] = json!(true);
    let numerics = prepare_glimmer_15_config(dir.path(), &mut fp32_stream)
        .unwrap()
        .unwrap();
    assert!(numerics.residual_fp32);
}

/// The spec comes with a downloaded checkpoint, so it is read with the limit
/// of `config.json`.
#[test]
fn a_qat_spec_past_the_config_limit_is_refused() {
    let limit = mlxcel_core::weights::MAX_CONFIG_JSON_BYTES as usize;
    let mut text = spec_15().to_string();
    text.push_str(&" ".repeat(limit + 1 - text.len()));
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(QAT_SPEC_FILE), text).unwrap();
    let err = prepare_glimmer_15_config(dir.path(), &mut config_15()).unwrap_err();
    assert!(err.to_string().contains("byte limit"), "{err}");
}

#[test]
fn a_missing_or_unsupported_qat_spec_is_refused() {
    let empty = tempfile::tempdir().unwrap();
    let err = prepare_glimmer_15_config(empty.path(), &mut config_15()).unwrap_err();
    assert!(err.to_string().contains(QAT_SPEC_FILE), "{err}");

    let mut wrong_version = spec_15();
    wrong_version["schema_version"] = json!("v2");
    let dir = write_spec(&wrong_version);
    let err = prepare_glimmer_15_config(dir.path(), &mut config_15()).unwrap_err();
    assert!(err.to_string().contains("schema_version"), "{err}");

    let mut wrong_layers = spec_15();
    wrong_layers["kv_cache"]["layer_indices"] = json!([3]);
    let dir = write_spec(&wrong_layers);
    let err = prepare_glimmer_15_config(dir.path(), &mut config_15()).unwrap_err();
    assert!(err.to_string().contains("global layers"), "{err}");

    let mut bad_group = spec_15();
    bad_group["kv_cache"]["group_size"] = json!(48);
    let dir = write_spec(&bad_group);
    assert!(prepare_glimmer_15_config(dir.path(), &mut config_15()).is_err());

    // An odd group divides head_dim but cannot split across the rotary halves.
    let mut odd_group = spec_15();
    odd_group["kv_cache"]["group_size"] = json!(1);
    let dir = write_spec(&odd_group);
    let err = prepare_glimmer_15_config(dir.path(), &mut config_15()).unwrap_err();
    assert!(err.to_string().contains("even divisor"), "{err}");

    let mut static_acts = spec_15();
    static_acts["activations"]["granularity"] = json!("static");
    let dir = write_spec(&static_acts);
    assert!(prepare_glimmer_15_config(dir.path(), &mut config_15()).is_err());

    let dir = write_spec(&spec_15());
    let mut wrong_group = config_15();
    wrong_group["quantization_config"]["group_size"] = json!(128);
    assert!(prepare_glimmer_15_config(dir.path(), &mut wrong_group).is_err());
}

fn f32_array(values: &[f32], shape: &[i32]) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    mlxcel_core::from_slice_f32(values, shape)
}

fn to_vec_f32(a: &mlxcel_core::MlxArray) -> Vec<f32> {
    let f = mlxcel_core::astype(a, FLOAT32);
    mlxcel_core::eval(&f);
    mlxcel_core::array_to_raw_bytes(&f)
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn packed_codes_convert_to_mlx_affine_that_dequantizes_to_the_release_formula() {
    let _guard = mlx_test_guard();
    let (rows, k) = (3usize, 512usize);
    let codes: Vec<u8> = (0..rows * k)
        .map(|i| ((i * 7 + i / 5) % 16) as u8)
        .collect();
    let packed: Vec<u8> = codes.chunks(2).map(|p| p[0] | (p[1] << 4)).collect();
    let groups = k / 256;
    // FP16-exact scales and fractional offsets.
    let scales: Vec<f32> = (0..rows * groups)
        .map(|i| 2f32.powi(-6) * (1.0 + i as f32 / 8.0))
        .collect();
    let offsets: Vec<f32> = (0..rows * groups)
        .map(|i| -7.5 - i as f32 * 0.125)
        .collect();

    let mut weights = WeightMap::new();
    let p = "model.language_model.layers.0.mlp.up_proj";
    weights.insert(
        format!("{p}.weight_packed"),
        mlxcel_core::from_bytes(&packed, &[rows as i32, (k / 2) as i32], UINT8),
    );
    let g = [rows as i32, groups as i32];
    weights.insert(
        format!("{p}.weight_scale"),
        mlxcel_core::astype(&f32_array(&scales, &g), FLOAT16),
    );
    weights.insert(
        format!("{p}.weight_offset"),
        mlxcel_core::astype(&f32_array(&offsets, &g), FLOAT16),
    );
    weights.insert(
        "model.language_model.norm.weight".to_string(),
        f32_array(&[1.0; 4], &[4]),
    );

    let converted = convert_fractional_q4_weights(weights).unwrap();
    assert!(converted.contains_key("model.language_model.norm.weight"));
    assert!(!converted.contains_key(&format!("{p}.weight_packed")));
    let w = &converted[&format!("{p}.weight")];
    let s = &converted[&format!("{p}.scales")];
    let b = &converted[&format!("{p}.biases")];
    assert_eq!(mlxcel_core::array_dtype(w), UINT32);
    assert_eq!(
        mlxcel_core::array_shape(w),
        vec![rows as i32, (k / 8) as i32]
    );
    assert_eq!(mlxcel_core::array_dtype(s), FLOAT32);
    assert_eq!(
        mlxcel_core::array_shape(s),
        vec![rows as i32, (k / MLX_GROUP_SIZE as usize) as i32]
    );

    // SAFETY: `b` is a live array with the same shape as `s`, borrowed for the
    // duration of the call.
    let dense =
        unsafe { mlxcel_core::dequantize(w, s, &**b as *const _, MLX_GROUP_SIZE, 4, "affine") };
    let got = to_vec_f32(&dense);
    for r in 0..rows {
        for c in 0..k {
            let gi = r * groups + c / 256;
            let want =
                (f64::from(codes[r * k + c]) + f64::from(offsets[gi])) * f64::from(scales[gi]);
            let have = f64::from(got[r * k + c]);
            assert!(
                (have - want).abs() <= want.abs() * 1e-6 + 1e-9,
                "row {r} col {c}: {have} vs {want}"
            );
        }
    }
}

#[test]
fn a_packed_module_without_its_scale_is_refused() {
    let _guard = mlx_test_guard();
    let mut weights = WeightMap::new();
    weights.insert(
        "lm_head.weight_packed".to_string(),
        mlxcel_core::from_bytes(&[0u8; 256], &[2, 128], UINT8),
    );
    let err = convert_fractional_q4_weights(weights).err().unwrap();
    assert!(err.to_string().contains("weight_scale"), "{err}");

    // Zero-width codes are refused at load, not left for the matmul.
    let mut empty = WeightMap::new();
    empty.insert(
        "lm_head.weight_packed".to_string(),
        mlxcel_core::from_bytes(&[], &[2, 0], UINT8),
    );
    empty.insert(
        "lm_head.weight_scale".to_string(),
        mlxcel_core::from_bytes(&[], &[2, 0], FLOAT16),
    );
    empty.insert(
        "lm_head.weight_offset".to_string(),
        mlxcel_core::from_bytes(&[], &[2, 0], FLOAT16),
    );
    let err = convert_fractional_q4_weights(empty).err().unwrap();
    assert!(err.to_string().contains("need scale and offset"), "{err}");

    let err = convert_fractional_q4_weights(WeightMap::new())
        .err()
        .unwrap();
    assert!(err.to_string().contains("weight_packed"), "{err}");
}
