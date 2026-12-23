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
use crate::vision::encoders::muse_glimmer_layers::{
    BiasMode, VisionLinearLayout, check_tower_linear_dims, load_tower_linear,
};
use mlxcel_core::layers::UnifiedLinear;

const ROOT: &str = MUSE_GLIMMER_VISION_TOWER_ROOT;

fn f16(values: &[f32], shape: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::astype(&mlxcel_core::from_slice_f32(values, shape), FLOAT16)
}

fn to_vec_f32(a: &MlxArray) -> Vec<f32> {
    let f = mlxcel_core::astype(a, FLOAT32);
    mlxcel_core::eval(&f);
    mlxcel_core::array_to_raw_bytes(&f)
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

/// FP16-exact per-group scales.
fn scales(count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| 2f32.powi(-7) * (1.0 + i as f32 / 16.0))
        .collect()
}

/// One INT4 affine linear (`rows x k`) as the release stores it, plus the
/// release formula's dense values `q * scale + min`.
fn int4_linear(weights: &mut WeightMap, prefix: &str, rows: usize, k: usize) -> Vec<f64> {
    let codes: Vec<u8> = (0..rows * k)
        .map(|i| ((i * 5 + i / 3) % 16) as u8)
        .collect();
    let packed: Vec<u8> = codes.chunks(2).map(|p| p[0] | (p[1] << 4)).collect();
    let groups = k / 32;
    let scale = scales(rows * groups);
    let min: Vec<f32> = (0..rows * groups)
        .map(|i| -0.0625 - i as f32 / 256.0)
        .collect();
    let g = [rows as i32, groups as i32];
    weights.insert(
        format!("{prefix}.weight_packed"),
        mlxcel_core::from_bytes(&packed, &[rows as i32, (k / 2) as i32], UINT8),
    );
    weights.insert(format!("{prefix}.weight_scale"), f16(&scale, &g));
    weights.insert(format!("{prefix}.weight_min"), f16(&min, &g));
    weights.insert(
        format!("{prefix}.bias"),
        mlxcel_core::from_slice_f32(&vec![0.0; rows], &[rows as i32]),
    );
    (0..rows * k)
        .map(|i| {
            let gi = (i / k) * groups + (i % k) / 32;
            f64::from(codes[i]) * f64::from(scale[gi]) + f64::from(min[gi])
        })
        .collect()
}

/// One INT8 symmetric linear, plus the release formula's `w * scale`.
fn int8_linear(weights: &mut WeightMap, prefix: &str, rows: usize, k: usize) -> Vec<f64> {
    // The full code range, both ends included.
    let codes: Vec<i8> = (0..rows * k)
        .map(|i| (((i * 37) % 255) as i32 - 127) as i8)
        .collect();
    let groups = k / 32;
    let scale = scales(rows * groups);
    let bytes: Vec<u8> = codes.iter().map(|&c| c as u8).collect();
    weights.insert(
        format!("{prefix}.weight"),
        mlxcel_core::from_bytes(&bytes, &[rows as i32, k as i32], INT8),
    );
    weights.insert(
        format!("{prefix}.weight_scale"),
        f16(&scale, &[rows as i32, groups as i32]),
    );
    weights.insert(
        format!("{prefix}.bias"),
        mlxcel_core::from_slice_f32(&vec![0.0; rows], &[rows as i32]),
    );
    (0..rows * k)
        .map(|i| f64::from(codes[i]) * f64::from(scale[(i / k) * groups + (i % k) / 32]))
        .collect()
}

/// A one-layer tower in the release layout; returns each linear's dense
/// values by name.
fn release_layer(weights: &mut WeightMap, rows: usize, k: usize) -> Vec<(String, Vec<f64>)> {
    let mut dense = Vec::new();
    for name in INT4_LINEARS {
        let prefix = format!("{ROOT}.layers.0.{name}");
        dense.push((prefix.clone(), int4_linear(weights, &prefix, rows, k)));
    }
    for name in INT8_LINEARS {
        let prefix = format!("{ROOT}.layers.0.{name}");
        dense.push((prefix.clone(), int8_linear(weights, &prefix, rows, k)));
    }
    dense
}

fn dequantized(converted: &WeightMap, prefix: &str, bits: i32) -> Vec<f32> {
    let w = &converted[&format!("{prefix}.weight")];
    let s = &converted[&format!("{prefix}.scales")];
    let b = &converted[&format!("{prefix}.biases")];
    // SAFETY: `b` is a live array shaped like `s`, borrowed for the call.
    let dense = unsafe { mlxcel_core::dequantize(w, s, &**b as *const _, 32, bits, "affine") };
    to_vec_f32(&dense)
}

#[test]
fn packed_vision_linears_convert_to_affine_planes_matching_the_release_formulas() {
    let _guard = mlx_test_guard();
    let (rows, k) = (4usize, 96usize);
    let mut weights = WeightMap::new();
    let dense = release_layer(&mut weights, rows, k);
    let norm = format!("{ROOT}.layers.0.norm1.weight");
    weights.insert(norm.clone(), mlxcel_core::from_slice_f32(&[1.0; 4], &[4]));

    let converted = convert_glimmer_15_vision_weights(weights, 1).unwrap();
    assert!(converted.contains_key(&norm));
    for (prefix, want) in dense {
        let int4 = !prefix.ends_with("v_proj") && !prefix.ends_with("fc2");
        let bits = if int4 { 4 } else { 8 };
        let w = &converted[&format!("{prefix}.weight")];
        assert_eq!(mlxcel_core::array_dtype(w), UINT32);
        assert_eq!(
            mlxcel_core::array_shape(w),
            vec![rows as i32, (k * bits as usize / 32) as i32]
        );
        assert_eq!(
            mlxcel_core::array_dtype(&converted[&format!("{prefix}.scales")]),
            FLOAT32
        );
        for leftover in [".weight_packed", ".weight_scale", ".weight_min"] {
            assert!(!converted.contains_key(&format!("{prefix}{leftover}")));
        }
        let got = dequantized(&converted, &prefix, bits);
        for (i, (&have, &want)) in got.iter().zip(&want).enumerate() {
            // Exact: every product and sum is representable in FP32.
            assert_eq!(f64::from(have), want, "{prefix} element {i}");
        }
        let linear = load_tower_linear(
            &converted,
            &prefix,
            BiasMode::Required,
            VisionLinearLayout::PackedAffine,
        )
        .unwrap();
        match linear {
            UnifiedLinear::Quantized { weight, bias } => {
                assert_eq!((weight.bits, weight.group_size), (bits, 32));
                assert!(bias.is_some());
            }
            _ => panic!("{prefix} must load as a quantized linear"),
        }
    }
}

fn conversion_error(weights: WeightMap, layers: usize) -> anyhow::Error {
    match convert_glimmer_15_vision_weights(weights, layers) {
        Ok(_) => panic!("the conversion must refuse this weight map"),
        Err(err) => err,
    }
}

#[test]
fn packed_vision_conversion_refuses_missing_and_stray_tensors() {
    let _guard = mlx_test_guard();
    let (rows, k) = (2usize, 64usize);

    let mut missing = WeightMap::new();
    release_layer(&mut missing, rows, k);
    missing.remove(&format!("{ROOT}.layers.0.mlp.fc1.weight_min"));
    let err = conversion_error(missing, 1);
    assert!(err.to_string().contains("weight_min"), "{err}");

    // A second block the config declares but the checkpoint lacks.
    let mut short = WeightMap::new();
    release_layer(&mut short, rows, k);
    let err = conversion_error(short, 2);
    assert!(err.to_string().contains("layers.1"), "{err}");

    let mut stray = WeightMap::new();
    release_layer(&mut stray, rows, k);
    stray.insert(
        format!("{ROOT}.layers.0.attn.extra.weight_scale"),
        f16(&[1.0, 1.0], &[2, 1]),
    );
    let err = conversion_error(stray, 1);
    assert!(err.to_string().contains("attn.extra"), "{err}");

    let mut bad_scale = WeightMap::new();
    release_layer(&mut bad_scale, rows, k);
    bad_scale.insert(
        format!("{ROOT}.layers.0.attn.v_proj.weight_scale"),
        f16(&[1.0; 4], &[2, 2, 1]),
    );
    let err = conversion_error(bad_scale, 1);
    assert!(err.to_string().contains("weight_scale"), "{err}");
}

#[test]
fn dense_tower_layout_refuses_a_packed_plane() {
    let _guard = mlx_test_guard();
    let mut weights = WeightMap::new();
    release_layer(&mut weights, 2, 64);
    let converted = convert_glimmer_15_vision_weights(weights, 1).unwrap();
    let prefix = format!("{ROOT}.layers.0.attn.q_proj");
    let err = match load_tower_linear(
        &converted,
        &prefix,
        BiasMode::Required,
        VisionLinearLayout::Dense,
    ) {
        Ok(_) => panic!("a dense tower must refuse a packed plane"),
        Err(err) => err,
    };
    assert!(err.contains("sidecar"), "{err}");
}

/// A packed plane whose shape disagrees with the config, or whose bias is not
/// `[out]`, is a load error; it would otherwise throw (an uncatchable abort)
/// in the first image forward.
#[test]
fn packed_tower_linear_shape_must_match_the_config() {
    let _guard = mlx_test_guard();
    let (rows, k) = (4usize, 96usize);
    let mut weights = WeightMap::new();
    release_layer(&mut weights, rows, k);
    let mut converted = convert_glimmer_15_vision_weights(weights, 1).unwrap();
    for name in ["attn.q_proj", "mlp.fc2"] {
        let prefix = format!("{ROOT}.layers.0.{name}");
        let linear = load_tower_linear(
            &converted,
            &prefix,
            BiasMode::Required,
            VisionLinearLayout::PackedAffine,
        )
        .unwrap();
        check_tower_linear_dims(&linear, &prefix, rows, k).unwrap();
        for (out_features, in_features) in [(rows * 2, k), (rows, k - 32), (rows, k + 32)] {
            let err = check_tower_linear_dims(&linear, &prefix, out_features, in_features)
                .expect_err("a mismatched plane must be refused");
            assert!(err.contains("the config needs"), "{err}");
        }
    }

    let prefix = format!("{ROOT}.layers.0.mlp.fc1");
    converted.insert(
        format!("{prefix}.bias"),
        mlxcel_core::from_slice_f32(&[0.0; 3], &[3]),
    );
    let linear = load_tower_linear(
        &converted,
        &prefix,
        BiasMode::Required,
        VisionLinearLayout::PackedAffine,
    )
    .unwrap();
    let err = check_tower_linear_dims(&linear, &prefix, rows, k).expect_err("short bias");
    assert!(err.contains(".bias must be"), "{err}");
}

#[test]
fn only_the_six_packed_linears_carry_tower_sidecars() {
    for key in [
        "model.vision_tower.layers.0.attn.q_proj.scales",
        "model.vision_tower.layers.49.mlp.fc2.biases",
        "model.vision_tower.layers.7.attn.v_proj.scales",
    ] {
        assert!(is_packed_tower_sidecar(key), "{key}");
    }
    for key in [
        "model.vision_tower.layers.0.norm1.scales",
        "model.vision_tower.layers.0.attn.q_proj.weight",
        "model.vision_tower.layers.x.attn.q_proj.scales",
        "model.vision_tower.layers..attn.q_proj.scales",
        "model.vision_tower.patch_embedder.patch_embedding.scales",
        "model.vision_adapter.fc1.scales",
    ] {
        assert!(!is_packed_tower_sidecar(key), "{key}");
    }
}
