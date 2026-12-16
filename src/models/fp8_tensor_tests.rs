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

//! Tests for the per-tensor FP8 rewrite (issue #3239).

use super::*;
use crate::models::sanitize::{f8_e4m3_to_f32, f32_to_f8_e4m3};
use mlxcel_core::MlxArray;
use mlxcel_core::layers::UnifiedLinear;
use serde_json::json;

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("mlxcel_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The declaration `mistralai/Mistral-Medium-3.5-128B` carries.
fn per_tensor_declaration() -> Value {
    json!({
        "quant_method": "fp8",
        "activation_scheme": "static",
        "weight_block_size": null,
        "dequantize": false,
        "modules_to_not_convert": ["model.vision_tower", "model.multi_modal_projector", "lm_head"]
    })
}

fn read_f32(a: &MlxArray) -> Vec<f32> {
    let f32s = mlxcel_core::astype(a, dtype::FLOAT32);
    mlxcel_core::eval(&f32s);
    let bytes = mlxcel_core::array_to_raw_bytes(&f32s);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_u8(a: &MlxArray) -> Vec<u8> {
    let bytes = mlxcel_core::view(&mlxcel_core::contiguous(a, false), dtype::UINT8);
    mlxcel_core::eval(&bytes);
    mlxcel_core::array_to_raw_bytes(&bytes)
}

fn scalar(a: &MlxArray) -> f32 {
    let f = mlxcel_core::astype(a, dtype::FLOAT32);
    mlxcel_core::eval(&f);
    mlxcel_core::item_f32(&f)
}

/// E4M3 codes whose decoded magnitudes span the format without touching the
/// two NaN encodings.
fn wide_codes(rows: i32, cols: i32) -> Vec<u8> {
    (0..rows * cols)
        .map(|i| {
            let c = (i % 254) as u8;
            if c >= 0x7F { c + 1 } else { c }
        })
        .collect()
}

/// One `[rows, cols]` E4M3 plane whose codes span the whole format, including
/// the subnormals, with a single BF16 scalar beside it.
fn per_tensor_fixture(prefix: &str, rows: i32, cols: i32, scale: f32) -> WeightMap {
    per_tensor_fixture_from_codes(prefix, rows, cols, scale, wide_codes(rows, cols))
}

fn per_tensor_fixture_from_codes(
    prefix: &str,
    rows: i32,
    cols: i32,
    scale: f32,
    codes: Vec<u8>,
) -> WeightMap {
    let mut weights = WeightMap::new();
    weights.insert(
        format!("{prefix}.weight"),
        mlxcel_core::from_bytes(&codes, &[rows, cols], dtype::UINT8),
    );
    weights.insert(
        format!("{prefix}.weight_scale_inv"),
        mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(&[scale], &[1]),
            dtype::BFLOAT16,
        ),
    );
    weights.insert(
        format!("{prefix}.activation_scale"),
        mlxcel_core::astype(&mlxcel_core::from_slice_f32(&[3.0], &[1]), dtype::BFLOAT16),
    );
    weights
}

/// Codes from one narrow E4M3 bin, the shape a real quantized plane has.
///
/// The published checkpoint's per-tensor scale maps its weights into a narrow
/// band of codes; a fixture spanning the whole format instead makes a
/// subnormal and a near-saturating value share a group, and then the f16
/// accumulation of the comparison dominates the difference this test is
/// looking for.
fn banded_codes(rows: i32, cols: i32, first: u8, last: u8) -> Vec<u8> {
    let span = (last - first) as u32 + 1;
    (0..rows * cols)
        .map(|i| first + (i as u32 % span) as u8)
        .collect()
}

/// The scale split is what makes the rewrite exact: the power of two moves
/// into the E8M0 byte and the residual in `[1, 2)` multiplies the output.
#[test]
fn scale_splits_into_exponent_and_residual() {
    let (exponent, residual) = split_scale(1.35e-4).expect("a positive finite scale");
    assert_eq!(
        E8M0_ONE + exponent,
        114,
        "1.35e-4 is 2^-13, so the E8M0 byte is 127 - 13"
    );
    assert_eq!(exponent, -13);
    assert!(
        (residual - 1.35e-4 * 8192.0).abs() < 1e-5,
        "residual {residual} should be 1.35e-4 * 2^13 = 1.106"
    );
    assert!((1.0..2.0).contains(&residual), "residual {residual}");

    // The higher end of the range the checkpoint samples.
    let (exponent, residual) = split_scale(4.8e-4).expect("a positive finite scale");
    assert_eq!(E8M0_ONE + exponent, 115);
    assert!((1.0..2.0).contains(&residual), "residual {residual}");

    // An exact power of two leaves no residual to apply.
    let (exponent, residual) = split_scale(0.25).expect("a positive finite scale");
    assert_eq!(exponent, -2);
    assert_eq!(residual, 1.0);

    // Nothing E8M0 can carry.
    assert!(split_scale(0.0).is_none());
    assert!(split_scale(-1.0).is_none());
    assert!(split_scale(f32::NAN).is_none());
    assert!(split_scale(f32::INFINITY).is_none());
}

/// The rewrite must not re-encode the E4M3 plane. The decoded weight is
/// `decode(byte) * 2^exponent * residual`, which is the checkpoint's own
/// `decode(byte) * scale` up to the f32 rounding of the residual.
#[test]
fn rewrite_keeps_every_e4m3_byte_and_sets_one_group_byte_per_32_values() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (rows, cols) = (6i32, 64i32);
    let scale = 1.35e-4f32;
    let prefix = "model.layers.0.self_attn.q_proj";
    let mut weights = per_tensor_fixture(prefix, rows, cols, scale);
    let codes = read_u8(weights[&format!("{prefix}.weight")].as_ref().unwrap());

    assert_eq!(
        rewrite_per_tensor_fp8(&mut weights).expect("rewrite"),
        1,
        "one sidecar was rewritten"
    );

    let packed = weights[&format!("{prefix}.weight")].as_ref().unwrap();
    assert_eq!(mlxcel_core::array_dtype(packed), dtype::UINT32);
    assert_eq!(mlxcel_core::array_shape(packed), vec![rows, cols / 4]);
    assert_eq!(read_u8(packed), codes, "no weight byte may change");

    let scales = weights[&format!("{prefix}.scales")].as_ref().unwrap();
    assert_eq!(mlxcel_core::array_dtype(scales), dtype::UINT8);
    assert_eq!(mlxcel_core::array_shape(scales), vec![rows, cols / 32]);
    assert!(
        read_u8(scales).iter().all(|&b| b == 114),
        "every group carries 127 - 13"
    );

    let global = weights[&format!("{prefix}.global_scale")].as_ref().unwrap();
    assert_eq!(mlxcel_core::array_dtype(global), dtype::FLOAT32);
    assert_eq!(mlxcel_core::array_shape(global), vec![1]);
    let residual = scalar(global);
    assert!((1.0..2.0).contains(&residual), "residual {residual}");

    assert!(!weights.contains_key(&format!("{prefix}.weight_scale_inv")));
    assert!(!weights.contains_key(&format!("{prefix}.activation_scale")));
}

/// The end of the chain: a `UnifiedLinear` built from the rewritten planes
/// reproduces `x @ (dequant(w) * s)^T`, and the unit-scale convention the
/// upstream reference uses overflows the same matmul instead.
#[test]
fn per_tensor_fp8_matches_dense_reference() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (rows, cols) = (64i32, 64i32);
    let scale = 1.35e-4f32;
    let prefix = "model.layers.0.mlp.up_proj";
    // The codes a per-tensor scale of 1.35e-4 produces on a real plane: the
    // tensor's amax maps near the top of E4M3 (code 0x7E is 448), so the
    // decoded weights run from about 1.35e-4 upward rather than sitting on
    // f16's subnormal boundary.
    let mut weights = per_tensor_fixture_from_codes(
        prefix,
        rows,
        cols,
        scale,
        banded_codes(rows, cols, 0x38, 0x7E),
    );
    let codes = read_u8(weights[&format!("{prefix}.weight")].as_ref().unwrap());
    // The reference must read the scale the checkpoint actually ships: the
    // sidecar is bf16, so it holds 1.3542175e-4 where the f32 literal is
    // 1.35e-4. Comparing a bf16 scale against the literal leaves a 0.4%
    // offset that has nothing to do with the rewrite, and that offset is the
    // size of the tolerance this test would otherwise need.
    let scale = scalar(&weights[&format!("{prefix}.weight_scale_inv")]);
    rewrite_per_tensor_fp8(&mut weights).expect("rewrite");

    let dense: Vec<f32> = codes
        .iter()
        .map(|&byte| f8_e4m3_to_f32(byte) * scale)
        .collect();
    let reference = mlxcel_core::from_slice_f32(&dense, &[rows, cols]);

    // f32 activations: the comparison must measure the weight layout rather
    // than the activation dtype's accumulation error. Under f16 the same
    // comparison sits at about 8e-4, which is the f16 rounding of a
    // 64-element dot product and would mask a real rewrite defect.
    let x: Vec<f32> = (0..cols).map(|i| 0.5 + (i as f32) * 0.25).collect();
    let x = mlxcel_core::from_slice_f32(&x, &[1, cols]);

    let linear = UnifiedLinear::from_weights(&weights, prefix, MXFP8_GROUP_SIZE, MXFP8_BITS)
        .expect("an mxfp8 linear loads from the rewritten planes");
    assert_eq!(
        linear.quantized_weight().expect("quantized").mode,
        MXFP8_MODE
    );
    let actual = {
        let y = linear.forward(&x);
        mlxcel_core::eval(&y);
        read_f32(&y)
    };
    let expected = {
        let y = mlxcel_core::matmul(&x, &mlxcel_core::transpose(&reference));
        mlxcel_core::eval(&y);
        read_f32(&y)
    };
    assert!(
        actual.iter().all(|v| v.is_finite()),
        "the mxfp8 output must not overflow: {actual:?}"
    );
    for (index, (got, want)) in actual.iter().zip(&expected).enumerate() {
        let relative = if *want == 0.0 {
            got.abs()
        } else {
            (got - want).abs() / want.abs()
        };
        assert!(
            relative < 1e-3,
            "element {index}: mxfp8 gave {got}, dense reference {want} (relative {relative})"
        );
    }
    // The rewrite is exact, so the agreement is far tighter than the
    // tolerance: on this fixture the only error left is the residual's f32
    // rounding.
    assert!(
        actual
            .iter()
            .zip(&expected)
            .all(|(got, want)| (got - want).abs() <= 1e-5 * want.abs().max(1.0)),
        "the rewrite should be exact: {actual:?} against {expected:?}"
    );

    // The same planes at f16, the dtype Apple Silicon runs, stay inside the
    // stated tolerance and never overflow.
    let x16 = mlxcel_core::astype(&x, dtype::FLOAT16);
    let actual16 = {
        let y = linear.forward(&x16);
        mlxcel_core::eval(&y);
        read_f32(&y)
    };
    assert!(
        actual16.iter().all(|v| v.is_finite()),
        "the f16 arm must not overflow: {actual16:?}"
    );
    for (index, (got, want)) in actual16.iter().zip(&expected).enumerate() {
        let relative = (got - want).abs() / want.abs().max(f32::MIN_POSITIVE);
        assert!(
            relative < 1e-3,
            "f16 element {index}: {got} against {want} (relative {relative})"
        );
    }

    // Discrimination: the same bytes with a unit group scale (upstream's
    // convention) are 1 / scale times too large, which f16 cannot hold. The
    // plane is rebuilt from the original E4M3 codes so it stays uint8: viewing
    // a packed uint32 plane back to uint8 keeps the `[rows, cols / 4]` shape
    // and MLX refuses it by name.
    let mut unit = WeightMap::new();
    unit.insert(
        format!("{prefix}.weight"),
        mlxcel_core::view(
            &mlxcel_core::from_bytes(&codes, &[rows, cols], dtype::UINT8),
            dtype::UINT32,
        ),
    );
    unit.insert(
        format!("{prefix}.scales"),
        mlxcel_core::from_bytes(
            &vec![E8M0_ONE as u8; (rows * cols / 32) as usize],
            &[rows, cols / 32],
            dtype::UINT8,
        ),
    );
    let unit_linear = UnifiedLinear::from_weights(&unit, prefix, MXFP8_GROUP_SIZE, MXFP8_BITS)
        .expect("a unit-scale mxfp8 linear loads");
    let overflowed = {
        let y = unit_linear.forward(&x16);
        mlxcel_core::eval(&y);
        read_f32(&y)
    };
    assert!(
        overflowed.iter().any(|v| !v.is_finite()),
        "a unit group scale must overflow f16 on the same input, got {overflowed:?}"
    );
}

/// Detection accepts the released declaration and both spellings of its
/// absence, and rejects a block geometry it must not touch.
#[test]
fn per_tensor_fp8_declaration_is_detected() {
    assert!(per_tensor_fp8_declared(
        &json!({"quantization_config": per_tensor_declaration()})
    ));
    // `weight_block_size` absent entirely.
    let mut absent = per_tensor_declaration();
    absent.as_object_mut().unwrap().remove("weight_block_size");
    assert!(per_tensor_fp8_declared(
        &json!({"quantization_config": absent})
    ));
    // Nested in text_config, and the method is case-insensitive.
    assert!(per_tensor_fp8_declared(&json!({
        "text_config": {"quantization_config": {
            "quant_method": "FP8", "weight_block_size": null
        }}
    })));
    // A block geometry belongs to `fp8_block`.
    assert!(!per_tensor_fp8_declared(&json!({
        "quantization_config": {
            "quant_method": "fp8", "weight_block_size": [128, 128]
        }
    })));
    // Other formats and other methods are not this layout.
    assert!(!per_tensor_fp8_declared(&json!({
        "quantization_config": {"quant_method": "fp8", "fmt": "e5m2"}
    })));
    assert!(!per_tensor_fp8_declared(&json!({
        "quantization_config": {"quant_method": "mxfp8", "weight_block_size": null}
    })));
    assert!(!per_tensor_fp8_declared(
        &json!({"model_type": "ministral3"})
    ));
}

/// A checkpoint that declares no per-tensor FP8 is left exactly as loaded.
#[test]
fn rewrite_is_identity_without_sidecars() {
    let mut weights = WeightMap::new();
    weights.insert(
        "model.norm.weight".into(),
        mlxcel_core::ones(&[8], dtype::BFLOAT16),
    );
    assert_eq!(rewrite_per_tensor_fp8(&mut weights).expect("no-op"), 0);
    assert_eq!(
        mlxcel_core::array_dtype(&weights["model.norm.weight"]),
        dtype::BFLOAT16
    );
    assert!(!weights.contains_key("model.norm.scales"));
}

/// Refusals name the key: a corrupt pairing must fail the load rather than
/// silently mis-scale a projection.
#[test]
fn rewrite_rejects_unusable_pairings_by_name() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // No weight beside the scale.
    let mut orphan = per_tensor_fixture("model.layers.0.mlp.gate_proj", 4, 32, 1e-3);
    orphan.remove("model.layers.0.mlp.gate_proj.weight");
    let error = rewrite_per_tensor_fp8(&mut orphan).unwrap_err();
    assert!(error.contains("no matching"), "unhelpful error: {error}");

    // A width the mxfp8 group cannot tile.
    let mut odd = per_tensor_fixture("model.layers.0.mlp.down_proj", 4, 48, 1e-3);
    let error = rewrite_per_tensor_fp8(&mut odd).unwrap_err();
    assert!(
        error.contains("48") && error.contains("group size"),
        "unhelpful error: {error}"
    );

    // A block-shaped sidecar is the other route's input.
    let mut blocky = per_tensor_fixture("model.layers.0.self_attn.o_proj", 8, 64, 1e-3);
    blocky.insert(
        "model.layers.0.self_attn.o_proj.weight_scale_inv".into(),
        mlxcel_core::zeros(&[2, 2], dtype::FLOAT32),
    );
    let error = rewrite_per_tensor_fp8(&mut blocky).unwrap_err();
    assert!(
        error.contains("weight_scale_inv") && error.contains("block layout"),
        "unhelpful error: {error}"
    );

    // A zero scale has no E8M0 encoding.
    let mut zero = per_tensor_fixture("model.layers.0.self_attn.k_proj", 4, 32, 1e-3);
    zero.insert(
        "model.layers.0.self_attn.k_proj.weight_scale_inv".into(),
        mlxcel_core::from_slice_f32(&[0.0], &[1]),
    );
    let error = rewrite_per_tensor_fp8(&mut zero).unwrap_err();
    assert!(
        error.contains("positive finite") && error.contains("reads as 0e0"),
        "unhelpful error: {error}"
    );
    assert!(error.contains("bytes 0..=254"), "unhelpful error: {error}");

    // A pre-decoded float plane has lost the byte-to-scale pairing.
    let mut decoded = per_tensor_fixture("model.layers.0.self_attn.v_proj", 4, 32, 1e-3);
    decoded.insert(
        "model.layers.0.self_attn.v_proj.weight".into(),
        mlxcel_core::zeros(&[4, 32], dtype::FLOAT16),
    );
    let error = rewrite_per_tensor_fp8(&mut decoded).unwrap_err();
    assert!(error.contains("uint8"), "unhelpful error: {error}");
}

/// Tensors beside the FP8 planes (norms, embeddings, `lm_head`, the vision
/// tower) have no sidecar and stay dense, so `UnifiedLinear` keeps them on the
/// regular path.
#[test]
fn rewrite_leaves_unpaired_tensors_dense() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut weights = per_tensor_fixture("model.layers.0.self_attn.q_proj", 4, 32, 1.35e-4);
    weights.insert(
        "model.embed_tokens.weight".into(),
        mlxcel_core::ones(&[8, 32], dtype::FLOAT16),
    );
    weights.insert(
        "lm_head.weight".into(),
        mlxcel_core::ones(&[8, 32], dtype::BFLOAT16),
    );
    assert_eq!(rewrite_per_tensor_fp8(&mut weights).expect("rewrite"), 1);
    for key in ["model.embed_tokens.weight", "lm_head.weight"] {
        assert!(weights.contains_key(key), "{key} disappeared");
        assert!(!weights.contains_key(&format!("{key}_scale_inv")));
    }
    assert_eq!(
        mlxcel_core::array_shape(&weights["lm_head.weight"]),
        vec![8, 32]
    );
    assert!(!weights.contains_key("lm_head.scales"));
}

/// The sidecar predicate is the bf16-to-f16 exemption: a 1.0e-6 scale read
/// through f16 is a subnormal, and the conversion would move it by more than
/// the 1% its own value carries.
#[test]
fn per_tensor_fp8_sidecar_survives_an_f16_cast_only_unconverted() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let bf16 = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&[1.0e-6], &[1]),
        dtype::BFLOAT16,
    );
    let as_f16 = mlxcel_core::astype(&bf16, dtype::FLOAT16);
    let through_f16 = scalar(&as_f16);
    let kept = scalar(&bf16);
    assert!(
        ((through_f16 - kept) / kept).abs() > 0.01,
        "the f16 path is supposed to be off by more than 1%: {through_f16} against {kept}"
    );

    assert!(is_per_tensor_fp8_sidecar(
        "model.layers.0.self_attn.q_proj.weight_scale_inv"
    ));
    assert!(is_per_tensor_fp8_sidecar(
        "model.layers.0.self_attn.q_proj.activation_scale"
    ));
    assert!(!is_per_tensor_fp8_sidecar(
        "model.layers.0.self_attn.q_proj.weight"
    ));
    assert!(!is_per_tensor_fp8_sidecar("model.norm.weight"));
}

/// The rewrite is driven by the tensors, and the model config it inserts is
/// what `UnifiedLinear` reads the planes with.
#[test]
fn merge_per_tensor_fp8_quantization_inserts_mxfp8_and_respects_a_declared_block() {
    let mut config = json!({
        "model_type": "mistral3",
        "quantization_config": per_tensor_declaration(),
    });
    assert!(merge_per_tensor_fp8_quantization(&mut config).expect("merge"));
    assert_eq!(
        config["quantization"],
        json!({"group_size": 32, "bits": 8, "mode": "mxfp8"})
    );

    // An explicit block already present wins.
    let mut pre = json!({
        "quantization_config": per_tensor_declaration(),
        "quantization": {"group_size": 64, "bits": 4},
    });
    assert!(!merge_per_tensor_fp8_quantization(&mut pre).expect("merge"));
    assert_eq!(pre["quantization"], json!({"group_size": 64, "bits": 4}));

    // No declaration, no insert.
    let mut dense = json!({"model_type": "mistral3"});
    assert!(!merge_per_tensor_fp8_quantization(&mut dense).expect("merge"));
    assert!(dense.get("quantization").is_none());
}

/// The E4M3 encoder is the table's inverse on every finite code, so a
/// synthetic fixture built from decoded values is a faithful stand-in for the
/// checkpoint's bytes.
#[test]
fn e4m3_table_round_trips_the_codes_the_fixture_uses() {
    for byte in 0..=u8::MAX {
        let value = f8_e4m3_to_f32(byte);
        if value.is_nan() {
            continue;
        }
        assert_eq!(f32_to_f8_e4m3(value), byte, "code {byte:#04x}");
    }
    let _ = temp_dir("fp8_tensor");
}

/// The split is exact at the edges a `log2`-based split gets wrong: every
/// exact power of two across the f32 exponent range (residual exactly 1), the
/// value one ulp below each power (residual just under 2, never 2), and f32
/// subnormals, which are normalized from their leading bit.
#[test]
fn scale_split_is_exact_at_powers_of_two_and_subnormals() {
    for exponent in -126..=127 {
        let power = 2f32.powi(exponent);
        assert_eq!(split_scale(power), Some((exponent, 1.0)), "2^{exponent}");

        let below = f32::from_bits(power.to_bits() - 1);
        let (e, residual) = split_scale(below).expect("positive finite");
        assert!(
            (1.0..2.0).contains(&residual),
            "2^{exponent} - ulp: {residual}"
        );
        assert_eq!(2f32.powi(e) * residual, below, "2^{exponent} - ulp");
    }
    // f32 subnormals: 2^-149 is the smallest, 2^-127 the largest power.
    assert_eq!(split_scale(f32::from_bits(1)), Some((-149, 1.0)));
    assert_eq!(split_scale(2f32.powi(-127)), Some((-127, 1.0)));
    let (e, residual) = split_scale(f32::from_bits(0x0050_0000)).expect("subnormal");
    assert_eq!((e, residual), (-127, 1.25));
    // The largest finite scale.
    let (e, residual) = split_scale(f32::MAX).expect("finite");
    assert_eq!(e, 127);
    assert!((1.0..2.0).contains(&residual));
}

/// The E8M0 byte must stay in 0..=254 (255 is NaN). The rewrite refuses a
/// scale outside that range by name rather than clamping it, since a clamped
/// exponent would silently mis-scale the tensor by a power of two.
#[test]
fn rewrite_honours_the_e8m0_range() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prefix = "model.layers.0.self_attn.q_proj";
    let byte_for = |scale: f32| -> Result<u8, String> {
        let mut weights = per_tensor_fixture(prefix, 2, 32, 1.0);
        weights.insert(
            format!("{prefix}.weight_scale_inv"),
            mlxcel_core::from_slice_f32(&[scale], &[]),
        );
        rewrite_per_tensor_fp8(&mut weights)?;
        Ok(read_u8(&weights[&format!("{prefix}.scales")])[0])
    };
    // The top of the range: 2^127 is byte 254, still finite.
    assert_eq!(byte_for(2f32.powi(127) * 1.5), Ok(254));
    // The bottom of the f32 normal range and the deepest representable byte.
    assert_eq!(byte_for(f32::MIN_POSITIVE), Ok(1));
    assert_eq!(byte_for(2f32.powi(-127)), Ok(0));
    // Below byte 0 there is no encoding.
    // Build 2^-130 exactly: powi can overflow the positive power before
    // taking its reciprocal, testing zero instead in unoptimized builds.
    let below_range = f32::from_bits(1 << 19); // 2^19 * 2^-149
    let error = byte_for(below_range).unwrap_err();
    assert!(
        error.contains(prefix) && error.contains("E8M0 range"),
        "unhelpful error: {error}"
    );
}

/// Malformed planes are refused by name: a weight that is not a 2-D
/// `[out, in]` plane, an empty plane, and a raw E4M3 weight whose scale is
/// missing (which would otherwise load as a dense `uint8` matrix and produce
/// wrong numbers without an error).
#[test]
fn rewrite_refuses_malformed_planes_and_missing_scales() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prefix = "model.layers.0.mlp.gate_proj";
    for shape in [vec![64], vec![2, 2, 32], vec![0, 32]] {
        let mut weights = per_tensor_fixture(prefix, 2, 32, 1e-3);
        let elements = shape.iter().product::<i32>() as usize;
        weights.insert(
            format!("{prefix}.weight"),
            mlxcel_core::from_bytes(&vec![0x38u8; elements], &shape, dtype::UINT8),
        );
        let error = rewrite_per_tensor_fp8(&mut weights).unwrap_err();
        assert!(
            error.contains(&format!("{prefix}.weight")),
            "shape {shape:?}: unhelpful error: {error}"
        );
    }

    // One plane rewritten, a second plane's scale missing.
    let mut weights = per_tensor_fixture(prefix, 2, 32, 1e-3);
    weights.insert(
        "model.layers.0.mlp.up_proj.weight".into(),
        mlxcel_core::from_bytes(&[0x38u8; 64], &[2, 32], dtype::UINT8),
    );
    let error = rewrite_per_tensor_fp8(&mut weights).unwrap_err();
    assert!(
        error.contains("model.layers.0.mlp.up_proj.weight") && error.contains("weight_scale_inv"),
        "unhelpful error: {error}"
    );

    // No sidecar at all in the map: the raw plane is still refused.
    let mut lone = WeightMap::new();
    lone.insert(
        "model.layers.0.mlp.down_proj.weight".into(),
        mlxcel_core::from_bytes(&[0x38u8; 64], &[2, 32], dtype::UINT8),
    );
    assert!(rewrite_per_tensor_fp8(&mut lone).is_err());
}
