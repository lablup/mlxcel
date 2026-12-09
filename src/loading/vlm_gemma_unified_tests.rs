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

//! Unit tests for the Gemma 4 Unified loader sanitize remaps.

use super::{
    PER_EXPERT_NATIVE_SCALE, normalize_gemma4_unified_key,
    resolve_and_sanitize_gemma4_unified_weights, sanitize_gemma4_unified_weights,
};
use crate::models::switch_layers::{
    NATIVE_GLOBAL_SCALE_LEAF, SwitchLinear, expect_native_nvfp4_load,
};
use mlxcel_core::dtype;
use mlxcel_core::utils::slice_axis;
use mlxcel_core::weights::WeightMap;

/// MLX affine-quantization parameters for the synthetic fused-MoE fixtures.
const Q_BITS: i32 = 4;
const Q_GROUP_SIZE: i32 = 32;

/// Build a synthetic quantized fused `gate_up_proj` triplet in the on-disk
/// layout the runtime expects: `weight`/`scales`/`biases` shaped
/// `[num_experts, 2*ffn, …]` with MLX affine grouping along the **last**
/// (input/contract) axis. The doubled output axis (`2*ffn`) is axis 1, which is
/// the axis the sanitize split must partition.
///
/// Shapes for `(num_experts=e, doubled=2*ffn, in_features)` with `bits`/`gs`:
/// * `weight`  (packed u32): `[e, 2*ffn, in_features * bits / 32]`
/// * `scales`  (f32):        `[e, 2*ffn, in_features / gs]`
/// * `biases`  (f32):        `[e, 2*ffn, in_features / gs]`
///
/// Values are deterministic but **distinct per output row** (and per expert) so
/// that a wrong-axis or group-straddling split would change the dequantized
/// result, making the equivalence gate non-vacuous.
fn make_quantized_gate_up(
    e: i32,
    doubled: i32,
    in_features: i32,
) -> (
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
) {
    let packed_cols = (in_features * Q_BITS / 32) as usize;
    let groups = (in_features / Q_GROUP_SIZE) as usize;

    let mut weight_data: Vec<u32> = Vec::with_capacity(e as usize * doubled as usize * packed_cols);
    let mut scales_data: Vec<f32> = Vec::with_capacity(e as usize * doubled as usize * groups);
    let mut biases_data: Vec<f32> = Vec::with_capacity(e as usize * doubled as usize * groups);

    for ei in 0..e as u32 {
        for r in 0..doubled as u32 {
            // Distinct packed bit pattern per (expert, output-row, column).
            for c in 0..packed_cols as u32 {
                weight_data.push(0x1234_5678u32.wrapping_add(ei * 131 + r * 17 + c));
            }
            // Distinct, non-trivial scale/bias per (expert, output-row, group).
            for g in 0..groups as u32 {
                scales_data
                    .push(0.05 + 0.01 * (ei as f32) + 0.001 * (r as f32) + 0.0003 * g as f32);
                biases_data
                    .push(-0.2 + 0.02 * (ei as f32) - 0.003 * (r as f32) + 0.0007 * g as f32);
            }
        }
    }

    let weight = mlxcel_core::from_slice_u32(&weight_data, &[e, doubled, packed_cols as i32]);
    let scales = mlxcel_core::from_slice_f32(&scales_data, &[e, doubled, groups as i32]);
    let biases = mlxcel_core::from_slice_f32(&biases_data, &[e, doubled, groups as i32]);
    (weight, scales, biases)
}

/// Affine-dequantize a quantized triplet to full precision (f32).
fn dequant(
    weight: &mlxcel_core::MlxArray,
    scales: &mlxcel_core::MlxArray,
    biases: &mlxcel_core::MlxArray,
) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    unsafe {
        mlxcel_core::dequantize(
            weight,
            scales,
            biases as *const _,
            Q_GROUP_SIZE,
            Q_BITS,
            "affine",
        )
    }
}

/// Max absolute difference between two arrays as an f32 scalar.
fn max_abs_diff(a: &mlxcel_core::MlxArray, b: &mlxcel_core::MlxArray) -> f32 {
    let diff = mlxcel_core::subtract(a, b);
    let abs = mlxcel_core::abs(&diff);
    let max = mlxcel_core::max_all(&abs);
    mlxcel_core::item_f32(&max)
}

#[test]
fn unified_key_normalization_prefixes() {
    // Bare language_model.X -> language_model.model.X.
    assert_eq!(
        normalize_gemma4_unified_key("language_model.layers.0.input_layernorm.weight"),
        "language_model.model.layers.0.input_layernorm.weight"
    );
    // Already-normalized key is left untouched.
    assert_eq!(
        normalize_gemma4_unified_key("language_model.model.norm.weight"),
        "language_model.model.norm.weight"
    );
    // model.language_model.X -> language_model.model.X.
    assert_eq!(
        normalize_gemma4_unified_key("model.language_model.norm.weight"),
        "language_model.model.norm.weight"
    );
    // Leading model. is stripped from the multimodal prefixes.
    assert_eq!(
        normalize_gemma4_unified_key("model.vision_embedder.patch_dense.weight"),
        "vision_embedder.patch_dense.weight"
    );
    assert_eq!(
        normalize_gemma4_unified_key("model.embed_vision.embedding_projection.weight"),
        "embed_vision.embedding_projection.weight"
    );
    // Already-clean multimodal keys are untouched.
    assert_eq!(
        normalize_gemma4_unified_key("vision_embedder.pos_embedding"),
        "vision_embedder.pos_embedding"
    );
}

/// A module-layout export (`r0b0tlab/gemma-4-12B-it-nvfp4` and the other
/// ModelOpt exports of this model) keeps the vision embedder's layers under
/// `embed_vision.` and the projection under `embed_vision.multimodal_embedder.`.
/// The loader reads `vision_embedder.*` and `embed_vision.embedding_projection`,
/// so such a checkpoint failed with `Weight not found:
/// vision_embedder.patch_ln1.weight`.
#[test]
fn unified_key_normalization_maps_the_module_layout_vision_keys() {
    for (key, want) in [
        (
            "model.embed_vision.patch_dense.weight",
            "vision_embedder.patch_dense.weight",
        ),
        (
            "model.embed_vision.patch_dense.bias",
            "vision_embedder.patch_dense.bias",
        ),
        (
            "model.embed_vision.patch_ln1.weight",
            "vision_embedder.patch_ln1.weight",
        ),
        (
            "model.embed_vision.patch_ln2.bias",
            "vision_embedder.patch_ln2.bias",
        ),
        (
            "model.embed_vision.pos_embedding",
            "vision_embedder.pos_embedding",
        ),
        (
            "model.embed_vision.pos_norm.weight",
            "vision_embedder.pos_norm.weight",
        ),
        (
            "model.embed_vision.multimodal_embedder.embedding_projection.weight",
            "embed_vision.embedding_projection.weight",
        ),
        // The same keys without the leading `model.`.
        (
            "embed_vision.patch_ln1.weight",
            "vision_embedder.patch_ln1.weight",
        ),
        (
            "embed_vision.multimodal_embedder.embedding_projection.weight",
            "embed_vision.embedding_projection.weight",
        ),
        // The checkpoint layout, the audio projection and a text key that
        // merely contains a layer name are left alone.
        (
            "model.embed_vision.embedding_projection.weight",
            "embed_vision.embedding_projection.weight",
        ),
        (
            "model.vision_embedder.patch_ln1.weight",
            "vision_embedder.patch_ln1.weight",
        ),
        (
            "model.embed_audio.embedding_projection.weight",
            "embed_audio.embedding_projection.weight",
        ),
        (
            "model.language_model.layers.0.pos_norm.weight",
            "language_model.model.layers.0.pos_norm.weight",
        ),
    ] {
        assert_eq!(normalize_gemma4_unified_key(key), want, "{key}");
    }
}

/// The whole map of a module-layout export comes out under the names the
/// vision embedder and the projection are loaded from, with the values intact.
#[test]
fn unified_sanitize_maps_a_module_layout_vision_embedder() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let module_layout = [
        "model.embed_vision.patch_dense.weight",
        "model.embed_vision.patch_dense.bias",
        "model.embed_vision.patch_ln1.weight",
        "model.embed_vision.patch_ln1.bias",
        "model.embed_vision.patch_ln2.weight",
        "model.embed_vision.patch_ln2.bias",
        "model.embed_vision.pos_embedding",
        "model.embed_vision.pos_norm.weight",
        "model.embed_vision.pos_norm.bias",
        "model.embed_vision.multimodal_embedder.embedding_projection.weight",
    ];
    let checkpoint_layout = [
        "vision_embedder.patch_dense.weight",
        "vision_embedder.patch_dense.bias",
        "vision_embedder.patch_ln1.weight",
        "vision_embedder.patch_ln1.bias",
        "vision_embedder.patch_ln2.weight",
        "vision_embedder.patch_ln2.bias",
        "vision_embedder.pos_embedding",
        "vision_embedder.pos_norm.weight",
        "vision_embedder.pos_norm.bias",
        "embed_vision.embedding_projection.weight",
    ];
    let mut raw = WeightMap::new();
    for (index, key) in module_layout.iter().enumerate() {
        raw.insert(
            key.to_string(),
            mlxcel_core::from_slice_f32(&[index as f32; 2], &[2]),
        );
    }
    let out = sanitize_gemma4_unified_weights(raw, false);
    assert_eq!(out.len(), checkpoint_layout.len());
    for (index, key) in checkpoint_layout.iter().enumerate() {
        let value = out.get(*key).unwrap_or_else(|| panic!("missing {key}"));
        mlxcel_core::eval(value);
        assert_eq!(
            mlxcel_core::utils::array_to_vec_f32(value),
            vec![index as f32; 2],
            "{key}"
        );
    }
}

#[test]
fn unified_sanitize_drops_rotary_and_lm_head() {
    let mut raw = WeightMap::new();
    raw.insert(
        "language_model.model.layers.0.self_attn.rotary_emb.inv_freq".to_string(),
        mlxcel_core::ones(&[8], dtype::FLOAT32),
    );
    raw.insert(
        "lm_head.weight".to_string(),
        mlxcel_core::ones(&[4, 4], dtype::FLOAT32),
    );
    raw.insert(
        "vision_embedder.pos_embedding".to_string(),
        mlxcel_core::ones(&[1120, 2, 8], dtype::FLOAT32),
    );

    let out = sanitize_gemma4_unified_weights(raw, true);
    assert!(!out.contains_key("language_model.model.layers.0.self_attn.rotary_emb.inv_freq"));
    assert!(!out.contains_key("lm_head.weight"));
    assert!(out.contains_key("vision_embedder.pos_embedding"));
}

#[test]
fn unified_sanitize_drops_audio_when_absent() {
    let mut raw = WeightMap::new();
    raw.insert(
        "embed_audio.embedding_projection.weight".to_string(),
        mlxcel_core::ones(&[4, 4], dtype::FLOAT32),
    );
    raw.insert(
        "embed_vision.embedding_projection.weight".to_string(),
        mlxcel_core::ones(&[4, 4], dtype::FLOAT32),
    );

    // has_audio = false drops embed_audio.*, keeps embed_vision.*.
    let out = sanitize_gemma4_unified_weights(raw, false);
    assert!(!out.contains_key("embed_audio.embedding_projection.weight"));
    assert!(out.contains_key("embed_vision.embedding_projection.weight"));
}

#[test]
fn unified_sanitize_splits_moe_switch_glu() {
    // Fused experts.gate_up_proj [num_experts=2, in=3, 2*ffn=8] splits into
    // gate/up [2, 4, 3] (axes swapped, doubled dim halved); down_proj renamed.
    let mut raw = WeightMap::new();
    raw.insert(
        "language_model.model.layers.0.mlp.experts.gate_up_proj".to_string(),
        mlxcel_core::ones(&[2, 3, 8], dtype::FLOAT32),
    );
    raw.insert(
        "language_model.model.layers.0.mlp.experts.down_proj".to_string(),
        mlxcel_core::ones(&[2, 4, 3], dtype::FLOAT32),
    );

    let out = sanitize_gemma4_unified_weights(raw, true);

    assert!(!out.contains_key("language_model.model.layers.0.mlp.experts.gate_up_proj"));
    let gate = out
        .get("language_model.model.layers.0.mlp.experts.switch_glu.gate_proj.weight")
        .expect("gate_proj split present");
    let up = out
        .get("language_model.model.layers.0.mlp.experts.switch_glu.up_proj.weight")
        .expect("up_proj split present");
    assert_eq!(mlxcel_core::array_shape(gate), vec![2, 4, 3]);
    assert_eq!(mlxcel_core::array_shape(up), vec![2, 4, 3]);
    assert!(
        out.contains_key("language_model.model.layers.0.mlp.experts.switch_glu.down_proj.weight"),
        "down_proj renamed under switch_glu"
    );
}

#[test]
fn unified_sanitize_moe_split_normalizes_model_prefix() {
    // A `model.`-prefixed fused expert key must land under the normalized
    // `language_model.model.…` namespace, like every other sanitized tensor —
    // the split branch runs its output keys through `normalize_gemma4_unified_key`.
    let mut raw = WeightMap::new();
    raw.insert(
        "model.language_model.layers.0.mlp.experts.gate_up_proj".to_string(),
        mlxcel_core::ones(&[2, 3, 8], dtype::FLOAT32),
    );
    raw.insert(
        "model.language_model.layers.0.mlp.experts.down_proj".to_string(),
        mlxcel_core::ones(&[2, 4, 3], dtype::FLOAT32),
    );

    let out = sanitize_gemma4_unified_weights(raw, true);

    // Split keys are normalized (no leftover raw `model.language_model.` prefix).
    assert!(
        out.contains_key("language_model.model.layers.0.mlp.experts.switch_glu.gate_proj.weight"),
        "gate_proj split present under normalized prefix"
    );
    assert!(
        out.contains_key("language_model.model.layers.0.mlp.experts.switch_glu.up_proj.weight"),
        "up_proj split present under normalized prefix"
    );
    assert!(
        out.contains_key("language_model.model.layers.0.mlp.experts.switch_glu.down_proj.weight"),
        "down_proj renamed under normalized prefix"
    );
    assert!(
        !out.keys().any(|k| k.starts_with("model.language_model.")),
        "no raw model.language_model.* prefix should survive the split"
    );
}

#[test]
fn unified_sanitize_splits_quantized_moe_switch_glu() {
    // Quantized fused triplet: gate_up_proj.{weight,scales,biases} in the
    // [num_experts=2, 2*ffn=8, in/…] on-disk layout, plus a down_proj triplet.
    // `in_features = 64` ⇒ packed weight cols = 64*4/32 = 8, groups = 64/32 = 2.
    let (gu_w, gu_s, gu_b) = make_quantized_gate_up(2, 8, 64);
    let prefix = "language_model.model.layers.0.mlp.experts";

    let mut raw = WeightMap::new();
    raw.insert(format!("{prefix}.gate_up_proj.weight"), gu_w);
    raw.insert(format!("{prefix}.gate_up_proj.scales"), gu_s);
    raw.insert(format!("{prefix}.gate_up_proj.biases"), gu_b);
    // down_proj triplet (renamed, not split): [num_experts=2, ffn=4, in_packed].
    raw.insert(
        format!("{prefix}.down_proj.weight"),
        mlxcel_core::from_slice_u32(&vec![0u32; 2 * 4 * 8], &[2, 4, 8]),
    );
    raw.insert(
        format!("{prefix}.down_proj.scales"),
        mlxcel_core::ones(&[2, 4, 2], dtype::FLOAT32),
    );
    raw.insert(
        format!("{prefix}.down_proj.biases"),
        mlxcel_core::ones(&[2, 4, 2], dtype::FLOAT32),
    );

    let out = sanitize_gemma4_unified_weights(raw, true);

    // Fused/bare keys must be gone for every component.
    for comp in [".weight", ".scales", ".biases"] {
        assert!(
            !out.contains_key(&format!("{prefix}.gate_up_proj{comp}")),
            "fused gate_up_proj{comp} should be split away"
        );
    }

    // gate/up split: weight [2,4,8], scales/biases [2,4,2] (output axis halved).
    for proj in ["gate_proj", "up_proj"] {
        let w = out
            .get(&format!("{prefix}.switch_glu.{proj}.weight"))
            .unwrap_or_else(|| panic!("{proj}.weight present"));
        let s = out
            .get(&format!("{prefix}.switch_glu.{proj}.scales"))
            .unwrap_or_else(|| panic!("{proj}.scales present"));
        let b = out
            .get(&format!("{prefix}.switch_glu.{proj}.biases"))
            .unwrap_or_else(|| panic!("{proj}.biases present"));
        assert_eq!(mlxcel_core::array_shape(w), vec![2, 4, 8], "{proj}.weight");
        assert_eq!(mlxcel_core::array_shape(s), vec![2, 4, 2], "{proj}.scales");
        assert_eq!(mlxcel_core::array_shape(b), vec![2, 4, 2], "{proj}.biases");
    }

    // down_proj triplet is renamed unchanged (no split).
    for comp in [".weight", ".scales", ".biases"] {
        assert!(
            out.contains_key(&format!("{prefix}.switch_glu.down_proj{comp}")),
            "down_proj{comp} renamed under switch_glu"
        );
        assert!(
            !out.contains_key(&format!("{prefix}.down_proj{comp}")),
            "original down_proj{comp} removed"
        );
    }
}

#[test]
fn unified_sanitize_quantized_split_dequant_equivalence() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Numerical gate: splitting the quantized fused tensor along the output axis
    // must be lossless and axis-aligned, i.e.
    //     dequantize(split(W)) == split(dequantize(W))   (along output axis 1).
    // This proves the sanitize split partitions weight/scales/biases at the same
    // half boundary with no group straddling — without needing a real
    // quantized-MoE gemma4_unified checkpoint.
    let (gu_w, gu_s, gu_b) = make_quantized_gate_up(2, 8, 64);

    // Reference: dequantize the FULL fused tensor, then split along axis 1.
    let full = dequant(&gu_w, &gu_s, &gu_b); // [2, 8, 64]
    let half = mlxcel_core::array_shape(&full)[1] / 2; // 4
    let ref_gate = slice_axis(&full, 1, 0, half); // [2, 4, 64]
    let ref_up = slice_axis(&full, 1, half, -1); // [2, 4, 64]

    // Under test: run sanitize, then dequantize each split leg.
    let prefix = "language_model.model.layers.0.mlp.experts";
    let mut raw = WeightMap::new();
    raw.insert(format!("{prefix}.gate_up_proj.weight"), gu_w);
    raw.insert(format!("{prefix}.gate_up_proj.scales"), gu_s);
    raw.insert(format!("{prefix}.gate_up_proj.biases"), gu_b);
    let out = sanitize_gemma4_unified_weights(raw, true);

    let gate = dequant(
        out.get(&format!("{prefix}.switch_glu.gate_proj.weight"))
            .unwrap(),
        out.get(&format!("{prefix}.switch_glu.gate_proj.scales"))
            .unwrap(),
        out.get(&format!("{prefix}.switch_glu.gate_proj.biases"))
            .unwrap(),
    );
    let up = dequant(
        out.get(&format!("{prefix}.switch_glu.up_proj.weight"))
            .unwrap(),
        out.get(&format!("{prefix}.switch_glu.up_proj.scales"))
            .unwrap(),
        out.get(&format!("{prefix}.switch_glu.up_proj.biases"))
            .unwrap(),
    );

    // Shapes match the reference split, and values are bit-identical (the split
    // never touches the quantized data, only selects output rows).
    assert_eq!(mlxcel_core::array_shape(&gate), vec![2, 4, 64]);
    assert_eq!(mlxcel_core::array_shape(&up), vec![2, 4, 64]);
    assert_eq!(
        max_abs_diff(&gate, &ref_gate),
        0.0,
        "dequantize(split(gate)) must equal split(dequantize)(gate)"
    );
    assert_eq!(
        max_abs_diff(&up, &ref_up),
        0.0,
        "dequantize(split(up)) must equal split(dequantize)(up)"
    );
}

/// Raw key prefix of the fused expert block in the nvfp4 fixtures below.
const NVFP4_RAW: &str = "model.language_model.layers.0.experts";
/// Where the sanitizer puts that block.
const NVFP4_SANITIZED: &str = "language_model.model.layers.0.experts";

/// A fused nvfp4 `experts.{gate_up_proj,down_proj}` export with an mlx-lm
/// per-expert `.global_scale` on each, and the `config.json` that flags (or
/// does not flag) the two paths.
fn nvfp4_fused_export(flagged: bool) -> (WeightMap, serde_json::Value) {
    const E: i32 = 2;
    let mut raw = WeightMap::new();
    for (proj, out, scales) in [
        ("gate_up_proj", 8, [1.5f32, 2.5]),
        ("down_proj", 4, [3.0, 4.0]),
    ] {
        let n = (E * out * 32) as usize;
        let dense: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();
        let packed = mlxcel_core::quantize_weights_with_mode(
            &mlxcel_core::from_slice_f32(&dense, &[E, out, 32]),
            16,
            4,
            "nvfp4",
        );
        let key = format!("{NVFP4_RAW}.{proj}");
        raw.insert(
            format!("{key}.weight"),
            mlxcel_core::quantized_weights_w(&packed),
        );
        raw.insert(
            format!("{key}.scales"),
            mlxcel_core::quantized_weights_scales(&packed),
        );
        raw.insert(
            format!("{key}.global_scale"),
            mlxcel_core::from_slice_f32(&scales, &[E]),
        );
    }
    let entry = |path: &str| {
        let mut e = serde_json::json!({"group_size": 16, "bits": 4, "mode": "nvfp4"});
        if flagged {
            e["global_scale"] = serde_json::json!(true);
        }
        (path.to_string(), e)
    };
    let mut quantization = serde_json::json!({"group_size": 16, "bits": 4, "mode": "nvfp4"});
    for proj in ["gate_up_proj", "down_proj"] {
        let (path, e) = entry(&format!("{NVFP4_RAW}.{proj}"));
        quantization[path] = e;
    }
    (raw, serde_json::json!({"quantization": quantization}))
}

/// A flagged fused export resolves on the raw keys, and the split copies the
/// `[num_experts]` scale to both halves and renames it under `down_proj`, so
/// all three `SwitchLinear` planes carry the MLX-native scale (issue #2444).
/// Before, the split matched no `.global_scale` component and orphaned the key
/// under the fused name, and nothing resolved it.
#[test]
fn unified_nvfp4_fused_experts_keep_their_native_global_scale() {
    // The per-expert NVFP4 global_scale plane is a GPU-backend feature:
    // `validate_native_global_scale` refuses the load on the CPU because MLX's
    // `gather_qmm` takes the tensor scale only on Metal, CUDA and ROCm.
    if !mlxcel_core::default_device_is_gpu() {
        return;
    }
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    assert_eq!(
        PER_EXPERT_NATIVE_SCALE,
        format!(".{NATIVE_GLOBAL_SCALE_LEAF}"),
        "the split must match the key the flag pass writes"
    );
    let (raw, config) = nvfp4_fused_export(true);
    let weights = resolve_and_sanitize_gemma4_unified_weights(raw, &config, false)
        .expect("a flagged export resolves");
    assert!(
        !weights.keys().any(|k| k.contains("gate_up_proj")),
        "no fused key may survive the split: {:?}",
        weights.keys().collect::<Vec<_>>()
    );
    for (proj, expected) in [
        ("gate_proj", [1.5f32, 2.5]),
        ("up_proj", [1.5, 2.5]),
        ("down_proj", [3.0, 4.0]),
    ] {
        let prefix = format!("{NVFP4_SANITIZED}.switch_glu.{proj}");
        // The split's output is checked on the weight map, which every
        // backend builds; only the load below needs a native NVFP4 kernel.
        let key = format!("{prefix}.{NATIVE_GLOBAL_SCALE_LEAF}");
        let stored = weights
            .get(&key)
            .unwrap_or_else(|| panic!("{proj} lost its native global scale: no {key}"));
        mlxcel_core::eval(stored);
        assert_eq!(
            mlxcel_core::utils::array_to_vec_f32(stored),
            expected.to_vec(),
            "{proj} stores its block's per-expert scale"
        );
        let Some(layer) = expect_native_nvfp4_load(
            SwitchLinear::from_weights(&weights, &prefix, 16, 4),
            &prefix,
            &format!("{proj} must load"),
        ) else {
            continue;
        };
        let SwitchLinear::Quantized {
            mode,
            native_global_scale,
            ..
        } = &layer
        else {
            panic!("{proj} must stay quantized");
        };
        assert_eq!(mode, "nvfp4", "{proj} mode");
        let scale = native_global_scale
            .as_ref()
            .unwrap_or_else(|| panic!("{proj} lost its native global scale"));
        mlxcel_core::eval(scale);
        assert_eq!(
            mlxcel_core::utils::array_to_vec_f32(scale),
            expected.to_vec(),
            "{proj} carries its block's per-expert scale"
        );
    }
}

/// Without the config flag the scale's meaning is unknown, so the load fails
/// at the split plane, naming its `switch_glu.gate_proj` prefix, rather than
/// dropping the key and serving every expert unscaled.
#[test]
fn unified_nvfp4_unflagged_global_scale_fails_at_the_switch_plane() {
    let (raw, config) = nvfp4_fused_export(false);
    let weights = resolve_and_sanitize_gemma4_unified_weights(raw, &config, false)
        .expect("an unflagged scale is refused by SwitchLinear, not by the flag pass");
    let prefix = format!("{NVFP4_SANITIZED}.switch_glu.gate_proj");
    let err = match SwitchLinear::from_weights(&weights, &prefix, 16, 4) {
        Ok(_) => panic!("an unflagged per-expert scale must not load"),
        Err(e) => e,
    };
    assert!(
        err.contains(&format!("{prefix}.global_scale")),
        "the error must name the switch_glu.gate_proj prefix: {err}"
    );
}

/// One NVFP4 linear (8 x 64, tensor scale 0.5) under `base`, in the tensor
/// names NVIDIA ModelOpt writes or the ones compressed-tensors
/// (llm-compressor) writes for the same bytes.
fn insert_nvfp4_linear(weights: &mut WeightMap, base: &str, compressed_tensors: bool) {
    let codes: Vec<u8> = (0..8 * 32).map(|i| (i * 37 + 19) as u8).collect();
    let block_scales: Vec<u8> = (0..8 * 4).map(|i| [0x20, 0x28, 0x30][i % 3]).collect();
    let codes = mlxcel_core::from_bytes(&codes, &[8, 32], dtype::UINT8);
    weights.insert(
        format!("{base}.weight_scale"),
        mlxcel_core::from_bytes(&block_scales, &[8, 4], dtype::UINT8),
    );
    if compressed_tensors {
        weights.insert(format!("{base}.weight_packed"), codes);
        weights.insert(
            format!("{base}.weight_global_scale"),
            mlxcel_core::from_slice_f32(&[2.0], &[1]),
        );
        weights.insert(
            format!("{base}.input_global_scale"),
            mlxcel_core::from_slice_f32(&[37.5], &[1]),
        );
    } else {
        weights.insert(format!("{base}.weight"), codes);
        weights.insert(
            format!("{base}.weight_scale_2"),
            mlxcel_core::from_slice_f32(&[0.5], &[1]),
        );
    }
}

/// A `gemma4_unified` checkpoint in the `transformers` key layout: one NVFP4
/// linear in the language model, a float text tensor and a float vision
/// embedder tensor.
fn nvfp4_unified_checkpoint(compressed_tensors: bool) -> WeightMap {
    let mut weights = WeightMap::new();
    insert_nvfp4_linear(
        &mut weights,
        "model.language_model.layers.0.mlp.gate_proj",
        compressed_tensors,
    );
    weights.insert(
        "model.language_model.norm.weight".to_string(),
        mlxcel_core::from_slice_f32(&[1.0; 64], &[64]),
    );
    weights.insert(
        "model.vision_embedder.patch_dense.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.25; 16], &[4, 4]),
    );
    weights
}

/// The unified loader did not repack an NVFP4 export, unlike `load_gemma4_vlm`.
/// A compressed-tensors one (`RedHatAI/gemma-4-12B-it-NVFP4`) failed with
/// `Weight not found`; a ModelOpt one reached the linear loaders as packed
/// bytes. Both are now repacked, to the same planes, under the sanitized keys.
#[test]
fn unified_nvfp4_export_is_repacked_for_both_producers() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let base = "language_model.model.layers.0.mlp.gate_proj";
    let mut planes = Vec::new();
    for compressed_tensors in [false, true] {
        let weights = resolve_and_sanitize_gemma4_unified_weights(
            nvfp4_unified_checkpoint(compressed_tensors),
            &serde_json::json!({}),
            false,
        )
        .expect("sanitize");
        for gone in [
            "weight_packed",
            "weight_global_scale",
            "input_global_scale",
            "weight_scale",
            "weight_scale_2",
        ] {
            assert!(
                !weights.contains_key(&format!("{base}.{gone}")),
                "compressed-tensors {compressed_tensors}: {gone}"
            );
        }
        assert!(weights.contains_key(&format!("{base}.scales")));
        let weight = weights.get(&format!("{base}.weight")).expect("weight");
        assert_ne!(
            mlxcel_core::array_dtype(weight),
            dtype::UINT8,
            "compressed-tensors {compressed_tensors}: the packed bytes were left as they were"
        );
        // Everything else is routed as before.
        assert!(weights.contains_key("language_model.model.norm.weight"));
        assert!(weights.contains_key("vision_embedder.patch_dense.weight"));

        let mut keys: Vec<String> = weights.keys().cloned().collect();
        keys.sort();
        let bytes: Vec<Vec<u8>> = keys
            .iter()
            .map(|key| {
                let array = weights.get(key).unwrap();
                mlxcel_core::eval(array);
                mlxcel_core::array_to_raw_bytes(array)
            })
            .collect();
        planes.push((keys, bytes));
    }
    assert_eq!(
        planes[0], planes[1],
        "the two producers write one weight format"
    );
}

/// Without a tensor scale beside it nothing is an NVFP4 triplet: a float
/// checkpoint, and a `uint8` plane with only a `weight_scale` (the FP8
/// layouts), come out exactly as the key sanitizer alone leaves them.
#[test]
fn unified_checkpoint_without_nvfp4_triplets_is_left_as_sanitized() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let build = || {
        let mut weights = WeightMap::new();
        weights.insert(
            "model.language_model.norm.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0; 64], &[64]),
        );
        weights.insert(
            "model.language_model.layers.0.mlp.gate_proj.weight".to_string(),
            mlxcel_core::from_bytes(&[7u8; 32], &[4, 8], dtype::UINT8),
        );
        weights.insert(
            "model.language_model.layers.0.mlp.gate_proj.weight_scale".to_string(),
            mlxcel_core::from_slice_f32(&[0.5; 4], &[4, 1]),
        );
        weights
    };
    let resolved =
        resolve_and_sanitize_gemma4_unified_weights(build(), &serde_json::json!({}), false)
            .expect("sanitize");
    let sanitized = sanitize_gemma4_unified_weights(build(), false);
    let mut keys: Vec<&String> = resolved.keys().collect();
    keys.sort();
    let mut expected: Vec<&String> = sanitized.keys().collect();
    expected.sort();
    assert_eq!(keys, expected);
    for key in keys {
        let (got, want) = (resolved.get(key).unwrap(), sanitized.get(key).unwrap());
        mlxcel_core::eval(got);
        mlxcel_core::eval(want);
        assert_eq!(
            mlxcel_core::array_to_raw_bytes(got),
            mlxcel_core::array_to_raw_bytes(want),
            "{key}"
        );
    }
}
