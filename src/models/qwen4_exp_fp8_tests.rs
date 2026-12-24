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

//! Vendor block FP8 on the Qwen4-Exp path (issue #3768), exercised through
//! `sanitize_weights_with`, the entry point the loader calls.

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde_json::{Value, json};

use super::super::config::{ResolvedQwen4ExpConfig, text_config_from_full};
use super::super::moe::Qwen4ExpMoeBlock;
use super::super::ple::ShardedEmbedding;
use super::super::sanitize::{SanitizeOptions, SanitizedWeights, sanitize_weights_with};
use super::*;
use crate::models::fp8_block::{SUPPORTED_FP8_BLOCK, reconstruct_block_fp8_tensor};
use crate::models::sanitize::f8_e4m3_to_f32;

const HIDDEN: usize = 256;
const ROUTED: usize = 128;
const SHARED: usize = 64;
const EXPERTS: usize = 4;
/// `ple_embed_dim / ((ngram_size - 1) * heads_per_ngram)`.
const ROW_WIDTH: usize = 32;
const SHARD_ROWS: usize = 24;
const SHARDS: usize = 2;
/// Not a power of two and not 1, so an mxfp8 scale cannot absorb it and a
/// skipped scale is visible.
const NGRAM_SCALE: f32 = 0.005_126_953;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }

    /// An E4M3 byte that is not one of the two NaN encodings.
    fn e4m3(&mut self) -> u8 {
        loop {
            let byte = (self.next() % 256) as u8;
            if byte & 0x7F != 0x7F {
                return byte;
            }
        }
    }

    fn unit(&mut self) -> f32 {
        (self.next() % 2001) as f32 / 1000.0 - 1.0
    }
}

fn full_config(fp8: bool) -> Value {
    let mut config = json!({
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": HIDDEN,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "linear_num_value_heads": 2,
            "linear_num_key_heads": 1,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4,
            "num_experts": EXPERTS,
            "num_experts_per_tok": 2,
            "shared_expert_intermediate_size": SHARED,
            "moe_intermediate_size": ROUTED,
            "rms_norm_eps": 1e-6,
            "vocab_size": 16,
            "max_position_embeddings": 64,
            "ple_embed_dim": 2 * ROW_WIDTH,
            "ngram_size": 3,
            "heads_per_ngram": 1,
            "split_ngram_parts": SHARDS,
            "eos_token_id": 1,
            "rope_parameters": {
                "type": "default",
                "mrope_section": [1, 1, 0],
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25
            }
        }
    });
    if fp8 {
        config["quantization_config"] = json!({
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "activation_scheme": "dynamic",
            "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
        });
    }
    config
}

/// The text config the loader resolves: the mxfp8 block is merged in front
/// of `text_config_from_full` exactly as `load_qwen4_exp_vlm` does it.
fn resolved(full: &Value) -> (ResolvedQwen4ExpConfig, Option<usize>) {
    let detected = detect(full).expect("FP8 detection");
    let source = text_config_source(full, detected).expect("merge");
    (
        text_config_from_full(&source).expect("config resolves"),
        detected.map(|detected| detected.block_rows),
    )
}

fn options(fp8_block: Option<usize>, skip_ngram_weight_scale: bool) -> SanitizeOptions {
    SanitizeOptions {
        fp8_block,
        skip_ngram_weight_scale,
        ..SanitizeOptions::default()
    }
}

fn sanitize(
    weights: WeightMap,
    config: &ResolvedQwen4ExpConfig,
    options: SanitizeOptions,
) -> Result<SanitizedWeights, String> {
    sanitize_weights_with(weights, config, options)
}

fn read_f32(array: &MlxArray) -> Vec<f32> {
    let array = mlxcel_core::astype(array, dtype::FLOAT32);
    mlxcel_core::eval(&array);
    mlxcel_core::array_to_raw_bytes(&array)
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("4 bytes")))
        .collect()
}

fn dense(values: &[f32], shape: &[usize]) -> UniquePtr<MlxArray> {
    let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    mlxcel_core::from_slice_f32(values, &shape)
}

fn random_dense(rng: &mut Rng, shape: &[usize], scale: f32) -> UniquePtr<MlxArray> {
    let values: Vec<f32> = (0..shape.iter().product::<usize>())
        .map(|_| rng.unit() * scale)
        .collect();
    dense(&values, shape)
}

/// One per-expert E4M3 projection with an F32 sidecar, plus the host-side
/// reconstruction `decode(byte) * scale` of what it means.
struct Fp8Projection {
    bytes: Vec<u8>,
    scales: Vec<f32>,
    expanded: Vec<f32>,
    rows: usize,
    cols: usize,
}

fn fp8_projection(rng: &mut Rng, rows: usize, cols: usize) -> Fp8Projection {
    let block = SUPPORTED_FP8_BLOCK;
    let (row_blocks, col_blocks) = (rows.div_ceil(block), cols.div_ceil(block));
    let bytes: Vec<u8> = (0..rows * cols).map(|_| rng.e4m3()).collect();
    // F32 values with mantissa bits bf16 cannot hold: a sidecar narrowed to
    // bf16 anywhere on the way would change the reconstruction.
    let scales: Vec<f32> = (0..row_blocks * col_blocks)
        .map(|_| 1.0e-4 * (1.0 + (rng.next() % 4093) as f32 / 4093.0) + 1.0e-9)
        .collect();
    let expanded = (0..rows * cols)
        .map(|i| {
            let (r, c) = (i / cols, i % cols);
            f8_e4m3_to_f32(bytes[i]) * scales[(r / block) * col_blocks + c / block]
        })
        .collect();
    Fp8Projection {
        bytes,
        scales,
        expanded,
        rows,
        cols,
    }
}

impl Fp8Projection {
    fn insert_fp8(&self, weights: &mut WeightMap, module: &str) {
        let block = SUPPORTED_FP8_BLOCK;
        weights.insert(
            format!("{module}.weight"),
            mlxcel_core::from_bytes(
                &self.bytes,
                &[self.rows as i32, self.cols as i32],
                dtype::UINT8,
            ),
        );
        weights.insert(
            format!("{module}.weight_scale_inv"),
            dense(
                &self.scales,
                &[self.rows.div_ceil(block), self.cols.div_ceil(block)],
            ),
        );
    }
}

const LAYER: &str = "model.language_model.layers.0.mlp";

/// A raw Hugging Face MoE block in both forms: block FP8 experts with F32
/// sidecars, and the same experts dequantized to dense f32. The router and
/// the shared expert are dense in both, as `modules_to_not_convert` keeps
/// them in the released checkpoint.
fn moe_checkpoint() -> (WeightMap, WeightMap) {
    let mut rng = Rng(0x3768_F8F8);
    let mut fp8 = WeightMap::new();
    let mut reference = WeightMap::new();
    for expert in 0..EXPERTS {
        for (projection, rows, cols) in [
            ("gate_proj", ROUTED, HIDDEN),
            ("up_proj", ROUTED, HIDDEN),
            ("down_proj", HIDDEN, ROUTED),
        ] {
            let module = format!("{LAYER}.experts.{expert}.{projection}");
            let weight = fp8_projection(&mut rng, rows, cols);
            weight.insert_fp8(&mut fp8, &module);
            reference.insert(
                format!("{module}.weight"),
                dense(&weight.expanded, &[rows, cols]),
            );
        }
    }
    for (name, shape) in [
        ("gate.weight", vec![EXPERTS, HIDDEN]),
        ("shared_expert.gate_proj.weight", vec![SHARED, HIDDEN]),
        ("shared_expert.up_proj.weight", vec![SHARED, HIDDEN]),
        ("shared_expert.down_proj.weight", vec![HIDDEN, SHARED]),
        ("shared_expert_gate.weight", vec![1, HIDDEN]),
    ] {
        let values = read_f32(&random_dense(&mut rng, &shape, 0.05));
        fp8.insert(format!("{LAYER}.{name}"), dense(&values, &shape));
        reference.insert(format!("{LAYER}.{name}"), dense(&values, &shape));
    }
    (fp8, reference)
}

fn max_abs(values: &[f32]) -> f32 {
    values.iter().fold(0.0, |max, v| max.max(v.abs()))
}

/// Acceptance: per-expert block-FP8 experts with F32 sidecars load through
/// the sanitizer (requantize, stack) and the MoE block built from them
/// matches the block built from the dequantized reference within mxfp8
/// tolerance. The dense router and shared expert load dense under the
/// merged `group_size: 32, bits: 8` default.
#[test]
fn block_fp8_experts_load_and_match_the_dequantized_reference() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (fp8_weights, reference_weights) = moe_checkpoint();
    let (fp8_config, block) = resolved(&full_config(true));
    let (dense_config, _) = resolved(&full_config(false));
    assert_eq!(block, Some(SUPPORTED_FP8_BLOCK));
    assert_eq!(
        fp8_config
            .quantization
            .for_module("model.layers.0.mlp.gate"),
        (32, 8)
    );

    let fp8 = sanitize(fp8_weights, &fp8_config, options(block, false))
        .unwrap_or_else(|error| panic!("FP8 sanitize: {error}"));
    let reference = sanitize(reference_weights, &dense_config, options(None, false))
        .unwrap_or_else(|error| panic!("reference sanitize: {error}"));

    let prefix = "model.layers.0.mlp";
    for projection in ["gate_proj", "up_proj", "down_proj"] {
        let weight = &fp8.text[&format!("{prefix}.switch_mlp.{projection}.weight")];
        assert_eq!(
            mlxcel_core::array_dtype(weight),
            dtype::UINT32,
            "{projection}"
        );
        assert_eq!(mlxcel_core::array_shape(weight)[0], EXPERTS as i32);
        assert!(
            fp8.text
                .contains_key(&format!("{prefix}.switch_mlp.{projection}.scales"))
        );
    }
    assert!(
        fp8.text
            .keys()
            .all(|key| !key.contains(".experts.") && !key.ends_with("weight_scale_inv")),
        "per-expert tensors and sidecars must be consumed"
    );
    for dense_module in ["gate", "shared_expert.gate_proj", "shared_expert_gate"] {
        assert!(
            !fp8.text
                .contains_key(&format!("{prefix}.{dense_module}.scales")),
            "{dense_module} must stay dense"
        );
    }

    let fp8_block = Qwen4ExpMoeBlock::from_weights(&fp8.text, &fp8_config, prefix)
        .unwrap_or_else(|error| panic!("FP8 MoE block: {error}"));
    let reference_block = Qwen4ExpMoeBlock::from_weights(&reference.text, &dense_config, prefix)
        .unwrap_or_else(|error| panic!("reference MoE block: {error}"));
    // The MTP decline key of issue #4336 reads the routed experts' width:
    // the vendor FP8 experts (requantized to mxfp8) answer 8 bits, outside
    // the measured NVFP4 layout, and dense experts none.
    assert_eq!(fp8_block.routed_expert_bits(), Some(8));
    assert_eq!(reference_block.routed_expert_bits(), None);

    let mut rng = Rng(0x00C0_FFEE);
    let x = random_dense(&mut rng, &[1, 5, HIDDEN], 1.0);
    let actual = read_f32(&fp8_block.forward(&x, false));
    let expected = read_f32(&reference_block.forward(&x, false));
    let scale = max_abs(&expected);
    assert!(scale > 0.0, "the reference block must produce a signal");
    let error = actual
        .iter()
        .zip(&expected)
        .fold(0.0f32, |max, (a, e)| max.max((a - e).abs()));
    // mxfp8 re-rounds each reconstructed value to 3 mantissa bits (at most
    // 1/16 relative); summed over 256 inputs the error stays a few percent.
    assert!(
        error <= 0.05 * scale,
        "FP8 MoE output is {error} from the dequantized reference (max {scale})"
    );
}

/// The F32 sidecar is read at full precision: the device reconstruction is
/// bit-identical to the host `decode(byte) * scale` with F32 scales whose
/// mantissas a bf16 narrowing would round.
#[test]
fn f32_block_sidecars_reconstruct_exactly() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut rng = Rng(0x0F32_0F32);
    let weight = fp8_projection(&mut rng, 160, 256);
    let mut weights = WeightMap::new();
    weight.insert_fp8(&mut weights, "w");
    let scale = &weights["w.weight_scale_inv"];
    assert_eq!(mlxcel_core::array_dtype(scale), dtype::FLOAT32);
    let restored = reconstruct_block_fp8_tensor(
        "w.weight",
        &weights["w.weight"],
        scale,
        SUPPORTED_FP8_BLOCK,
        SUPPORTED_FP8_BLOCK,
        &crate::models::fp8_block::e4m3_lookup_table(),
    )
    .expect("reconstruct");
    assert_eq!(read_f32(&restored), weight.expanded);
}

/// Block FP8 tensors in a checkpoint whose config declares no supported FP8
/// layout are refused by name, not loaded as bytes.
#[test]
fn block_fp8_without_a_declaration_is_refused_by_name() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (fp8_weights, _) = moe_checkpoint();
    let (config, _) = resolved(&full_config(false));
    let error = sanitize(fp8_weights, &config, options(None, false))
        .err()
        .expect("undeclared FP8 must be refused");
    assert!(error.contains("weight_scale_inv"), "{error}");
    assert!(error.contains("quantization_config"), "{error}");
}

/// A block-FP8 expert whose sidecar is missing cannot be stacked with its
/// requantized siblings and is refused rather than loaded as bytes.
#[test]
fn a_block_fp8_expert_without_its_sidecar_is_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (mut fp8_weights, _) = moe_checkpoint();
    fp8_weights.remove(&format!("{LAYER}.experts.2.up_proj.weight_scale_inv"));
    let (config, block) = resolved(&full_config(true));
    let error = sanitize(fp8_weights, &config, options(block, false))
        .err()
        .expect("an expert without its sidecar must be refused");
    assert!(
        error.contains("experts.2.up_proj") && error.contains("weight_scale_inv"),
        "the refusal names the expert and its missing sidecar: {error}"
    );
}

const TABLE: &str = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
const CANONICAL_TABLE: &str = "model.layers.1.ple.ple_embedding.ngram_embedding";

fn bf16_scalar(value: f32) -> UniquePtr<MlxArray> {
    let bits = (value.to_bits() >> 16) as u16;
    mlxcel_core::from_bytes_f16(&bits.to_le_bytes(), &[1], true)
}

/// E4M3 n-gram shards in the released layout (`shard_K`, no block sidecar)
/// plus one per-tensor `weight_scale`, and the decoded unscaled rows.
fn ngram_checkpoint(with_scale: bool) -> (WeightMap, Vec<f32>) {
    let mut rng = Rng(0x0001_3768);
    let mut weights = WeightMap::new();
    let mut decoded = Vec::new();
    for shard in 0..SHARDS {
        let bytes: Vec<u8> = (0..SHARD_ROWS * ROW_WIDTH).map(|_| rng.e4m3()).collect();
        decoded.extend(bytes.iter().map(|&byte| f8_e4m3_to_f32(byte)));
        weights.insert(
            format!("{TABLE}.shard_{shard}.weight"),
            mlxcel_core::from_bytes(&bytes, &[SHARD_ROWS as i32, ROW_WIDTH as i32], dtype::UINT8),
        );
    }
    if with_scale {
        weights.insert(format!("{TABLE}.weight_scale"), bf16_scalar(NGRAM_SCALE));
    }
    (weights, decoded)
}

fn table_rows(text: &WeightMap, config: &ResolvedQwen4ExpConfig, ids: &[i64]) -> Vec<f32> {
    let table = ShardedEmbedding::from_weights(
        text,
        config,
        CANONICAL_TABLE,
        (SHARDS * SHARD_ROWS) as u64,
        ROW_WIDTH,
    )
    .unwrap_or_else(|error| panic!("n-gram table: {error}"));
    read_f32(&table.lookup(ids))
}

/// Acceptance: the per-tensor n-gram `weight_scale` is applied exactly once
/// to an E4M3 table loaded through the sanitizer, and the control that
/// leaves it out ([`SKIP_NGRAM_SCALE_ENV`]) does not match.
#[test]
fn fp8_ngram_table_applies_its_weight_scale_once() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (config, block) = resolved(&full_config(true));
    let ids: Vec<i64> = vec![0, 5, 23, 24, 47, 30, 5];
    let indices: Vec<usize> = ids
        .iter()
        .flat_map(|&id| {
            let start = id as usize * ROW_WIDTH;
            start..start + ROW_WIDTH
        })
        .collect();
    let (weights, decoded) = ngram_checkpoint(true);
    let scaled: Vec<f32> = indices
        .iter()
        .map(|&index| decoded[index] * NGRAM_SCALE)
        .collect();

    let loaded = sanitize(weights, &config, options(block, false))
        .unwrap_or_else(|error| panic!("FP8 n-gram sanitize: {error}"));
    let shard = &loaded.text[&format!("{CANONICAL_TABLE}.shards.0.weight")];
    assert_eq!(
        mlxcel_core::array_dtype(shard),
        dtype::UINT32,
        "packed mxfp8"
    );
    assert!(
        !loaded
            .text
            .contains_key(&format!("{CANONICAL_TABLE}.weight_scale")),
        "the scale is consumed, so nothing can apply it a second time"
    );
    let rows = table_rows(&loaded.text, &config, &ids);
    assert_eq!(rows.len(), scaled.len());
    for (k, (actual, wanted)) in rows.iter().zip(&scaled).enumerate() {
        // The unscaled E4M3 values survive mxfp8 exactly; only the row
        // multiply rounds, at the output dtype.
        assert!(
            (actual - wanted).abs() <= wanted.abs() / 128.0 + 1e-12,
            "row value {k}: {actual} != {wanted}"
        );
    }

    // Negative control: the same checkpoint without the scale applied.
    let (weights, _) = ngram_checkpoint(true);
    let skipped = sanitize(weights, &config, options(block, true))
        .unwrap_or_else(|error| panic!("control sanitize: {error}"));
    let unscaled = table_rows(&skipped.text, &config, &ids);
    let worst = unscaled
        .iter()
        .zip(&scaled)
        .fold(0.0f32, |max, (a, e)| max.max((a - e).abs()));
    assert!(
        worst > 50.0 * max_abs(&scaled),
        "the control without weight_scale must not match the scaled table ({worst})"
    );
}

/// E4M3 rows with no per-tensor scale are refused: reading them at an
/// implied 1.0 is a different table.
#[test]
fn fp8_ngram_table_without_its_scale_is_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (config, block) = resolved(&full_config(true));
    let (weights, _) = ngram_checkpoint(false);
    let error = sanitize(weights, &config, options(block, false))
        .err()
        .expect("a scale-less FP8 table must be refused");
    assert!(error.contains("weight_scale"), "{error}");
}

/// Raw 8-bit n-gram rows in a checkpoint that declares no FP8 are refused by
/// name rather than loaded as a dense table of byte values.
#[test]
fn raw_ngram_bytes_without_an_fp8_declaration_are_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (config, _) = resolved(&full_config(false));
    let (mut weights, _) = ngram_checkpoint(true);
    weights.remove(&format!("{TABLE}.weight_scale"));
    let error = sanitize(weights, &config, options(None, false))
        .err()
        .expect("raw bytes must be refused");
    assert!(error.contains("raw 8-bit"), "{error}");
}

/// `apply_ngram_weight_scale` refuses a non-unit scale it has no float
/// tensor to put into (an mxfp8 table's byte scales), instead of dropping it.
#[test]
fn a_weight_scale_on_a_block_float_table_is_not_silently_skipped() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (weights, _) = ngram_checkpoint(false);
    let mut packed = WeightMap::new();
    for (key, raw) in weights {
        let key = super::super::sanitize::canonical_key(&key);
        let (decoded, _, _) = crate::models::fp8_block::decode_fp8_bytes_to_f32(
            &key,
            &raw,
            &crate::models::fp8_block::e4m3_lookup_table(),
        )
        .expect("decode");
        let (weight, scales) =
            crate::models::fp8_ct::quantize_reconstructed_fp8_to_mxfp8(&key, &decoded)
                .expect("mxfp8");
        let module = key.trim_end_matches(".weight").to_string();
        packed.insert(key, weight);
        packed.insert(format!("{module}.scales"), scales);
    }
    packed.insert(
        format!("{CANONICAL_TABLE}.weight_scale"),
        bf16_scalar(NGRAM_SCALE),
    );
    let error = super::super::layout::apply_ngram_weight_scale(&mut packed, false)
        .expect_err("the scale has nowhere to go");
    assert!(
        matches!(
            error,
            super::super::layout::Qwen4ExpLayoutError::WeightScaleNotApplied { .. }
        ),
        "{error}"
    );
}

#[test]
fn the_fp8_declaration_and_the_control_switch_parse() {
    assert!(declares_fp8(&full_config(true)));
    assert!(!declares_fp8(&full_config(false)));
    assert!(declares_fp8(&json!({
        "text_config": {"quantization_config": {"quant_method": "FP8"}}
    })));
    assert!(!declares_fp8(&json!({
        "quantization_config": {"quant_method": "compressed-tensors"}
    })));

    assert_eq!(skip_ngram_scale_override(None), Ok(false));
    assert_eq!(skip_ngram_scale_override(Some("0")), Ok(false));
    assert_eq!(skip_ngram_scale_override(Some(" 1 ")), Ok(true));
    let error = skip_ngram_scale_override(Some("yes")).unwrap_err();
    assert!(error.contains(SKIP_NGRAM_SCALE_ENV), "{error}");

    // A geometry the vendor route does not reconstruct stays a named error.
    let mut config = full_config(true);
    config["quantization_config"]["weight_block_size"] = json!([64, 64]);
    assert!(detect(&config).unwrap_err().contains("weight_block_size"));
    let mut config = full_config(true);
    config["quantization_config"]["fmt"] = json!("e5m2");
    assert!(detect(&config).unwrap_err().contains("e5m2"));
}

/// The vision tower keeps the original JSON: the merged block is only for
/// the text config, and an explicit `quantization` block still wins.
#[test]
fn the_mxfp8_block_is_merged_only_into_the_text_source() {
    let full = full_config(true);
    let detected = detect(&full).unwrap();
    let merged = text_config_source(&full, detected).unwrap();
    assert_eq!(merged["quantization"]["mode"], "mxfp8");
    assert!(full.get("quantization").is_none());

    let mut explicit = full_config(true);
    explicit["quantization"] = json!({"group_size": 64, "bits": 4});
    let merged = text_config_source(&explicit, detect(&explicit).unwrap()).unwrap();
    assert_eq!(merged["quantization"]["bits"], 4);
}

fn write_json(path: &std::path::Path, value: &Value) {
    std::fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}

/// `prepare-ple` would record raw E4M3 rows as the table; it refuses an FP8
/// checkpoint by name instead.
#[test]
fn prepare_ple_refuses_an_fp8_checkpoint() {
    let source = tempfile::TempDir::new().unwrap();
    write_json(&source.path().join("config.json"), &full_config(true));
    write_json(
        &source.path().join("model.safetensors.index.json"),
        &json!({"weight_map": {
            format!("{TABLE}.shard_0.weight"): "model-00001.safetensors",
        }}),
    );
    let target = tempfile::TempDir::new().unwrap();
    let error = super::super::ple_prepare::prepare_external_ple_model(
        source.path(),
        &target.path().join("view"),
        &super::super::ple_prepare::PrepareOptions::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("FP8"), "{error}");
}

/// Expert streaming reads expert bytes straight from the shards: an FP8
/// checkpoint stays resident under auto and is a named error under `=1`,
/// and the memory preflight never counts it as streaming.
#[test]
fn expert_streaming_is_off_for_an_fp8_checkpoint() {
    use super::super::stream::{EXPERT_STREAM_ENV, ExpertStream, stream_geometry};

    let dir = tempfile::TempDir::new().unwrap();
    write_json(&dir.path().join("config.json"), &full_config(true));
    assert_eq!(stream_geometry(&full_config(true)), None);
    assert!(stream_geometry(&full_config(false)).is_some());

    let _lock = crate::test_support::env_lock::env_lock();
    let previous = std::env::var_os(EXPERT_STREAM_ENV);
    // SAFETY: serialized via env_lock.
    unsafe { std::env::set_var(EXPERT_STREAM_ENV, "1") };
    let forced = ExpertStream::resolve(dir.path(), 4, EXPERTS, 2, 0);
    // SAFETY: serialized via env_lock.
    unsafe { std::env::set_var(EXPERT_STREAM_ENV, "auto") };
    let auto = ExpertStream::resolve(dir.path(), 4, EXPERTS, 2, 0);
    // SAFETY: serialized via env_lock.
    unsafe {
        match previous {
            Some(value) => std::env::set_var(EXPERT_STREAM_ENV, value),
            None => std::env::remove_var(EXPERT_STREAM_ENV),
        }
    }
    let error = forced.expect_err("=1 must be refused for FP8");
    assert!(error.contains("FP8"), "{error}");
    assert!(
        !error.contains("  "),
        "the refusal must read as one sentence: {error:?}"
    );
    assert!(auto.expect("auto must not error").is_none());
}

/// The embedded MTP head of the FP8 build keeps block-FP8 experts too: its
/// config carries the block and the mxfp8 default, and its sanitize runs the
/// same requantize-then-stack pass, or refuses the sidecars by name without
/// the declaration.
#[test]
fn the_embedded_mtp_head_requantizes_its_fp8_experts() {
    use crate::models::qwen4_exp_mtp_config::Qwen4ExpMtpConfig;
    use crate::models::qwen4_exp_mtp_drafter::Qwen4ExpMtpDraftModel;

    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let config = Qwen4ExpMtpConfig::from_target_json(&full_config(true))
        .unwrap_or_else(|error| panic!("MTP config: {error}"));
    assert_eq!(config.fp8_block, Some(SUPPORTED_FP8_BLOCK));
    assert_eq!(
        config
            .layer
            .quantization
            .for_module("layers.0.mlp.switch_mlp.gate_proj"),
        (32, 8)
    );
    let dense = Qwen4ExpMtpConfig::from_target_json(&full_config(false)).unwrap();
    assert_eq!(dense.fp8_block, None);

    let head = || {
        let mut rng = Rng(0x0000_0A7B);
        let mut weights = WeightMap::new();
        for expert in 0..EXPERTS {
            for (projection, rows, cols) in [
                ("gate_proj", ROUTED, HIDDEN),
                ("up_proj", ROUTED, HIDDEN),
                ("down_proj", HIDDEN, ROUTED),
            ] {
                fp8_projection(&mut rng, rows, cols).insert_fp8(
                    &mut weights,
                    &format!("mtp.layers.0.mlp.experts.{expert}.{projection}"),
                );
            }
        }
        weights
    };
    let mut weights = head();
    Qwen4ExpMtpDraftModel::sanitize_weights(&mut weights, EXPERTS, config.fp8_block)
        .unwrap_or_else(|error| panic!("MTP sanitize: {error}"));
    let plane = &weights["layers.0.mlp.switch_mlp.down_proj.weight"];
    assert_eq!(mlxcel_core::array_dtype(plane), dtype::UINT32);
    assert!(weights.contains_key("layers.0.mlp.switch_mlp.down_proj.scales"));
    assert!(weights.keys().all(|key| !key.ends_with("weight_scale_inv")));

    let mut weights = head();
    let error = Qwen4ExpMtpDraftModel::sanitize_weights(&mut weights, EXPERTS, None)
        .expect_err("undeclared FP8 must be refused");
    assert!(error.contains("weight_scale_inv"), "{error}");
}

/// Dense n-gram shards with a non-unit `weight_scale`, in the checkpoint's
/// raw key layout.
fn dense_ngram_checkpoint() -> (WeightMap, Vec<f32>) {
    let mut rng = Rng(0x0002_3768);
    let mut weights = WeightMap::new();
    let mut values = Vec::new();
    for shard in 0..SHARDS {
        let part: Vec<f32> = (0..SHARD_ROWS * ROW_WIDTH).map(|_| rng.unit()).collect();
        weights.insert(
            format!("{TABLE}.shard_{shard}.weight"),
            dense(&part, &[SHARD_ROWS, ROW_WIDTH]),
        );
        values.extend(part);
    }
    weights.insert(format!("{TABLE}.weight_scale"), bf16_scalar(NGRAM_SCALE));
    (weights, values)
}

/// [`SKIP_NGRAM_SCALE_ENV`] is scoped to the FP8 table: a dense table still
/// gets its `weight_scale` with the switch on.
#[test]
fn the_skip_switch_leaves_a_dense_table_scaled() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (config, _) = resolved(&full_config(false));
    let (weights, values) = dense_ngram_checkpoint();
    let loaded = sanitize(weights, &config, options(None, true))
        .unwrap_or_else(|error| panic!("dense sanitize: {error}"));
    let stored = read_f32(&loaded.text[&format!("{CANONICAL_TABLE}.shards.0.weight")]);
    for (k, (actual, raw)) in stored.iter().zip(&values).enumerate() {
        let wanted = raw * NGRAM_SCALE;
        assert!(
            (actual - wanted).abs() <= 1e-7,
            "element {k}: {actual} != {wanted}; the dense table lost its scale"
        );
    }
}

/// With `ple_storage` the switch cannot bypass the refusal of a non-unit
/// scale the external table has no place for.
#[test]
fn the_skip_switch_does_not_bypass_the_external_table_refusal() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut full = full_config(false);
    full["text_config"]["ple_storage"] = json!({"manifest": "ple.json"});
    let (config, _) = resolved(&full);
    assert!(config.ple_storage.is_some());
    let (weights, _) = dense_ngram_checkpoint();
    let error = sanitize(weights, &config, options(None, true))
        .err()
        .expect("a non-unit scale with an external table must be refused");
    assert!(error.contains("weight_scale"), "{error}");
}

/// A checkpoint tensor under the loader-reserved row-scale suffix is refused
/// rather than trusted as the n-gram row scale.
#[test]
fn a_checkpoint_row_scale_tensor_is_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for fp8 in [false, true] {
        let (config, block) = resolved(&full_config(fp8));
        let (mut weights, _) = dense_ngram_checkpoint();
        weights.insert(
            format!("{TABLE}{ROW_SCALE_SUFFIX}"),
            dense(&[4.0, 4.0], &[2]),
        );
        let error = sanitize(weights, &config, options(block, false))
            .err()
            .expect("a reserved-suffix tensor must be refused");
        assert!(error.contains(ROW_SCALE_SUFFIX), "{error}");
    }
}

/// A non-scalar row scale is a load error from the table constructor, not a
/// scalar reshape abort in MLX.
#[test]
fn a_non_scalar_row_scale_is_a_load_error() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut weights = WeightMap::new();
    weights.insert(
        format!("{CANONICAL_TABLE}{ROW_SCALE_SUFFIX}"),
        dense(&[4.0, 4.0], &[2]),
    );
    let error = ngram_row_scale(&weights, CANONICAL_TABLE).expect_err("not a scalar");
    assert!(error.contains("scalar"), "{error}");
}

/// The per-expert FP8 pass stops at the first absent expert instead of
/// probing the whole configured count, so an overstated `num_experts` costs
/// nothing before the stacking step names the missing tensor.
#[test]
fn the_expert_pass_does_not_probe_past_the_stored_experts() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut weights = WeightMap::new();
    let lut = crate::models::fp8_block::e4m3_lookup_table();
    let started = std::time::Instant::now();
    requantize_expert_projection(
        &mut weights,
        "model.layers.0.mlp",
        "gate_proj",
        1 << 40,
        SUPPORTED_FP8_BLOCK,
        &lut,
    )
    .expect("nothing to requantize");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "probed {:?}",
        started.elapsed()
    );
}
