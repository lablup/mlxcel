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

//! ModelOpt NVFP4 on the Qwen4-Exp path (issue #4163): the declaration
//! check, the expert route through `sanitize_weights_with` (the entry point
//! the loader calls) into the MoE block, and the guards on the paths that
//! read checkpoint bytes directly.

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde_json::{Value, json};

use super::super::config::{ResolvedQwen4ExpConfig, text_config_from_full};
use super::super::moe::Qwen4ExpMoeBlock;
use super::super::sanitize::{SanitizeOptions, sanitize_weights_with};
use super::*;
use crate::models::sanitize::f8_e4m3_to_f32;
use crate::test_support::env_lock::ScopedEnv;

const HIDDEN: usize = 256;
const ROUTED: usize = 128;
const SHARED: usize = 64;
const EXPERTS: usize = 4;
const LAYER: &str = "model.language_model.layers.0.mlp";
const TABLE: &str = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
/// The switches that pick the NVFP4 repack route. Tests that run the repack
/// clear them, so an exported value cannot change the route they check.
const NVFP4_ROUTE_ENV: [&str; 2] = ["MLXCEL_NVFP4_DENSE_REPACK", "MLXCEL_NVFP4_NATIVE_REPACK"];

/// The released pack's declaration, at the test model's size: one NVFP4
/// `experts` entry per layer and the FP8 n-gram table.
fn quantization_config(layers: usize) -> Value {
    let mut quantized = serde_json::Map::new();
    for layer in 0..layers {
        quantized.insert(
            format!("model.language_model.layers.{layer}.mlp.experts"),
            json!({"quant_algo": "NVFP4", "group_size": 16}),
        );
    }
    quantized.insert(TABLE.to_string(), json!({"quant_algo": "FP8"}));
    json!({
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "producer": {"name": "modelopt", "version": "0.0.0"},
        "quantized_layers": quantized,
        "ignore": [
            "lm_head",
            "model.language_model.embed_tokens",
            "model.language_model.layers.0.mlp.gate",
            "model.language_model.layers.0.self_attn*",
            "model.visual*",
            "mtp*"
        ],
    })
}

fn full_config(quantization_config: Option<Value>) -> Value {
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
            "ple_embed_dim": 64,
            "ngram_size": 3,
            "heads_per_ngram": 1,
            "split_ngram_parts": 2,
            "eos_token_id": 1,
            "rope_parameters": {
                "type": "default",
                "mrope_section": [1, 1, 0],
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25
            }
        }
    });
    if let Some(quantization_config) = quantization_config {
        config["quantization_config"] = quantization_config;
    }
    config
}

/// The text config the loader resolves for `full`, with the plan it found.
fn resolved(full: &Value) -> (ResolvedQwen4ExpConfig, Option<ModelOptPlan>) {
    let plan = detect(full).expect("ModelOpt detection");
    let config = match plan {
        Some(plan) => text_config_from_full(&text_config_source(full, plan).expect("merge")),
        None => text_config_from_full(full),
    };
    (config.expect("config resolves"), plan)
}

fn options(modelopt: Option<ModelOptPlan>) -> SanitizeOptions {
    SanitizeOptions {
        modelopt,
        ..SanitizeOptions::default()
    }
}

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

    fn unit(&mut self) -> f32 {
        (self.next() % 2001) as f32 / 1000.0 - 1.0
    }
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

fn bytes(values: &[u8], shape: &[usize]) -> UniquePtr<MlxArray> {
    let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    mlxcel_core::from_bytes(values, &shape, dtype::UINT8)
}

/// E2M1: sign, two exponent bits, one mantissa bit.
fn e2m1(nibble: u8) -> f32 {
    let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(nibble & 7)];
    if nibble & 8 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// One ModelOpt NVFP4 projection as the checkpoint stores it, plus the host
/// dequantization `e2m1(code) * e4m3(block scale) * weight_scale_2` of it.
struct Triplet {
    codes: Vec<u8>,
    scales: Vec<u8>,
    scale2: f32,
    rows: usize,
    cols: usize,
}

impl Triplet {
    fn random(rng: &mut Rng, rows: usize, cols: usize, scale2: f32) -> Self {
        // Positive E4M3 scales between 0.25 and 4 (exponent field 5..=9).
        Self::random_scaled(rng, rows, cols, scale2, 0x28, 0x28)
    }

    /// Block scales are the E4M3 bytes `first..first + span`.
    fn random_scaled(
        rng: &mut Rng,
        rows: usize,
        cols: usize,
        scale2: f32,
        first: u8,
        span: u8,
    ) -> Self {
        Self {
            codes: (0..rows * cols / 2)
                .map(|_| (rng.next() % 256) as u8)
                .collect(),
            scales: (0..rows * cols / 16)
                .map(|_| first + (rng.next() % u32::from(span)) as u8)
                .collect(),
            scale2,
            rows,
            cols,
        }
    }

    fn dequantized(&self) -> Vec<f32> {
        (0..self.rows * self.cols)
            .map(|i| {
                let (row, col) = (i / self.cols, i % self.cols);
                let byte = self.codes[row * self.cols / 2 + col / 2];
                let nibble = if col % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let block = f8_e4m3_to_f32(self.scales[row * self.cols / 16 + col / 16]);
                e2m1(nibble) * block * self.scale2
            })
            .collect()
    }

    /// The released layout: `uint8` codes, F8_E4M3 scales surfaced as
    /// `uint8`, and scalar F32 `weight_scale_2` / `input_scale`.
    fn insert(&self, weights: &mut WeightMap, module: &str) {
        weights.insert(
            format!("{module}.weight"),
            bytes(&self.codes, &[self.rows, self.cols / 2]),
        );
        weights.insert(
            format!("{module}.weight_scale"),
            bytes(&self.scales, &[self.rows, self.cols / 16]),
        );
        weights.insert(
            format!("{module}.weight_scale_2"),
            mlxcel_core::from_slice_f32(&[self.scale2], &[]),
        );
        weights.insert(
            format!("{module}.input_scale"),
            mlxcel_core::from_slice_f32(&[1.5e-3], &[]),
        );
    }
}

/// A raw Hugging Face MoE block in both forms: ModelOpt NVFP4 experts, and
/// the same experts dequantized on the host to dense f32. Every projection
/// of every expert has its own `weight_scale_2`, so a dropped or misordered
/// tensor scale changes the output. The router and the shared expert are
/// dense in both, as `ignore` keeps them in the released pack.
fn moe_checkpoint() -> (WeightMap, WeightMap) {
    moe_checkpoint_with(|rng, rows, cols, slot| {
        Triplet::random(rng, rows, cols, 2.0e-3 * (1.0 + 0.37 * slot as f32))
    })
}

/// [`moe_checkpoint`] at the released pack's magnitudes: block scales from
/// 16 to 448 (E4M3 bytes 0x58..=0x7E) under a tensor scale near 2e-4, the
/// way ModelOpt calibrates them (layer 0 expert 0 gate stores 2.18e-4).
fn released_scale_moe_checkpoint() -> (WeightMap, WeightMap) {
    moe_checkpoint_with(|rng, rows, cols, slot| {
        Triplet::random_scaled(rng, rows, cols, 1.5e-4 + 1.0e-5 * slot as f32, 0x58, 0x27)
    })
}

/// The MoE block with each expert projection drawn by `triplet(rng, rows,
/// cols, slot)`, where `slot` numbers the projections of all experts.
fn moe_checkpoint_with(
    mut triplet: impl FnMut(&mut Rng, usize, usize, usize) -> Triplet,
) -> (WeightMap, WeightMap) {
    let mut rng = Rng(0x4163_F4F4);
    let mut packed = WeightMap::new();
    let mut reference = WeightMap::new();
    for expert in 0..EXPERTS {
        for (index, (projection, rows, cols)) in [
            ("gate_proj", ROUTED, HIDDEN),
            ("up_proj", ROUTED, HIDDEN),
            ("down_proj", HIDDEN, ROUTED),
        ]
        .into_iter()
        .enumerate()
        {
            let module = format!("{LAYER}.experts.{expert}.{projection}");
            let triplet = triplet(&mut rng, rows, cols, expert * 3 + index);
            triplet.insert(&mut packed, &module);
            reference.insert(
                format!("{module}.weight"),
                dense(&triplet.dequantized(), &[rows, cols]),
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
        let values: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|_| rng.unit() * 0.05)
            .collect();
        packed.insert(format!("{LAYER}.{name}"), dense(&values, &shape));
        reference.insert(format!("{LAYER}.{name}"), dense(&values, &shape));
    }
    (packed, reference)
}

/// (a) The released declaration is a plan for NVFP4 experts and an FP8
/// table, at the top level or inside `text_config`; a config without a
/// ModelOpt `quant_method` is no plan, and vendor FP8 detection does not
/// claim a ModelOpt config.
#[test]
fn the_released_declaration_is_detected() {
    let wanted = ModelOptPlan {
        nvfp4_experts: true,
        fp8_ngram_table: true,
    };
    let full = full_config(Some(quantization_config(4)));
    assert_eq!(detect(&full), Ok(Some(wanted)));
    assert!(declares_modelopt(&full));
    assert!(super::super::fp8::detect(&full).unwrap().is_none());

    let mut nested = full_config(None);
    nested["text_config"]["quantization_config"] = quantization_config(4);
    assert_eq!(detect(&nested), Ok(Some(wanted)));

    let mut older = quantization_config(4);
    older["quant_method"] = json!("modelopt_fp4");
    assert_eq!(detect(&full_config(Some(older))), Ok(Some(wanted)));

    assert_eq!(detect(&full_config(None)), Ok(None));
    assert!(!declares_modelopt(&full_config(None)));
    let vendor = full_config(Some(json!({"quant_method": "fp8"})));
    assert_eq!(detect(&vendor), Ok(None));
    assert!(!declares_modelopt(&vendor));

    // One config names one declaration, looked up the way the FP8 route
    // looks it up: a top-level FP8 block hides a ModelOpt block in
    // `text_config`, so both routes can never be active at once.
    let mut both = full_config(Some(json!({"quant_method": "fp8"})));
    both["text_config"]["quantization_config"] = quantization_config(4);
    assert_eq!(detect(&both), Ok(None));
    assert!(!declares_modelopt(&both));
}

/// (a) A layer the Qwen4 loader cannot run is refused by its config path.
#[test]
fn unsupported_layers_are_refused_by_path() {
    for (path, entry, word) in [
        (
            "model.language_model.layers.3.self_attn.q_proj",
            json!({"quant_algo": "NVFP4", "group_size": 16}),
            "routed experts",
        ),
        (
            "model.language_model.layers.3.mlp.shared_expert.gate_proj",
            json!({"quant_algo": "W4A16_NVFP4", "group_size": 16}),
            "routed experts",
        ),
        (
            "mtp.layers.0.mlp.experts",
            json!({"quant_algo": "NVFP4", "group_size": 16}),
            "routed experts",
        ),
        (
            "model.language_model.layers.3.mlp.experts",
            json!({"quant_algo": "FP8"}),
            "n-gram table",
        ),
        (
            "lm_head",
            json!({"quant_algo": "MXFP8", "group_size": 32}),
            "MXFP8",
        ),
    ] {
        let mut qc = quantization_config(4);
        // The FP8 expert entry replaces layer 3's NVFP4 one.
        qc["quantized_layers"][path] = entry;
        let error = detect(&full_config(Some(qc))).expect_err(path);
        assert!(error.contains(path), "{path}: {error}");
        assert!(error.contains(word), "{path}: {error}");
    }

    let mut wide = quantization_config(4);
    wide["quantized_layers"]["model.language_model.layers.0.mlp.experts"]["group_size"] = json!(32);
    let error = detect(&full_config(Some(wide))).expect_err("group size 32");
    assert!(error.contains("layers.0.mlp.experts"), "{error}");

    let mut unknown = quantization_config(4);
    unknown["quant_algo"] = json!("W8A8");
    let error = detect(&full_config(Some(unknown))).expect_err("W8A8");
    assert!(error.contains("W8A8"), "{error}");
}

/// A whole-model `quant_algo: "NVFP4"` declaration is experts-only when its
/// exclusion list keeps every other module kind dense, and refused by the
/// kind it leaves out otherwise.
#[test]
fn a_plain_nvfp4_declaration_needs_its_exclusions() {
    let ignore = json!([
        "lm_head",
        "model.language_model.embed_tokens",
        "model.language_model.hyper_connection_mixer*",
        "model.language_model.layers.0.linear_attn*",
        "model.language_model.layers.3.self_attn*",
        "model.language_model.layers.0.mlp.gate",
        "model.language_model.layers.0.mlp.shared_expert*",
        "model.language_model.layers.1.ple.conv1d",
    ]);
    let plain = |ignore: Value| {
        full_config(Some(json!({
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "ignore": ignore,
        })))
    };
    assert_eq!(
        detect(&plain(ignore.clone())),
        Ok(Some(ModelOptPlan {
            nvfp4_experts: true,
            fp8_ngram_table: false,
        }))
    );

    let without_attention: Vec<Value> = ignore
        .as_array()
        .unwrap()
        .iter()
        .filter(|pattern| !pattern.as_str().unwrap().contains("self_attn"))
        .cloned()
        .collect();
    let error = detect(&plain(json!(without_attention))).expect_err("self_attn is not excluded");
    assert!(error.contains("`self_attn`"), "{error}");

    // Another block size is refused before the exclusion list is read.
    let mut wide = plain(ignore.clone());
    wide["quantization_config"]["group_size"] = json!(32);
    let error = detect(&wide).expect_err("group size 32");
    assert!(error.contains("group_size 32"), "{error}");

    // A tower the config describes must be excluded too.
    let mut with_vision = plain(ignore);
    with_vision["vision_config"] = json!({"depth": 2});
    let error = detect(&with_vision).expect_err("the tower is not excluded");
    assert!(error.contains("`visual`"), "{error}");
}

/// The experts' default is merged only into the text source, an explicit
/// `quantization` block wins, and the converted n-gram shards get the
/// `mxfp8` pair on top of it.
#[test]
fn the_nvfp4_default_is_merged_and_the_shards_read_mxfp8() {
    let full = full_config(Some(quantization_config(4)));
    let (mut config, plan) = resolved(&full);
    assert!(plan.is_some());
    assert!(full.get("quantization").is_none(), "the original is kept");
    assert_eq!(
        config
            .quantization
            .for_module("model.layers.0.mlp.switch_mlp.gate_proj"),
        (16, 4)
    );
    let shard = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.1";
    // A table stored per head (`ngram_embedding.{h}.weight`) is converted by
    // the same pass, so its parts read mxfp8 too.
    let head = "model.layers.1.ple.ple_embedding.ngram_embedding.0";
    let keys = [
        format!("{shard}.scales"),
        format!("{shard}.weight"),
        format!("{head}.scales"),
        "model.layers.0.mlp.switch_mlp.gate_proj.scales".to_string(),
    ];
    assign_ngram_shard_quantization(&mut config.quantization, keys.iter().map(String::as_str));
    assert_eq!(config.quantization.for_module(shard), (32, 8));
    assert_eq!(config.quantization.for_module(head), (32, 8));
    assert_eq!(
        config
            .quantization
            .for_module("model.layers.0.mlp.switch_mlp.gate_proj"),
        (16, 4)
    );

    let mut explicit = full;
    explicit["quantization"] = json!({"group_size": 32, "bits": 8});
    let source = text_config_source(&explicit, plan.unwrap()).expect("merge");
    assert_eq!(source["quantization"]["bits"], json!(8));
}

/// A declaration that quantizes only the n-gram table is refused: a
/// ModelOpt pack must name at least one NVFP4 layer.
#[test]
fn a_table_only_declaration_is_refused() {
    let full = full_config(Some(json!({
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {TABLE: {"quant_algo": "FP8"}},
    })));
    let error = detect(&full).expect_err("no NVFP4 layer");
    assert!(error.contains("no NVFP4 layer"), "{error}");
}

/// The embedded MTP head derives its config from `config.json` itself: the
/// merged NVFP4 default never reaches it, and its bf16 experts load dense.
#[test]
fn the_embedded_mtp_head_does_not_inherit_the_nvfp4_default() {
    let full = full_config(Some(quantization_config(4)));
    let head = crate::models::qwen4_exp_mtp_config::Qwen4ExpMtpConfig::from_target_json(&full)
        .expect("the head config derives from the target config");
    assert_eq!(head.fp8_block, None);
    assert_eq!(
        head.layer
            .quantization
            .for_module("layers.0.mlp.switch_mlp.gate_proj"),
        (64, 4),
        "the table's built-in fallback, not the merged (16, 4)"
    );
}

/// Released-checkpoint check (ignored; set `MLXCEL_QWEN4_NVFP4_MODEL` to a
/// local `nvidia/Qwen4-35B-A3B-NVFP4`). The pack's own `config.json` is a
/// plan for both layouts and is not vendor FP8, and its embedded `mtp.*`
/// head (bf16, listed in `ignore`) loads through the target-checkpoint
/// drafter path with nothing inherited from the NVFP4 default. MTP drafting
/// is Metal-only for this family, so on CUDA this load is the evidence that
/// the head is readable from the pack.
#[test]
#[ignore = "needs MLXCEL_QWEN4_NVFP4_MODEL=<nvidia/Qwen4-35B-A3B-NVFP4 directory>"]
fn the_released_pack_is_detected_and_its_mtp_head_loads() {
    let dir = std::path::PathBuf::from(
        std::env::var_os("MLXCEL_QWEN4_NVFP4_MODEL").expect("set MLXCEL_QWEN4_NVFP4_MODEL"),
    );
    let full: Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json")).expect("config.json"))
            .expect("config.json parses");
    assert_eq!(
        detect(&full),
        Ok(Some(ModelOptPlan {
            nvfp4_experts: true,
            fp8_ngram_table: true,
        }))
    );
    assert!(declares_modelopt(&full));
    assert!(super::super::fp8::detect(&full).unwrap().is_none());

    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let head =
        crate::models::qwen4_exp_mtp_drafter::Qwen4ExpMtpDraftModel::from_target_checkpoint(&dir)
            .unwrap_or_else(|error| panic!("embedded MTP head: {error}"));
    assert_eq!(head.config().fp8_block, None);
    assert_eq!(
        head.config().hidden_size(),
        full["text_config"]["hidden_size"].as_u64().unwrap() as usize
    );
}

/// (c) ModelOpt NVFP4 experts load through the sanitizer (repack, stack,
/// tensor scales into `inv_global_scale`) and the MoE block built from them
/// matches the block built from a host dequantize of the same triplets.
#[test]
fn nvfp4_experts_match_the_host_dequantized_reference() {
    let _env = crate::test_support::env_lock::env_lock();
    let _route = ScopedEnv::cleared(&NVFP4_ROUTE_ENV);
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (packed_weights, reference_weights) = moe_checkpoint();
    let (packed_config, plan) = resolved(&full_config(Some(quantization_config(1))));
    let (dense_config, _) = resolved(&full_config(None));

    let packed = sanitize_weights_with(packed_weights, &packed_config, options(plan))
        .unwrap_or_else(|error| panic!("ModelOpt sanitize: {error}"));
    let reference = sanitize_weights_with(reference_weights, &dense_config, options(None))
        .unwrap_or_else(|error| panic!("reference sanitize: {error}"));

    let prefix = "model.layers.0.mlp";
    for (projection, words, groups) in [
        ("gate_proj", HIDDEN / 8, HIDDEN / 16),
        ("up_proj", HIDDEN / 8, HIDDEN / 16),
        ("down_proj", ROUTED / 8, ROUTED / 16),
    ] {
        let module = format!("{prefix}.switch_mlp.{projection}");
        let weight = &packed.text[&format!("{module}.weight")];
        assert_eq!(mlxcel_core::array_dtype(weight), dtype::UINT32, "{module}");
        assert_eq!(mlxcel_core::array_shape(weight)[0], EXPERTS as i32);
        assert_eq!(mlxcel_core::array_shape(weight)[2], words as i32);
        let scales = &packed.text[&format!("{module}.scales")];
        assert_eq!(mlxcel_core::array_dtype(scales), dtype::UINT8, "{module}");
        assert_eq!(mlxcel_core::array_shape(scales)[2], groups as i32);
        let tensor_scales = &packed.text[&format!("{module}.inv_global_scale")];
        assert_eq!(mlxcel_core::array_shape(tensor_scales), [EXPERTS as i32]);
    }

    let packed_block = Qwen4ExpMoeBlock::from_weights(&packed.text, &packed_config, prefix)
        .unwrap_or_else(|error| panic!("ModelOpt MoE block: {error}"));
    let reference_block = Qwen4ExpMoeBlock::from_weights(&reference.text, &dense_config, prefix)
        .unwrap_or_else(|error| panic!("reference MoE block: {error}"));
    // The MTP decline key of issue #4336 reads the routed experts' width:
    // the pack's NVFP4 experts answer 4 bits, dense experts none.
    assert_eq!(packed_block.routed_expert_bits(), Some(4));
    assert_eq!(reference_block.routed_expert_bits(), None);

    let mut rng = Rng(0x00C0_FFEE);
    let values: Vec<f32> = (0..7 * HIDDEN).map(|_| rng.unit()).collect();
    let x = dense(&values, &[1, 7, HIDDEN]);
    let actual = read_f32(&packed_block.forward(&x, false));
    let expected = read_f32(&reference_block.forward(&x, false));
    let scale = expected.iter().fold(0.0f32, |max, v| max.max(v.abs()));
    assert!(scale > 0.0, "the reference block must produce a signal");
    let error = actual
        .iter()
        .zip(&expected)
        .fold(0.0f32, |max, (a, e)| max.max((a - e).abs()));
    // The transcode keeps the checkpoint's codes and scales bit for bit, so
    // only the kernel's arithmetic differs from the dense reference. bf16
    // carries 8 significant bits: 1/128 of the largest output.
    assert!(
        error <= scale / 128.0,
        "ModelOpt MoE output is {error} from the dequantized reference (max {scale})"
    );
}

/// The same triplets without the plan (what every load was before this
/// route existed) do not reach the model: the tensor scales stay behind as
/// per-expert keys and the raw codes are refused by name.
#[test]
fn triplets_without_the_plan_are_refused() {
    let _env = crate::test_support::env_lock::env_lock();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (packed_weights, _) = moe_checkpoint();
    let (config, _) = resolved(&full_config(None));
    let error = sanitize_weights_with(packed_weights, &config, options(None))
        .err()
        .expect("raw ModelOpt triplets must not load without the plan");
    assert!(
        error.contains("model.layers.0.mlp.switch_mlp.down_proj.weight")
            && error.contains("raw 8-bit"),
        "{error}"
    );
}

fn plan() -> Option<ModelOptPlan> {
    Some(ModelOptPlan {
        nvfp4_experts: true,
        fp8_ngram_table: true,
    })
}

/// Tensor layouts the route cannot run are load errors naming the tensor.
#[test]
fn malformed_expert_tensors_are_refused_by_name() {
    let _env = crate::test_support::env_lock::env_lock();
    let _route = ScopedEnv::cleared(&NVFP4_ROUTE_ENV);
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (config, _) = resolved(&full_config(Some(quantization_config(1))));
    let sanitize_error = |weights: WeightMap| {
        sanitize_weights_with(weights, &config, options(plan()))
            .err()
            .expect("the malformed checkpoint must be refused")
    };

    // A triplet outside the routed experts.
    let (mut weights, _) = moe_checkpoint();
    let mut rng = Rng(7);
    Triplet::random(&mut rng, 16, 32, 1.0e-3).insert(
        &mut weights,
        "model.language_model.layers.0.self_attn.q_proj",
    );
    let error = sanitize_error(weights);
    assert!(
        error.contains("model.layers.0.self_attn.q_proj.weight_scale_2")
            && error.contains("outside the routed experts"),
        "{error}"
    );

    // An expert whose block scales are missing: the shared repack refuses it.
    let (mut weights, _) = moe_checkpoint();
    weights.remove(&format!("{LAYER}.experts.2.up_proj.weight_scale"));
    let error = sanitize_error(weights);
    assert!(
        error.contains("but is missing model.layers.0.mlp.experts.2.up_proj.weight_scale"),
        "{error}"
    );

    // Block scales with the right element count in the wrong shape miss the
    // device transcode, and the native host transcode would read them
    // row-major into planes of the right shape (review of #4229).
    let (mut weights, _) = moe_checkpoint();
    let key = format!("{LAYER}.experts.1.gate_proj.weight_scale");
    mlxcel_core::eval(&weights[&key]);
    let scales = mlxcel_core::array_to_raw_bytes(&weights[&key]);
    weights.insert(key, bytes(&scales, &[HIDDEN / 16, ROUTED]));
    let error = sanitize_error(weights);
    assert!(
        error.contains("model.layers.0.mlp.experts.1.gate_proj")
            && error.contains("weight_scale has shape [16, 128]"),
        "{error}"
    );

    // A tensor scale with more than one element.
    let (mut weights, _) = moe_checkpoint();
    weights.insert(
        format!("{LAYER}.experts.3.down_proj.weight_scale_2"),
        mlxcel_core::from_slice_f32(&[1.0e-3, 2.0e-3], &[2]),
    );
    let error = sanitize_error(weights);
    assert!(
        error.contains("model.layers.0.mlp.experts.3.down_proj")
            && error.contains("weight_scale_2 has 2 elements"),
        "{error}"
    );

    // An expert with no tensor scale at all is not a triplet: its block
    // scales are left behind and named.
    let (mut weights, _) = moe_checkpoint();
    weights.remove(&format!("{LAYER}.experts.0.gate_proj.weight_scale_2"));
    let error = sanitize_error(weights);
    assert!(
        error.contains("model.layers.0.mlp.experts.") && error.contains("gate_proj"),
        "{error}"
    );

    // Packed codes in another dtype or shape, and block scales that are
    // neither E4M3 bytes nor a float.
    for (leaf, replacement, word) in [
        (
            "weight",
            dense(&[0.0; 16 * 64], &[16, 64]),
            "not packed uint8 E2M1 codes",
        ),
        (
            "weight",
            bytes(&[0; 16 * 60], &[16, 60]),
            "not [out, in / 2]",
        ),
        (
            "weight_scale",
            mlxcel_core::astype(
                &dense(&[1.0; ROUTED * HIDDEN / 16], &[ROUTED, HIDDEN / 16]),
                dtype::INT32,
            ),
            "not E4M3 bytes or a float",
        ),
    ] {
        let (mut weights, _) = moe_checkpoint();
        weights.insert(format!("{LAYER}.experts.1.gate_proj.{leaf}"), replacement);
        let error = sanitize_error(weights);
        assert!(
            error.contains("model.layers.0.mlp.experts.1.gate_proj") && error.contains(word),
            "{leaf}: {error}"
        );
    }

    // A well-formed triplet of another size than expert 0's.
    let (mut weights, _) = moe_checkpoint();
    let mut rng = Rng(11);
    Triplet::random(&mut rng, ROUTED / 2, HIDDEN, 1.0e-3)
        .insert(&mut weights, &format!("{LAYER}.experts.2.gate_proj"));
    let error = sanitize_error(weights);
    assert!(
        error.contains("model.layers.0.mlp.experts.2.gate_proj")
            && error.contains("cannot be stacked"),
        "{error}"
    );

    // Affine per-expert planes under a ModelOpt declaration: no tensor scale
    // to stack, and no native NVFP4 plane to run.
    let mut weights = WeightMap::new();
    for expert in 0..EXPERTS {
        let module = format!("{LAYER}.experts.{expert}.down_proj");
        weights.insert(
            format!("{module}.weight"),
            mlxcel_core::astype(&dense(&[0.0; 16 * 4], &[16, 4]), dtype::UINT32),
        );
        weights.insert(format!("{module}.scales"), dense(&[1.0; 16], &[16, 1]));
        weights.insert(format!("{module}.biases"), dense(&[0.0; 16], &[16, 1]));
        weights.insert(
            format!("{module}.weight_scale_2"),
            mlxcel_core::from_slice_f32(&[1.0], &[]),
        );
    }
    let error = sanitize_error(weights);
    assert!(
        error.contains("model.layers.0.mlp.experts.0.down_proj"),
        "{error}"
    );
}

/// Scale tensors the triplet layout check alone would let through are load
/// errors naming the expert: an E4M3 or integer tensor scale (the repack
/// casts it numerically), a tensor scale that is zero or non-finite, and an
/// expert shipped as a ready-made plane whose block scales differ in dtype
/// from the repacked experts' (the stack would promote them silently).
#[test]
fn expert_scales_are_checked_before_stacking() {
    let _env = crate::test_support::env_lock::env_lock();
    let _route = ScopedEnv::cleared(&NVFP4_ROUTE_ENV);
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (config, _) = resolved(&full_config(Some(quantization_config(1))));
    let sanitize_error = |weights: WeightMap| {
        sanitize_weights_with(weights, &config, options(plan()))
            .err()
            .expect("the malformed checkpoint must be refused")
    };

    // A tensor scale stored as raw E4M3 bytes.
    let (mut weights, _) = moe_checkpoint();
    weights.insert(
        format!("{LAYER}.experts.2.up_proj.weight_scale_2"),
        bytes(&[0x38], &[1]),
    );
    let error = sanitize_error(weights);
    assert!(
        error.contains("model.layers.0.mlp.experts.2.up_proj")
            && error.contains("weight_scale_2 has dtype"),
        "{error}"
    );

    // Zero and non-finite tensor scales.
    for bad in [0.0, f32::NAN, f32::INFINITY, -1.0e-3] {
        let (mut weights, _) = moe_checkpoint();
        weights.insert(
            format!("{LAYER}.experts.3.down_proj.weight_scale_2"),
            mlxcel_core::from_slice_f32(&[bad], &[]),
        );
        let error = sanitize_error(weights);
        assert!(
            error.contains("model.layers.0.mlp.experts.3.down_proj")
                && error.contains("finite and positive"),
            "{bad}: {error}"
        );
        assert!(!error.contains("  "), "one sentence: {error:?}");
    }

    // A stacked vector that is not one scale per expert.
    for count in [EXPERTS - 1, EXPERTS + 1] {
        let stacked = dense(&vec![1.0e-3; count], &[count]);
        let error = check_expert_global_scales(&stacked, LAYER, "up_proj", EXPERTS)
            .expect_err("the vector length differs from num_experts");
        assert!(
            error.contains(&format!(
                "carry {count} tensor scales for {EXPERTS} experts"
            )),
            "{error}"
        );
        assert!(!error.contains("  "), "one sentence: {error:?}");
    }

    // One expert shipped as an already converted plane with float16 block
    // scales: same shapes as the repacked experts, different dtype.
    let (mut weights, _) = moe_checkpoint();
    let module = format!("{LAYER}.experts.1.gate_proj");
    for leaf in ["weight_scale", "weight_scale_2", "input_scale"] {
        weights.remove(&format!("{module}.{leaf}"));
    }
    weights.insert(
        format!("{module}.weight"),
        mlxcel_core::astype(
            &dense(&vec![0.0; ROUTED * HIDDEN / 8], &[ROUTED, HIDDEN / 8]),
            dtype::UINT32,
        ),
    );
    weights.insert(
        format!("{module}.scales"),
        mlxcel_core::astype(
            &dense(&vec![1.0; ROUTED * HIDDEN / 16], &[ROUTED, HIDDEN / 16]),
            dtype::FLOAT16,
        ),
    );
    weights.insert(
        format!("{module}.global_scale"),
        mlxcel_core::from_slice_f32(&[1.0e-3], &[1]),
    );
    let error = sanitize_error(weights);
    assert!(
        error.contains("model.layers.0.mlp.experts.1.gate_proj.scales")
            && error.contains("has dtype"),
        "{error}"
    );
}

/// A per-expert tensor left after stacking is refused by name.
#[test]
fn leftover_per_expert_tensors_are_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut text = WeightMap::new();
    text.insert(
        "model.layers.0.mlp.switch_mlp.gate_proj.weight".to_string(),
        dense(&[0.0], &[1]),
    );
    assert_eq!(refuse_unstacked_expert_tensors(&text), Ok(()));
    text.insert(
        "model.layers.0.mlp.experts.3.gate_proj.global_scale".to_string(),
        dense(&[1.0], &[1]),
    );
    let error = refuse_unstacked_expert_tensors(&text).expect_err("a leftover sidecar");
    assert!(
        error.contains("model.layers.0.mlp.experts.3.gate_proj.global_scale"),
        "{error}"
    );
}

/// The affine NVFP4 route (a backend with no native NVFP4 kernel, or
/// `MLXCEL_NVFP4_DENSE_REPACK=1` off CUDA) is refused by name before any
/// plane is converted; the native routes pass.
#[test]
fn the_affine_repack_route_is_refused_by_name() {
    let module = "model.layers.0.mlp.experts.0.gate_proj";
    let error = require_native_route(true, module).expect_err("affine planes must not load");
    assert!(
        error.contains(module)
            && error.contains("native NVFP4")
            && error.contains("MLXCEL_NVFP4_DENSE_REPACK"),
        "{error}"
    );
    assert!(
        !error.contains("  "),
        "the refusal must read as one sentence: {error:?}"
    );
    assert_eq!(require_native_route(false, module), Ok(()));
}

/// The forward of a sanitized ModelOpt MoE block, and the largest absolute
/// output and error against the block built from the host dequantize.
fn moe_forward_error(
    packed_weights: WeightMap,
    reference_weights: WeightMap,
) -> Result<(f32, f32), String> {
    let (packed_config, plan) = resolved(&full_config(Some(quantization_config(1))));
    let (dense_config, _) = resolved(&full_config(None));
    let packed = sanitize_weights_with(packed_weights, &packed_config, options(plan))?;
    let reference = sanitize_weights_with(reference_weights, &dense_config, options(None))
        .expect("reference sanitize");
    let prefix = "model.layers.0.mlp";
    let packed_block = Qwen4ExpMoeBlock::from_weights(&packed.text, &packed_config, prefix)?;
    let reference_block = Qwen4ExpMoeBlock::from_weights(&reference.text, &dense_config, prefix)
        .expect("reference MoE block");
    let mut rng = Rng(0x00C0_FFEE);
    let values: Vec<f32> = (0..7 * HIDDEN).map(|_| rng.unit()).collect();
    let x = dense(&values, &[1, 7, HIDDEN]);
    let actual = read_f32(&packed_block.forward(&x, false));
    let expected = read_f32(&reference_block.forward(&x, false));
    let scale = expected.iter().fold(0.0f32, |max, v| max.max(v.abs()));
    let error = actual
        .iter()
        .zip(&expected)
        .fold(0.0f32, |max, (a, e)| max.max((a - e).abs()));
    Ok((scale, error))
}

/// `MLXCEL_NVFP4_DENSE_REPACK=1` through the real sanitize. Where the dense
/// route targets affine 4-bit (off CUDA, or a backend with no native NVFP4
/// kernel) the load is refused naming the first expert. On CUDA it targets
/// native NVFP4: the tensor scale is folded into re-derived block scales, so
/// no `inv_global_scale` is stacked, and the block must still track the
/// dequantized reference at the released pack's scale magnitudes.
#[test]
fn the_dense_repack_route_is_native_on_cuda_and_refused_elsewhere() {
    let _env = crate::test_support::env_lock::env_lock();
    let _route = ScopedEnv::set(&NVFP4_ROUTE_ENV, "MLXCEL_NVFP4_DENSE_REPACK", "1");
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (config, _) = resolved(&full_config(Some(quantization_config(1))));
    let targets_affine =
        crate::models::sanitize::nvfp4_repack_targets_affine().expect("an NVFP4 route");
    if targets_affine {
        let (packed_weights, _) = released_scale_moe_checkpoint();
        let error = sanitize_weights_with(packed_weights, &config, options(plan()))
            .err()
            .expect("the affine route must be refused");
        assert!(
            error.contains("model.layers.0.mlp.experts.0.down_proj")
                && error.contains("MLXCEL_NVFP4_DENSE_REPACK"),
            "{error}"
        );
        return;
    }

    let (packed_weights, _) = released_scale_moe_checkpoint();
    let sanitized = sanitize_weights_with(packed_weights, &config, options(plan()))
        .unwrap_or_else(|error| panic!("dense-native sanitize: {error}"));
    for projection in EXPERT_PROJECTIONS {
        let module = format!("model.layers.0.mlp.switch_mlp.{projection}");
        let weight = &sanitized.text[&format!("{module}.weight")];
        assert_eq!(mlxcel_core::array_dtype(weight), dtype::UINT32, "{module}");
        let scales = &sanitized.text[&format!("{module}.scales")];
        assert_eq!(mlxcel_core::array_dtype(scales), dtype::UINT8, "{module}");
        assert!(
            !sanitized
                .text
                .contains_key(&format!("{module}.inv_global_scale")),
            "{module}: the dense route folds the tensor scale into the plane"
        );
    }
    drop(sanitized);

    let (packed_weights, reference_weights) = released_scale_moe_checkpoint();
    let (scale, error) = moe_forward_error(packed_weights, reference_weights)
        .unwrap_or_else(|error| panic!("dense-native MoE block: {error}"));
    assert!(scale > 0.0, "the reference block must produce a signal");
    eprintln!("dense-native ModelOpt MoE: max error {error} over max output {scale}");
    // The dense route rounds every weight a second time, so it is looser than
    // the direct transcode's 1/128; a dropped or doubled tensor scale is off
    // by orders of magnitude.
    assert!(
        error <= scale / 16.0,
        "dense-native ModelOpt MoE output is {error} from the dequantized reference (max {scale})"
    );
}

/// The direct transcode at the released pack's scale magnitudes keeps the
/// checkpoint's bits, so it stays within bf16 tolerance there too.
#[test]
fn released_scale_experts_match_the_reference_on_the_default_route() {
    let _env = crate::test_support::env_lock::env_lock();
    let _route = ScopedEnv::cleared(&NVFP4_ROUTE_ENV);
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (packed_weights, reference_weights) = released_scale_moe_checkpoint();
    let (scale, error) = moe_forward_error(packed_weights, reference_weights)
        .unwrap_or_else(|error| panic!("ModelOpt MoE block: {error}"));
    assert!(scale > 0.0, "the reference block must produce a signal");
    eprintln!("direct ModelOpt MoE at released scales: max error {error} over max output {scale}");
    assert!(
        error <= scale / 128.0,
        "ModelOpt MoE output is {error} from the dequantized reference (max {scale})"
    );
}

fn write_json(path: &std::path::Path, value: &Value) {
    std::fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}

/// (d) Expert streaming reads expert bytes straight from the shards: a
/// ModelOpt pack stays resident under auto, is refused by name under `=1`,
/// and the memory preflight never counts it as streaming.
#[test]
fn expert_streaming_is_off_for_a_modelopt_checkpoint() {
    use super::super::stream::{EXPERT_STREAM_ENV, ExpertStream, stream_geometry};

    let full = full_config(Some(quantization_config(4)));
    let dir = tempfile::TempDir::new().unwrap();
    write_json(&dir.path().join("config.json"), &full);
    assert_eq!(stream_geometry(&full), None);
    assert!(stream_geometry(&full_config(None)).is_some());

    let _lock = crate::test_support::env_lock::env_lock();
    let resolve_with = |value: &str| {
        let _stream = ScopedEnv::set(&[EXPERT_STREAM_ENV], EXPERT_STREAM_ENV, value);
        ExpertStream::resolve(dir.path(), 4, EXPERTS, 2, 0)
    };
    let forced = resolve_with("1");
    let auto = resolve_with("auto");
    let error = forced.expect_err("=1 must be refused for ModelOpt NVFP4");
    assert!(error.contains("ModelOpt NVFP4"), "{error}");
    assert!(
        !error.contains("  "),
        "the refusal must read as one sentence: {error:?}"
    );
    assert!(auto.expect("auto must not error").is_none());
}

/// `prepare-ple` would record raw E4M3 rows as the table; it refuses a
/// ModelOpt pack by name instead.
#[test]
fn prepare_ple_refuses_a_modelopt_checkpoint() {
    let source = tempfile::TempDir::new().unwrap();
    write_json(
        &source.path().join("config.json"),
        &full_config(Some(quantization_config(4))),
    );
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
    assert!(error.to_string().contains("ModelOpt NVFP4"), "{error}");
}
