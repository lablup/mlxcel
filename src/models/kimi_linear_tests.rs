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

//! Regression tests for the two quantization bounds on KimiLinear's MLA path:
//! the bound on declared quantization params that
//! `kimi_linear::MultiLinear::from_weights` applies before it stores them on a
//! quantized per-head projection (issue #958), the plane-shape and dtype
//! checks it inherits from the core MLA loader (issue #4113), and the
//! rejection of a `kv_b_proj` plane that carries `.scales` with no `.biases`
//! (issue #1026).

use super::{
    KimiDeltaCache, KimiLinearCache, KimiLinearConfig, KimiLinearModel, KimiMLAAttention,
    LinearAttnConfig, MultiLinear, apply_mla_causal_mask,
};
use crate::models::model_owned::ModelOwnedSequenceState;
use crate::models::switch_layers::HOSTILE_QUANT_PARAMS;
use mlxcel_core::cache::SequenceId;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::KVCache;
use mlxcel_core::utils::{array_to_vec_f32, create_causal_mask};
use mlxcel_core::weights::WeightMap;

/// Honest 4-bit geometry: `packed_in * 32 == bits * num_groups * group_size`
/// (8 * 32 == 4 * 1 * 64), so the positive control below is a projection MLX can
/// actually describe. `MultiLinear` is a per-head projection rather than an
/// expert plane, but its tensors carry the same `[heads, out, packed_in]` /
/// `[heads, out, num_groups]` shapes the shared fixture helper builds.
const HEADS: i32 = 3;
const OUT: i32 = 4;
const PACKED_IN: i32 = 8;
const NUM_GROUPS: i32 = 1;
const GROUP_SIZE: i32 = 64;
const BITS: i32 = 4;

const PREFIX: &str = "model.layers.0.self_attn.embed_q";

fn insert_zero_weight(weights: &mut WeightMap, prefix: &str, shape: &[i32]) {
    weights.insert(
        format!("{prefix}.weight"),
        mlxcel_core::zeros(shape, mlxcel_core::dtype::FLOAT32),
    );
}

/// Insert one quantized per-head plane as a converter writes it: a `uint32`
/// `[HEADS, OUT, packed_in]` packed weight with `[HEADS, OUT, num_groups]`
/// scales. An affine plane carries float scales and zero points; a bias-free
/// (block-float) plane carries `uint8` scales and no `.biases`.
fn insert_mla_plane(weights: &mut WeightMap, packed_in: i32, num_groups: i32, affine: bool) {
    use mlxcel_core::dtype::{FLOAT32, UINT8, UINT32};
    weights.insert(
        format!("{PREFIX}.weight"),
        mlxcel_core::zeros(&[HEADS, OUT, packed_in], UINT32),
    );
    let scales_dtype = if affine { FLOAT32 } else { UINT8 };
    weights.insert(
        format!("{PREFIX}.scales"),
        mlxcel_core::ones(&[HEADS, OUT, num_groups], scales_dtype),
    );
    if affine {
        weights.insert(
            format!("{PREFIX}.biases"),
            mlxcel_core::zeros(&[HEADS, OUT, num_groups], FLOAT32),
        );
    }
}

fn mla_plane(packed_in: i32, num_groups: i32, affine: bool) -> WeightMap {
    let mut weights = WeightMap::new();
    insert_mla_plane(&mut weights, packed_in, num_groups, affine);
    weights
}

fn zero_mla_attention() -> KimiMLAAttention {
    let config = mla_config(2);
    let heads = config.num_attention_heads as i32;
    let hidden = config.hidden_size as i32;
    let q_head = config.q_head_dim() as i32;
    let nope = config.qk_nope() as i32;
    let rope = config.qk_rope() as i32;
    let value = config.v_head() as i32;
    let rank = config.kv_lora_rank as i32;
    let prefix = "model.layers.0.self_attn";
    let mut weights = WeightMap::new();

    insert_zero_weight(
        &mut weights,
        &format!("{prefix}.q_proj"),
        &[heads * q_head, hidden],
    );
    insert_zero_weight(
        &mut weights,
        &format!("{prefix}.kv_a_proj_with_mqa"),
        &[rank + rope, hidden],
    );
    weights.insert(
        format!("{prefix}.kv_a_layernorm.weight"),
        mlxcel_core::ones(&[rank], mlxcel_core::dtype::FLOAT32),
    );
    insert_zero_weight(
        &mut weights,
        &format!("{prefix}.embed_q"),
        &[heads, rank, nope],
    );
    insert_zero_weight(
        &mut weights,
        &format!("{prefix}.unembed_out"),
        &[heads, value, rank],
    );
    insert_zero_weight(
        &mut weights,
        &format!("{prefix}.o_proj"),
        &[hidden, heads * value],
    );

    KimiMLAAttention::from_weights(&weights, &config, prefix)
        .unwrap_or_else(|e| panic!("tiny MLA fixture must load: {e}"))
}

#[test]
fn kimi_mla_applies_the_repository_causal_mask_as_additive_values() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let scores = mlxcel_core::from_slice_f32(
        &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        &[1, 1, 3, 3],
    );
    let masked = apply_mla_causal_mask(&scores, &create_causal_mask(3, 0));
    let values = array_to_vec_f32(&masked);

    assert_eq!(values[0], 0.0);
    assert!(values[1].is_infinite() && values[1].is_sign_negative());
    assert!(values[2].is_infinite() && values[2].is_sign_negative());
    assert_eq!(&values[3..5], &[3.0, 4.0]);
    assert!(values[5].is_infinite() && values[5].is_sign_negative());
    assert_eq!(&values[6..9], &[6.0, 7.0, 8.0]);
}

#[test]
fn kimi_mla_multi_token_prefill_keeps_the_last_query_row_finite() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let attention = zero_mla_attention();
    let hidden = mlxcel_core::zeros(&[1, 3, 32], mlxcel_core::dtype::FLOAT32);
    let mask = create_causal_mask(3, 0);
    let output = attention.forward(&hidden, Some(&mask), &mut KVCache::new());
    let values = array_to_vec_f32(&output);

    assert_eq!(mlxcel_core::array_shape(&output), vec![1, 3, 32]);
    assert!(
        values.iter().all(|value| value.is_finite()),
        "a visible-only final query row must not softmax an all-negative-infinity score row"
    );
}

/// Byte-reproducible values in `[-scale, scale]`.
pub(super) fn noise(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 33) as u32) as f32 / (1u64 << 31) as f32;
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

/// An MLA layer on pseudo-random weights, so attention is far from uniform.
fn random_mla_attention() -> KimiMLAAttention {
    let config = mla_config(8);
    let heads = config.num_attention_heads as i32;
    let hidden = config.hidden_size as i32;
    let q_head = config.q_head_dim() as i32;
    let nope = config.qk_nope() as i32;
    let rope = config.qk_rope() as i32;
    let value = config.v_head() as i32;
    let rank = config.kv_lora_rank as i32;
    let prefix = "model.layers.0.self_attn";
    let mut weights = WeightMap::new();
    let mut seed = 3099u64;
    let mut put = |name: &str, shape: &[i32], scale: f32| {
        seed += 1;
        let n = shape.iter().product::<i32>() as usize;
        weights.insert(
            format!("{prefix}.{name}.weight"),
            mlxcel_core::from_slice_f32(&noise(seed, n, scale), shape),
        );
    };
    put("q_proj", &[heads * q_head, hidden], 0.4);
    put("kv_a_proj_with_mqa", &[rank + rope, hidden], 0.4);
    put("embed_q", &[heads, rank, nope], 0.6);
    put("unembed_out", &[heads, value, rank], 0.6);
    put("o_proj", &[hidden, heads * value], 0.4);
    weights.insert(
        format!("{prefix}.kv_a_layernorm.weight"),
        mlxcel_core::ones(&[rank], mlxcel_core::dtype::FLOAT32),
    );
    KimiMLAAttention::from_weights(&weights, &config, prefix)
        .unwrap_or_else(|e| panic!("random MLA fixture must load: {e}"))
}

fn max_abs_diff(a: &mlxcel_core::MlxArray, b: &mlxcel_core::MlxArray) -> f32 {
    assert_eq!(mlxcel_core::array_shape(a), mlxcel_core::array_shape(b));
    let d = mlxcel_core::max_all(&mlxcel_core::abs(&mlxcel_core::subtract(a, b)));
    mlxcel_core::eval(&d);
    mlxcel_core::item_f32(&d)
}

/// The rope-folded causal-mode prefill (#3099) reproduces the manual
/// nope-plus-positional score form, which the single-query path still
/// computes, for a cold prefill (materializing), a warm two-token chunk
/// (absorbed) and an explicit mask.
#[test]
fn kimi_mla_rope_folded_prefill_matches_the_manual_score_path() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let attention = random_mla_attention();
    let x = mlxcel_core::from_slice_f32(&noise(7, 6 * 32, 1.0), &[1, 6, 32]);
    let token = |i: i32| mlxcel_core::slice(&x, &[0, i, 0], &[1, i + 1, 32]);

    let mut cache = KVCache::new();
    let rows: Vec<_> = (0..6)
        .map(|i| {
            let out = attention.forward(&token(i), None, &mut cache);
            mlxcel_core::eval(&out);
            out
        })
        .collect();
    let reference =
        mlxcel_core::concatenate_many(&rows.iter().map(|r| &**r).collect::<Vec<_>>(), 1);

    let cold = attention.forward(&x, None, &mut KVCache::new());
    let diff = max_abs_diff(&cold, &reference);
    assert!(diff < 1e-4, "cold prefill vs single-query path: {diff}");

    let masked = attention.forward(&x, Some(&create_causal_mask(6, 0)), &mut KVCache::new());
    let diff = max_abs_diff(&masked, &cold);
    assert!(diff < 1e-5, "explicit mask vs causal mode: {diff}");

    assert!(
        mlxcel_core::mla::use_absorbed_mla(2, 6, 8, 4, 4),
        "the warm chunk must select the absorbed path"
    );
    let mut cache = KVCache::new();
    let warm = attention.forward(
        &mlxcel_core::slice(&x, &[0, 0, 0], &[1, 4, 32]),
        None,
        &mut cache,
    );
    mlxcel_core::eval(&warm);
    let chunk = attention.forward(
        &mlxcel_core::slice(&x, &[0, 4, 0], &[1, 6, 32]),
        None,
        &mut cache,
    );
    let want = mlxcel_core::slice(&reference, &[0, 4, 0], &[1, 6, 32]);
    let diff = max_abs_diff(&chunk, &want);
    assert!(
        diff < 1e-4,
        "warm absorbed chunk vs single-query path: {diff}"
    );
}

/// The pair this loader stores is handed straight to `quantized_matmul`, which
/// crosses the cxx bridge as `UniquePtr<MlxArray>` rather than `Result`. A C++
/// throw there is an uncatchable `std::terminate`,
/// so losing the bound turns a rejected load into an uncatchable abort at the
/// first routed forward pass in production. This test asserts on the load
/// result rather than running a forward pass, so a regression fails cleanly
/// here instead of aborting the test binary.
#[test]
fn kimi_linear_multi_linear_rejects_quantization_params_that_would_abort_quantized_matmul() {
    let weights = mla_plane(PACKED_IN, NUM_GROUPS, true);

    // Positive control first, so a guard that rejected every quantized
    // projection could not pass this test.
    match MultiLinear::from_weights(&weights, PREFIX, GROUP_SIZE, BITS) {
        Ok(_) => {}
        Err(e) => panic!("honest 4-bit per-head projection must load: {e}"),
    }

    for (group_size, bits, field) in HOSTILE_QUANT_PARAMS {
        let err = match MultiLinear::from_weights(&weights, PREFIX, group_size, bits) {
            Ok(_) => panic!(
                "(group_size {group_size}, bits {bits}) must be refused at load, \
                 not stored for quantized_matmul"
            ),
            Err(e) => e,
        };
        assert!(
            err.contains(field),
            "(group_size {group_size}, bits {bits}) must be blamed on {field}, got: {err}"
        );
        assert!(
            err.contains(PREFIX),
            "the load error must name the offending tensor {PREFIX}, got: {err}"
        );
    }

    // A bf16 projection carries no packing and no `.scales`, so the declared
    // pair is inert on the dense `matmul` path and must not gate the load.
    let mut dense = WeightMap::new();
    let n = (HEADS * OUT * PACKED_IN) as usize;
    dense.insert(
        format!("{PREFIX}.weight"),
        mlxcel_core::from_slice_f32(&vec![0.0f32; n], &[HEADS, OUT, PACKED_IN]),
    );
    match MultiLinear::from_weights(&dense, PREFIX, 0, 0) {
        Ok(_) => {}
        Err(e) => panic!("a non-quantized per-head projection must load with an unset pair: {e}"),
    }
}

/// A minimal config where every layer is an MLA layer (`kda_layers` empty, so
/// `is_linear_layer` is always false) and MoE stacking is inert (`num_experts`
/// 0), so `sanitize_weights` only exercises the `kv_b_proj` decomposition this
/// test targets.
pub(super) fn mla_config(kv_lora_rank: usize) -> KimiLinearConfig {
    KimiLinearConfig {
        model_type: "kimi_linear".to_string(),
        vocab_size: 32,
        hidden_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: 4,
        intermediate_size: 64,
        head_dim: 8,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        linear_attn_config: LinearAttnConfig {
            kda_layers: vec![],
            num_heads: 4,
            head_dim: 8,
            short_conv_kernel_size: 4,
        },
        num_experts: 0,
        moe_intermediate_size: 0,
        kv_lora_rank,
        tie_word_embeddings: true,
        qk_nope_head_dim: Some(4),
        qk_rope_head_dim: Some(4),
        v_head_dim: Some(4),
        mla_use_nope: false,
        num_experts_per_token: 1,
        num_shared_experts: 0,
        moe_router_activation_func: "sigmoid".to_string(),
        moe_renormalize: true,
        routed_scaling_factor: 1.0,
        first_k_dense_replace: 0,
        moe_layer_freq: 1,
        use_grouped_topk: true,
        num_expert_group: 1,
        topk_group: 1,
        quantization: None,
        eos_token_id: Some(serde_json::json!([50, 51])),
    }
}

pub(super) fn hybrid_batching_config() -> KimiLinearConfig {
    let mut config = mla_config(8);
    config.num_hidden_layers = 2;
    config.linear_attn_config.kda_layers = vec![1];
    config
}

pub(super) fn hybrid_batching_weights(config: &KimiLinearConfig) -> WeightMap {
    let mut weights = WeightMap::new();
    let mut seed = 2_572u32;
    let mut put = |name: String, shape: &[i32]| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let count = shape.iter().product::<i32>() as usize;
        let values: Vec<_> = (0..count)
            .map(|index| {
                let value = ((index as u32 * 37 + seed) % 101) as f32 - 50.0;
                value * 0.002
            })
            .collect();
        weights.insert(name, mlxcel_core::from_slice_f32(&values, shape));
    };
    let hidden = config.hidden_size as i32;
    let intermediate = config.intermediate_size as i32;
    put(
        "model.embed_tokens.weight".to_string(),
        &[config.vocab_size as i32, hidden],
    );
    for layer in 0..config.num_hidden_layers {
        let prefix = format!("model.layers.{layer}");
        put(format!("{prefix}.input_layernorm.weight"), &[hidden]);
        put(
            format!("{prefix}.post_attention_layernorm.weight"),
            &[hidden],
        );
        put(
            format!("{prefix}.mlp.gate_proj.weight"),
            &[intermediate, hidden],
        );
        put(
            format!("{prefix}.mlp.up_proj.weight"),
            &[intermediate, hidden],
        );
        put(
            format!("{prefix}.mlp.down_proj.weight"),
            &[hidden, intermediate],
        );
        let attention = format!("{prefix}.self_attn");
        if config.is_linear_layer(layer) {
            let projection = config.delta_projection_dim() as i32;
            let heads = config.delta_num_heads() as i32;
            let head_dim = config.delta_head_dim() as i32;
            for name in ["q_proj", "k_proj", "v_proj"] {
                put(format!("{attention}.{name}.weight"), &[projection, hidden]);
            }
            for name in ["q_conv", "k_conv", "v_conv"] {
                put(
                    format!("{attention}.{name}.conv.weight"),
                    &[
                        projection,
                        config.linear_attn_config.short_conv_kernel_size as i32,
                        1,
                    ],
                );
            }
            put(format!("{attention}.f_a_proj.weight"), &[hidden, hidden]);
            put(
                format!("{attention}.f_b_proj.weight"),
                &[projection, hidden],
            );
            put(format!("{attention}.b_proj.weight"), &[heads, hidden]);
            put(format!("{attention}.g_a_proj.weight"), &[hidden, hidden]);
            put(
                format!("{attention}.g_b_proj.weight"),
                &[projection, hidden],
            );
            put(format!("{attention}.A_log"), &[heads]);
            put(format!("{attention}.dt_bias"), &[heads * head_dim]);
            put(format!("{attention}.o_norm.weight"), &[head_dim]);
            put(format!("{attention}.o_proj.weight"), &[hidden, projection]);
        } else {
            let heads = config.num_attention_heads as i32;
            let q_head = config.q_head_dim() as i32;
            let nope = config.qk_nope() as i32;
            let rope = config.qk_rope() as i32;
            let value = config.v_head() as i32;
            let rank = config.kv_lora_rank as i32;
            put(
                format!("{attention}.q_proj.weight"),
                &[heads * q_head, hidden],
            );
            put(
                format!("{attention}.kv_a_proj_with_mqa.weight"),
                &[rank + rope, hidden],
            );
            put(format!("{attention}.kv_a_layernorm.weight"), &[rank]);
            put(format!("{attention}.embed_q.weight"), &[heads, rank, nope]);
            put(
                format!("{attention}.unembed_out.weight"),
                &[heads, value, rank],
            );
            put(
                format!("{attention}.o_proj.weight"),
                &[hidden, heads * value],
            );
        }
    }
    put("model.norm.weight".to_string(), &[hidden]);
    weights
}

#[test]
fn issue_2572_kimi_linear_native_batched_decode() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let make = || {
        let config = hybrid_batching_config();
        crate::models::pooled_model::Pooled::new(
            KimiLinearModel::from_weights(&hybrid_batching_weights(&config), &config)
                .expect("two-layer KDA/MLA model loads"),
        )
    };
    crate::models::batched_decode_harness::assert_model_owned_multistep_allowing_no_ids(
        make,
        &[0, 3],
    );
    crate::models::batched_decode_harness::assert_model_owned_fresh_and_mixed(make);
}

/// An affine 4-bit `kv_b_proj` for every layer in `config`.
///
/// Honest geometry at `mla_config(16)`: packed_in * 32 == bits * num_groups *
/// group_size (2 * 32 == 4 * 1 * 16), with num_heads 4 and qk_nope_head_dim =
/// v_head_dim = 4 so rows = 4 * 8 = 32.
///
/// The packed plane is UINT32, not a float dtype: `dequantize` rejects any
/// other packed dtype by throwing, and that throw is the uncatchable abort
/// these guards exist to keep out of the forward path. A float fixture here
/// takes the test binary down on the positive control.
fn affine_kv_b_proj_weights(config: &KimiLinearConfig) -> WeightMap {
    let rows = (config.num_attention_heads * (config.qk_nope() + config.v_head())) as i32;
    let mut weights = WeightMap::new();
    for layer_idx in 0..config.num_hidden_layers {
        let prefix = format!("model.layers.{layer_idx}.self_attn.kv_b_proj");
        weights.insert(
            format!("{prefix}.weight"),
            mlxcel_core::zeros(&[rows, 2], mlxcel_core::dtype::UINT32),
        );
        weights.insert(
            format!("{prefix}.scales"),
            mlxcel_core::zeros(&[rows, 1], mlxcel_core::dtype::FLOAT32),
        );
        weights.insert(
            format!("{prefix}.biases"),
            mlxcel_core::zeros(&[rows, 1], mlxcel_core::dtype::FLOAT32),
        );
    }
    weights
}

/// The same plane an mxfp4 / nvfp4 / mxfp8 export ships: `.scales` present,
/// `.biases` absent, because the block-float modes carry no zero points.
fn block_float_kv_b_proj_weights(config: &KimiLinearConfig) -> WeightMap {
    let mut weights = affine_kv_b_proj_weights(config);
    for layer_idx in 0..config.num_hidden_layers {
        weights.remove(&format!(
            "model.layers.{layer_idx}.self_attn.kv_b_proj.biases"
        ));
    }
    weights
}

/// The MLA `kv_b_proj` pair `KimiLinearModel::sanitize_weights` decomposes is
/// solved from `kv_lora_rank` and two tensor axes rather than declared, and
/// every input is untrusted: `kv_lora_rank` comes from `config.json` and the
/// axes from the checkpoint. Before issue #958 the naive arithmetic divided by
/// both without checking them, so a `kv_lora_rank` of 0 panicked on integer
/// division and a solved pair outside anything MLX can describe reached
/// `dequantize`, which crosses the cxx bridge as `UniquePtr<MlxArray>` rather
/// than `Result` and therefore aborts during weight sanitization rather than
/// failing the load.
///
/// This drives the real `KimiLinearModel::sanitize_weights` rather than the
/// shared helper directly, so the guard is exercised where a checkpoint
/// reaches it. The assertions are on the returned `Result`, so a regression
/// fails cleanly here instead of aborting the test binary.
#[test]
fn kimi_linear_sanitize_rejects_a_kv_lora_rank_no_packing_can_describe() {
    // Positive control first, so a guard that rejected every quantized
    // kv_b_proj could not pass this test.
    let honest = mla_config(16);
    let sanitized =
        match KimiLinearModel::sanitize_weights(affine_kv_b_proj_weights(&honest), &honest) {
            Ok(w) => w,
            Err(e) => panic!("an honest quantized kv_b_proj must still sanitize: {e}"),
        };
    assert!(sanitized.contains_key("model.layers.0.self_attn.embed_q.weight"));

    // A zero `kv_lora_rank` is Rust integer division by zero on the very
    // first solve, so it has to be refused before the division rather than
    // after.
    let zero_rank = mla_config(0);
    let err = KimiLinearModel::sanitize_weights(affine_kv_b_proj_weights(&zero_rank), &zero_rank)
        .err()
        .unwrap_or_else(|| panic!("kv_lora_rank 0 must be refused, not divided by"));
    assert!(err.contains("kv_lora_rank"), "unhelpful error: {err}");

    // A large `kv_lora_rank` truncates the solved bit width to 0, which is
    // the divisor MLX would then divide by.
    let wide_rank = mla_config(4096);
    let err = KimiLinearModel::sanitize_weights(affine_kv_b_proj_weights(&wide_rank), &wide_rank)
        .err()
        .unwrap_or_else(|| panic!("a solved bit width of 0 must be refused"));
    assert!(err.contains("bits"), "unhelpful error: {err}");

    // A non-quantized kv_b_proj carries no packing, so the pair is never
    // solved and a `kv_lora_rank` that no packing could describe must not gate
    // it. The tensor is built at `wide_rank`'s own width so it still satisfies
    // the separate shape cross-check below the solve, which would otherwise
    // reject this for an unrelated reason.
    let mut float_only = WeightMap::new();
    let rows = (wide_rank.num_attention_heads * (wide_rank.qk_nope() + wide_rank.v_head())) as i32;
    float_only.insert(
        "model.layers.0.self_attn.kv_b_proj.weight".to_string(),
        mlxcel_core::zeros(
            &[rows, wide_rank.kv_lora_rank as i32],
            mlxcel_core::dtype::FLOAT32,
        ),
    );
    match KimiLinearModel::sanitize_weights(float_only, &wide_rank) {
        Ok(_) => {}
        Err(e) => panic!("a float kv_b_proj must not be gated on quantization params: {e}"),
    }
}

/// Issue #1026: `sanitize_weights` decides `kv_b_proj` is quantized on
/// `.scales` alone, then used to take `.biases` with `.unwrap()`.
///
/// Affine stores zero points; the block-float modes (mxfp4 / nvfp4 / mxfp8) do
/// not, which is exactly what `infer_quantization_mode` keys on. A block-float
/// `kv_b_proj` therefore satisfies the `.scales` gate and arrives at the
/// `.biases` removal with nothing to take, and the `.unwrap()` made that a
/// panic during weight sanitization. In the server that takes the process down
/// rather than rejecting one model load, which is strictly worse than the load
/// error it should be.
///
/// The decomposition below still dequantizes as `"affine"`, so a genuine
/// block-float `kv_b_proj` is not supported either way: what this pins is that
/// it is refused by name instead of unwinding. The assertion is on the returned
/// `Result` and no forward pass runs, so a regression fails cleanly here.
#[test]
fn kimi_linear_sanitize_rejects_a_kv_b_proj_with_scales_and_no_biases() {
    let config = mla_config(16);

    // Positive control first, so a check that rejected every quantized
    // kv_b_proj could not pass this test.
    let sanitized = KimiLinearModel::sanitize_weights(affine_kv_b_proj_weights(&config), &config)
        .expect("a kv_b_proj carrying both planes must still sanitize");
    assert!(sanitized.contains_key("model.layers.0.self_attn.embed_q.weight"));

    let err = KimiLinearModel::sanitize_weights(block_float_kv_b_proj_weights(&config), &config)
        .err()
        .expect("scales with no biases must be refused at load, not unwrapped");
    assert!(
        err.contains("model.layers.0.self_attn.kv_b_proj.biases"),
        "the error must name the key that is missing, got: {err}"
    );
    assert!(
        err.contains("scales but no biases"),
        "the wording must match the other four MLA sanitizers, got: {err}"
    );
}

/// Issue #1026: `MultiLinear::forward` used to pass a hardcoded `"affine"` to
/// `quantized_matmul` while `from_weights` accepted a `.biases`-less plane, so
/// a block-float projection would have reached MLX's `validate_mode_with_type`
/// as affine-with-null-biases and thrown `Biases must be provided for affine
/// quantization`. `quantized_matmul` crosses the cxx bridge as
/// `UniquePtr<MlxArray>` rather than `Result`, so that throw is an uncatchable
/// `std::terminate` at the first MLA forward.
///
/// This branch is reachable today, not merely defended against a future
/// sanitizer change: `sanitize_weights` only dequantizes `kv_b_proj` and
/// inserts `embed_q.weight` / `unembed_out.weight` dense inside its
/// `if weights.contains_key(&kv_b_key)` guard, so a checkpoint that ships no
/// `kv_b_proj.weight` at all skips that block outright and leaves its own
/// pre-decomposed, quantized `embed_q` / `unembed_out` planes untouched;
/// `MlaAttention::from_weights` then hands those planes straight to this
/// loader with `is_quantized == true`. This test drives the loader directly
/// rather than through a full checkpoint fixture, since that is the
/// cheapest way to pin the stored mode against every plane combination
/// without constructing that checkpoint shape end to end.
#[test]
fn kimi_linear_multi_linear_infers_its_quantization_mode_from_the_biases_plane() {
    use mlxcel_core::hardware::{QuantMode, QuantModeSupport, quant_mode_support};

    // Zero points present is the only signal for affine, and it outranks the
    // pair: a `.biases`-carrying plane stays affine at every honest geometry
    // (packed_in * 32 == bits * num_groups * group_size).
    for (packed_in, num_groups, group_size, bits) in [(8, 1, 64, 4), (8, 4, 16, 4), (16, 1, 64, 8)]
    {
        let loaded = MultiLinear::from_weights(
            &mla_plane(packed_in, num_groups, true),
            PREFIX,
            group_size,
            bits,
        )
        .unwrap_or_else(|e| panic!("affine ({group_size}, {bits}) must load: {e}"));
        assert_eq!(loaded.mode, "affine");
        assert_eq!((loaded.group_size, loaded.bits), (group_size, bits));
    }

    // A per-path override stores an affine plane at a width the top-level
    // block does not declare; the width is solved from the shapes (#2356).
    let solved = MultiLinear::from_weights(&mla_plane(16, 1, true), PREFIX, 64, 4)
        .expect("an 8-bit affine plane under a 4-bit default must load");
    assert_eq!((solved.mode, solved.bits), ("affine", 8));

    // With no zero points the shapes name the block-float layout, whatever
    // pair is declared (#4061): 4 words per group of 32 is mxfp4, 8 is mxfp8,
    // 2 per group of 16 is nvfp4.
    for (packed_in, num_groups, expected, group_size, bits) in [
        (8, 2, "mxfp4", 32, 4),
        (8, 1, "mxfp8", 32, 8),
        (8, 4, "nvfp4", 16, 4),
    ] {
        let result =
            MultiLinear::from_weights(&mla_plane(packed_in, num_groups, false), PREFIX, 64, 4);
        let runnable = QuantMode::from_mlx_name(expected).map(quant_mode_support)
            == Some(QuantModeSupport::Native);
        if !runnable {
            // A mode the backend cannot run is refused naming the layer (#1806).
            let err = result.err().expect("a non-runnable mode must be refused");
            assert!(err.contains(PREFIX) && err.contains(expected), "{err}");
            continue;
        }
        let loaded = result.unwrap_or_else(|e| panic!("{expected} must load: {e}"));
        assert_eq!(loaded.mode, expected);
        assert_eq!((loaded.group_size, loaded.bits), (group_size, bits));
        assert!(loaded.biases.is_none());
    }

    // A dense projection never reaches `quantized_matmul`, so the mode is inert
    // there and must not be resolved from a pair the checkpoint does not carry.
    let mut dense = WeightMap::new();
    let n = (HEADS * OUT * PACKED_IN) as usize;
    dense.insert(
        format!("{PREFIX}.weight"),
        mlxcel_core::from_slice_f32(&vec![0.0f32; n], &[HEADS, OUT, PACKED_IN]),
    );
    let loaded = MultiLinear::from_weights(&dense, PREFIX, 0, 0)
        .expect("a non-quantized per-head projection must load with an unset pair");
    assert!(!loaded.is_quantized);
    assert_eq!(loaded.mode, "affine");
}

/// Load `weights` and return the refusal, panicking if the plane loads.
fn refusal(weights: &WeightMap, group_size: i32, bits: i32, case: &str) -> String {
    match MultiLinear::from_weights(weights, PREFIX, group_size, bits) {
        Ok(_) => panic!("{case} must be refused at load, not stored for quantized_matmul"),
        Err(e) => e,
    }
}

/// Issue #4113: `quantized_matmul` indexes `.scales` by head and output row,
/// so a plane with fewer heads than `.weight` reads past the scales buffer on
/// the GPU. The kimi_linear loader (also Kimi K3 and GLM-5 Next) skipped the
/// leading-axes check the core MLA loader carries since #4108.
#[test]
fn kimi_linear_multi_linear_refuses_a_short_scales_leading_axis() {
    let mut weights = mla_plane(PACKED_IN, NUM_GROUPS, true);
    weights.insert(
        format!("{PREFIX}.scales"),
        mlxcel_core::ones(&[HEADS - 1, OUT, NUM_GROUPS], mlxcel_core::dtype::FLOAT32),
    );
    let err = refusal(&weights, GROUP_SIZE, BITS, "a scales plane short one head");
    assert!(err.contains(PREFIX) && err.contains("scales"), "{err}");
}

/// The `.biases` plane is indexed the same way as `.scales` (issue #4113).
#[test]
fn kimi_linear_multi_linear_refuses_a_short_biases_leading_axis() {
    let mut weights = mla_plane(PACKED_IN, NUM_GROUPS, true);
    weights.insert(
        format!("{PREFIX}.biases"),
        mlxcel_core::zeros(&[HEADS, OUT - 1, NUM_GROUPS], mlxcel_core::dtype::FLOAT32),
    );
    let err = refusal(&weights, GROUP_SIZE, BITS, "a biases plane short one row");
    assert!(err.contains(PREFIX) && err.contains("biases"), "{err}");
}

/// MLX refuses a packed plane that is not `uint32` inside `quantized_matmul`,
/// an uncatchable abort at the first MLA forward (issue #4113).
#[test]
fn kimi_linear_multi_linear_refuses_a_packed_weight_that_is_not_uint32() {
    let mut weights = mla_plane(PACKED_IN, NUM_GROUPS, true);
    weights.insert(
        format!("{PREFIX}.weight"),
        mlxcel_core::zeros(&[HEADS, OUT, PACKED_IN], mlxcel_core::dtype::FLOAT32),
    );
    let err = refusal(&weights, GROUP_SIZE, BITS, "a float32 packed weight");
    assert!(err.contains(PREFIX) && err.contains("uint32"), "{err}");
}

/// Three scale groups cannot describe 8 packed words at any loadable width,
/// so MLX's shape check would throw inside `quantized_matmul` (issue #4113).
#[test]
fn kimi_linear_multi_linear_refuses_a_packed_width_the_scales_do_not_describe() {
    let weights = mla_plane(PACKED_IN, 3, true);
    let err = refusal(&weights, GROUP_SIZE, BITS, "a packed/scales width mismatch");
    assert!(err.contains(PREFIX), "{err}");
}

/// A bias-free plane is block-float, whose scales MLX requires to be `uint8`;
/// float scales throw "Scale type must be uint8" at the first forward (#4113).
#[test]
fn kimi_linear_multi_linear_refuses_a_bias_free_plane_with_float_scales() {
    let mut weights = mla_plane(8, 2, false);
    weights.insert(
        format!("{PREFIX}.scales"),
        mlxcel_core::ones(&[HEADS, OUT, 2], mlxcel_core::dtype::FLOAT32),
    );
    let err = refusal(&weights, 32, 4, "a bias-free plane with float32 scales");
    assert!(err.contains(PREFIX) && err.contains("uint8"), "{err}");
}

/// MLX has block-float kernels only for mxfp4, nvfp4 and mxfp8; 12 packed
/// words per scale group names none of them (issue #4113).
#[test]
fn kimi_linear_multi_linear_refuses_a_bias_free_plane_with_no_block_float_layout() {
    let weights = mla_plane(12, 1, false);
    let err = refusal(&weights, 32, 4, "a bias-free plane naming no layout");
    assert!(err.contains(PREFIX) && err.contains("block-float"), "{err}");
}

/// Positive control for the refusals above: an honest affine 4-bit plane and
/// an honest bias-free mxfp4 plane load and run a forward pass through
/// `quantized_matmul`, so the delegation did not refuse real checkpoints.
#[test]
fn kimi_linear_multi_linear_honest_quantized_planes_load_and_run_forward() {
    use mlxcel_core::hardware::{QuantMode, QuantModeSupport, quant_mode_support};
    let _guard = crate::models::embedding_test_support::mlx_test_guard();

    let mut cases = vec![(
        "affine",
        mla_plane(PACKED_IN, NUM_GROUPS, true),
        GROUP_SIZE,
        BITS,
    )];
    if quant_mode_support(QuantMode::Mxfp4) == QuantModeSupport::Native {
        cases.push(("mxfp4", mla_plane(8, 2, false), 32, 4));
    }
    for (expected, weights, group_size, bits) in cases {
        let layer = MultiLinear::from_weights(&weights, PREFIX, group_size, bits)
            .unwrap_or_else(|e| panic!("an honest {expected} plane must load: {e}"));
        assert!(layer.is_quantized);
        assert_eq!(layer.mode, expected);

        // 8 packed uint32 words at 4 bits unpack to 64 input columns.
        let input = 8 * 32 / bits;
        let x = mlxcel_core::from_slice_f32(
            &vec![1.0f32; (HEADS * input) as usize],
            &[1, HEADS, 1, input],
        );
        let out = layer.forward(&x, true);
        mlxcel_core::eval(&out);
        assert_eq!(mlxcel_core::array_shape(&out), vec![1, HEADS, 1, OUT]);
        assert!(
            array_to_vec_f32(&out).iter().all(|v| v.is_finite()),
            "{expected} forward must produce finite values"
        );
    }
}

fn mixed_kimi_caches() -> Vec<KimiLinearCache> {
    vec![
        KimiLinearCache::Delta(KimiDeltaCache::new()),
        KimiLinearCache::MLA(mlxcel_core::layers::KVCache::new()),
    ]
}

/// KimiLinear resets its model-owned Delta and MLA state whenever a
/// multi-token forward arrives without a sequence id, which keeps two
/// unrelated cache-less forwards isolated. A no-ID caller must therefore not
/// split one prompt across multiple forwards because each piece after the
/// first would discard the recurrent state built by its predecessors.
#[test]
fn kimi_linear_loaded_model_opts_out_of_chunked_prefill() {
    use mlxcel_core::generate::LanguageModel;

    let mut config = mla_config(16);
    config.num_hidden_layers = 0;

    let mut weights = WeightMap::new();
    weights.insert(
        "model.embed_tokens.weight".to_string(),
        mlxcel_core::zeros(&[32, 32], mlxcel_core::dtype::FLOAT32),
    );
    weights.insert(
        "model.norm.weight".to_string(),
        mlxcel_core::zeros(&[32], mlxcel_core::dtype::FLOAT32),
    );

    let model = KimiLinearModel::from_weights(&weights, &config).expect("tiny model loads");
    let language_model: &dyn LanguageModel = &model;
    assert!(
        !language_model.supports_chunked_prefill(),
        "a no-ID chunked prefill would discard the recurrent state built by every chunk but the last"
    );
}

#[test]
fn kimi_linear_eos_token_ids_come_from_config_metadata() {
    let config = mla_config(16);

    assert_eq!(
        crate::models::parse_optional_eos_token_ids(&config.eos_token_id),
        vec![50, 51]
    );
}

#[test]
fn kimi_linear_model_owned_sequence_state_preserves_greedy_decode_cache() {
    let state = ModelOwnedSequenceState::new(mixed_kimi_caches());
    let seq = SequenceId::from_raw(1220);

    state.prepare_sequence_state(seq, mixed_kimi_caches());
    state
        .with_existing_sequence_state(seq, |caches| match &mut caches[0] {
            KimiLinearCache::Delta(cache) => {
                cache.q_conv_state =
                    Some(mlxcel_core::zeros(&[1, 3, 8], mlxcel_core::dtype::FLOAT32));
                cache.advance(1);
            }
            KimiLinearCache::MLA(_) => panic!("expected Delta cache"),
        })
        .expect("prepared KimiLinear sequence must exist");

    state
        .with_existing_sequence_state(seq, |caches| match &mut caches[0] {
            KimiLinearCache::Delta(cache) => {
                assert!(
                    cache.q_conv_state.is_some(),
                    "decode must see the cache populated by the previous token"
                );
                assert_eq!(cache.offset, 1);
                cache.ssm_state = Some(mlxcel_core::zeros(
                    &[1, 2, 4, 8],
                    mlxcel_core::dtype::FLOAT32,
                ));
                cache.advance(1);
            }
            KimiLinearCache::MLA(_) => panic!("expected Delta cache"),
        })
        .expect("prepared KimiLinear sequence must still exist");

    state
        .with_existing_sequence_state(seq, |caches| match &caches[0] {
            KimiLinearCache::Delta(cache) => {
                assert!(
                    cache.ssm_state.is_some(),
                    "cache writes must survive across consecutive greedy steps"
                );
                assert_eq!(cache.offset, 2);
            }
            KimiLinearCache::MLA(_) => panic!("expected Delta cache"),
        })
        .expect("prepared KimiLinear sequence must still exist");
}

#[test]
fn kimi_linear_model_owned_sequence_state_refuses_missing_sequence_id() {
    let state = ModelOwnedSequenceState::new(mixed_kimi_caches());
    let seq = SequenceId::from_raw(1220);

    let err = state
        .with_existing_sequence_state(seq, |_| {})
        .expect_err("unprepared KimiLinear sequence must fail closed");

    assert!(err.contains("missing model-owned sequence state"));
}

crate::models::last_row_logits_harness::last_row_case!(kimi_linear_last_row_logits, || {
    let config = hybrid_batching_config();
    crate::models::pooled_model::Pooled::new(
        KimiLinearModel::from_weights(&hybrid_batching_weights(&config), &config)
            .expect("two-layer KDA/MLA model loads"),
    )
});

#[test]
fn issue_3327_kimi_linear_snapshot_round_trip_16_tokens_bit_exact() {
    use mlxcel_core::cache::SequenceStateBackend;

    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let config = hybrid_batching_config();
    let model = KimiLinearModel::from_weights(&hybrid_batching_weights(&config), &config)
        .expect("two-layer KDA/MLA model loads");
    assert_eq!(
        model.sequence_state_layout().backend,
        SequenceStateBackend::SchedulerOwned
    );
    let pooled = crate::models::pooled_model::Pooled::new(model);
    let prompt_a = mlxcel_core::from_slice_i32(&[1, 2, 3, 4], &[1, 4]);
    let prompt_b = mlxcel_core::from_slice_i32(&[5, 6, 7, 8], &[1, 4]);
    let decode16: Vec<i32> = (0..16).map(|i| (i % 15) + 1).collect();

    let seq_cold = SequenceId::from_raw(332721);
    let seq_src = SequenceId::from_raw(332722);
    let seq_dst = SequenceId::from_raw(332723);
    for seq in [seq_cold, seq_src, seq_dst] {
        pooled.prepare_sequence_state(seq);
    }

    let _ = pooled.forward_with_sequence_id(&prompt_a, Some(seq_cold), &mut [], None);
    let _ = pooled.forward_with_sequence_id(&prompt_b, Some(seq_cold), &mut [], None);
    let cold_bytes: Vec<Vec<u8>> = decode16
        .iter()
        .map(|&tok| {
            let id = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
            let out = pooled.forward_with_sequence_id(&id, Some(seq_cold), &mut [], None);
            mlxcel_core::eval(&out);
            mlxcel_core::array_to_raw_bytes(&out)
        })
        .collect();

    let _ = pooled.forward_with_sequence_id(&prompt_a, Some(seq_src), &mut [], None);
    let _ = pooled.forward_with_sequence_id(&prompt_b, Some(seq_src), &mut [], None);
    let snap = pooled
        .snapshot_sequence_state(seq_src, 8)
        .expect("kimi_linear snapshot");
    pooled
        .restore_sequence_state(seq_dst, &snap)
        .expect("kimi_linear restore");

    for (step, (&tok, want)) in decode16.iter().zip(&cold_bytes).enumerate() {
        let id = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        let out = pooled.forward_with_sequence_id(&id, Some(seq_dst), &mut [], None);
        mlxcel_core::eval(&out);
        assert_eq!(
            mlxcel_core::array_to_raw_bytes(&out),
            *want,
            "kimi_linear decode step {step} differs after snapshot restore"
        );
    }
}
