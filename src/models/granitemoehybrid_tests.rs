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

//! Unit tests for Granite 4.x (`granitemoehybrid`) config parsing and the
//! config-derived geometry.
//!
//! These cover the checkpoint-free surface: that the `granitemoehybrid`
//! `config.json` deserializes into `ModelArgs` with the four Granite multipliers,
//! that the `layer_types` interleave classifies Mamba vs attention layers, that
//! `use_moe` follows `num_local_experts`, that the NoPE flag disables RoPE, that
//! the Mamba2 inner dimensions and the `conv_dim` / `projection_size`
//! derivations match the reference, and that the EOS default is the Granite
//! `<|end_of_text|>` id (100257). The numeric correctness of the interleaved
//! SSM + attention hybrid is validated end-to-end against the real
//! `mlx-community/granite-4.0-h-350m-4bit` checkpoint and is not exercised here
//! (no Metal device is assumed in unit tests).

use super::granitemoehybrid::{FeedForward, GraniteMoeHybridMoE, ModelArgs, build_feed_forward};
use crate::models::switch_layers::{
    HONEST_EXPERT_GROUP_SIZE, insert_honest_affine_swiglu_experts, moe_weighted_sum,
};
use mlxcel_core::weights::WeightMap;

fn values(len: usize, start: f32, step: f32) -> Vec<f32> {
    (0..len).map(|idx| start + idx as f32 * step).collect()
}

fn insert_tensor(weights: &mut WeightMap, name: &str, values: Vec<f32>, shape: &[i32]) {
    weights.insert(
        name.to_string(),
        mlxcel_core::from_slice_f32(&values, shape),
    );
}

/// A trimmed `granite-4.0-h-350m` config (the dense-MLP hybrid). Values mirror
/// the real checkpoint, including the full 32-entry `layer_types` interleave.
const GRANITE_4_350M_CONFIG: &str = r#"{
    "model_type": "granitemoehybrid",
    "attention_bias": false,
    "attention_multiplier": 0.015625,
    "embedding_multiplier": 12,
    "eos_token_id": 100257,
    "hidden_size": 768,
    "intermediate_size": 2048,
    "logits_scaling": 3,
    "layer_types": [
        "mamba", "mamba", "mamba", "mamba", "mamba", "mamba", "mamba", "mamba",
        "mamba", "mamba", "attention", "mamba", "mamba", "attention", "mamba",
        "mamba", "mamba", "attention", "mamba", "mamba", "mamba", "mamba",
        "mamba", "mamba", "mamba", "mamba", "mamba", "attention", "mamba",
        "mamba", "mamba", "mamba"
    ],
    "mamba_conv_bias": true,
    "mamba_d_conv": 4,
    "mamba_d_head": 32,
    "mamba_d_state": 128,
    "mamba_n_groups": 1,
    "mamba_n_heads": 48,
    "mamba_proj_bias": false,
    "max_position_embeddings": 32768,
    "num_attention_heads": 12,
    "num_experts_per_tok": 0,
    "num_hidden_layers": 32,
    "num_key_value_heads": 4,
    "num_local_experts": 0,
    "position_embedding_type": "nope",
    "residual_multiplier": 0.246,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000,
    "shared_intermediate_size": 2048,
    "tie_word_embeddings": true,
    "vocab_size": 100352,
    "quantization": { "group_size": 64, "bits": 4 }
}"#;

#[test]
fn granite_hybrid_config_parses_scalar_multipliers() {
    let args: ModelArgs = serde_json::from_str(GRANITE_4_350M_CONFIG).expect("parse config");
    assert_eq!(args.model_type, "granitemoehybrid");
    assert_eq!(args.embedding_multiplier, 12.0);
    assert_eq!(args.attention_multiplier, 0.015625);
    assert_eq!(args.residual_multiplier, 0.246);
    assert_eq!(args.logits_scaling, 3.0);
    assert!(args.tie_word_embeddings);
}

#[test]
fn granite_hybrid_layer_types_interleave() {
    let args: ModelArgs = serde_json::from_str(GRANITE_4_350M_CONFIG).expect("parse config");

    // The 350m checkpoint places attention at layers 10, 13, 17, 27; the rest
    // are Mamba (28 Mamba + 4 attention).
    let attention_layers: Vec<usize> = (0..args.num_hidden_layers)
        .filter(|&i| !args.is_mamba_layer(i))
        .collect();
    assert_eq!(attention_layers, vec![10, 13, 17, 27]);

    assert!(args.is_mamba_layer(0));
    assert!(!args.is_mamba_layer(10));
    assert!(!args.is_mamba_layer(27));
    assert!(args.is_mamba_layer(31));
}

#[test]
fn granite_hybrid_use_moe_follows_num_local_experts() {
    // num_local_experts == 0 -> dense MLP mode.
    let dense: ModelArgs = serde_json::from_str(GRANITE_4_350M_CONFIG).expect("parse config");
    assert!(!dense.use_moe());

    // A positive expert count switches on the MoE feed-forward.
    let moe_cfg = GRANITE_4_350M_CONFIG
        .replace("\"num_experts_per_tok\": 0,", "\"num_experts_per_tok\": 8,")
        .replace("\"num_local_experts\": 0,", "\"num_local_experts\": 64,");
    let moe: ModelArgs = serde_json::from_str(&moe_cfg).expect("parse moe config");
    assert!(moe.use_moe());
    assert_eq!(moe.num_local_experts, 64);
    assert_eq!(moe.num_experts_per_tok, 8);
}

#[test]
fn granite_hybrid_nope_disables_rope() {
    // position_embedding_type == "nope" -> no RoPE.
    let nope: ModelArgs = serde_json::from_str(GRANITE_4_350M_CONFIG).expect("parse config");
    assert_eq!(nope.position_embedding_type, "nope");
    assert!(!nope.use_rope());

    // An explicit "rope" re-enables it.
    let rope_cfg = GRANITE_4_350M_CONFIG.replace(
        "\"position_embedding_type\": \"nope\",",
        "\"position_embedding_type\": \"rope\",",
    );
    let rope: ModelArgs = serde_json::from_str(&rope_cfg).expect("parse rope config");
    assert!(rope.use_rope());
}

#[test]
fn granite_hybrid_head_dim_and_mamba_dims() {
    let args: ModelArgs = serde_json::from_str(GRANITE_4_350M_CONFIG).expect("parse config");

    // Attention head_dim = hidden_size / num_attention_heads = 768 / 12 = 64.
    assert_eq!(args.head_dim(), 64);

    // Mamba inner width = mamba_n_heads * mamba_d_head = 48 * 32 = 1536.
    assert_eq!(args.mamba_intermediate(), 1536);
    assert_eq!(args.mamba_n_heads, 48);
    assert_eq!(args.mamba_d_head, 32);
    assert_eq!(args.mamba_d_state, 128);
    assert_eq!(args.mamba_d_conv, 4);
    assert_eq!(args.mamba_n_groups, 1);
    assert!(args.mamba_conv_bias);
}

#[test]
fn granite_hybrid_conv_and_projection_derivations() {
    let args: ModelArgs = serde_json::from_str(GRANITE_4_350M_CONFIG).expect("parse config");

    // conv_dim = mamba_intermediate + 2 * n_groups * d_state = 1536 + 2*1*128.
    assert_eq!(args.conv_dim(), 1792);
    assert_eq!(
        args.conv_dim(),
        args.mamba_intermediate() + 2 * args.mamba_n_groups * args.mamba_d_state
    );

    // projection_size = mamba_intermediate + conv_dim + mamba_n_heads.
    assert_eq!(args.projection_size(), 1536 + 1792 + 48);
    assert_eq!(args.projection_size(), 3376);
}

#[test]
fn granite_hybrid_time_step_limit_defaults_to_no_clamp() {
    // Granite passes no explicit limit, so `dt` is not clamped: transformers'
    // `GraniteMoeHybridConfig.time_step_limit` and `mamba_ssm` `Mamba2`'s
    // `dt_limit` both default to `(0, inf)`. mlx-lm uses `(0.001, 100.0)`.
    let args: ModelArgs = serde_json::from_str(GRANITE_4_350M_CONFIG).expect("parse config");
    assert_eq!(args.time_step_limit, (0.0, f32::INFINITY));
}

#[test]
fn granite_hybrid_declared_time_step_limit_is_read() {
    let mut config: serde_json::Value = serde_json::from_str(GRANITE_4_350M_CONFIG).unwrap();
    for (declared, want) in [
        (serde_json::json!([0.001, 100.0]), (0.001, 100.0)),
        (serde_json::json!([0.0, "Infinity"]), (0.0, f32::INFINITY)),
        (serde_json::json!([0.0, null]), (0.0, f32::INFINITY)),
        (
            serde_json::json!([0.0, {"__float__": "Infinity"}]),
            (0.0, f32::INFINITY),
        ),
        (serde_json::json!([0.0, "1e38"]), (0.0, 1e38)),
    ] {
        config["time_step_limit"] = declared;
        let args: ModelArgs = serde_json::from_value(config.clone()).expect("parse config");
        assert_eq!(args.time_step_limit, want);
    }
    for malformed in [
        serde_json::json!([]),
        serde_json::json!([0.1]),
        serde_json::json!([0.0, 1.0, 2.0]),
        serde_json::json!([0.0, "fast"]),
        serde_json::json!([null, 100.0]),
        serde_json::json!([0.0, true]),
    ] {
        config["time_step_limit"] = malformed.clone();
        let parsed: Result<ModelArgs, _> = serde_json::from_value(config.clone());
        assert!(parsed.is_err(), "{malformed} must be refused");
    }
}

#[test]
fn granite_hybrid_eos_token_id_scalar_and_missing() {
    // Scalar form (the 350m checkpoint ships eos_token_id == 100257).
    let scalar: ModelArgs = serde_json::from_str(GRANITE_4_350M_CONFIG).expect("parse config");
    assert_eq!(scalar.eos_token_ids(), vec![100257]);

    // Missing -> default to the Granite `<|end_of_text|>` id (100257).
    let no_eos = GRANITE_4_350M_CONFIG.replace("\"eos_token_id\": 100257,", "");
    let missing: ModelArgs = serde_json::from_str(&no_eos).expect("parse no-eos config");
    assert_eq!(missing.eos_token_ids(), vec![100257]);
}

#[test]
fn granite_hybrid_quantization_read_from_config() {
    let args: ModelArgs = serde_json::from_str(GRANITE_4_350M_CONFIG).expect("parse config");
    assert_eq!(args.group_size(), 64);
    assert_eq!(args.bits(), 4);

    // Dropping the quantization block falls back to the defaults.
    let no_quant = GRANITE_4_350M_CONFIG.replace(
        ",\n    \"quantization\": { \"group_size\": 64, \"bits\": 4 }",
        "",
    );
    let bf16: ModelArgs = serde_json::from_str(&no_quant).expect("parse unquantized config");
    assert!(bf16.quantization.is_none());
    assert_eq!(bf16.group_size(), 64);
    assert_eq!(bf16.bits(), 4);
}

/// Hidden width of the fused-kernel geometry below: one quantization group per
/// input row, so one token carries 64 elements. Reuses the honest affine 4-bit
/// expert triple the Qwen3MoE fused-geometry tests use (issue #1884).
const FUSED_HIDDEN: i32 = HONEST_EXPERT_GROUP_SIZE;
const FUSED_EXPERTS: i32 = 2;

/// A granite `GraniteMoeHybridMoE` over two honest affine 4-bit bf16 experts of
/// intermediate width `dff`, loaded through the family's own `build_feed_forward`,
/// so the fused-kernel decision under test runs on the exact type and stored
/// triple a converted granite-4.0-h checkpoint produces.
fn fused_moe_block() -> GraniteMoeHybridMoE {
    let mut weights = WeightMap::new();
    insert_honest_affine_swiglu_experts(
        &mut weights,
        "model.layers.0.block_sparse_moe.switch_mlp",
        FUSED_EXPERTS,
        FUSED_HIDDEN,
        FUSED_HIDDEN,
    );
    // A non-quantized router and shared expert, so the declared pair can only
    // reach the routed experts.
    insert_tensor(
        &mut weights,
        "model.layers.0.block_sparse_moe.router.layer.weight",
        values((FUSED_EXPERTS * FUSED_HIDDEN) as usize, -0.2, 0.004),
        &[FUSED_EXPERTS, FUSED_HIDDEN],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.shared_mlp.input_linear.weight",
        values((2 * FUSED_HIDDEN * FUSED_HIDDEN) as usize, 0.01, 0.002),
        &[2 * FUSED_HIDDEN, FUSED_HIDDEN],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.shared_mlp.output_linear.weight",
        values((FUSED_HIDDEN * FUSED_HIDDEN) as usize, 0.02, 0.002),
        &[FUSED_HIDDEN, FUSED_HIDDEN],
    );
    let args: ModelArgs = serde_json::from_value(serde_json::json!({
        "model_type": "granitemoehybrid",
        "vocab_size": 8,
        "hidden_size": FUSED_HIDDEN,
        "intermediate_size": FUSED_HIDDEN,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "rms_norm_eps": 1e-5,
        "embedding_multiplier": 1.0,
        "attention_multiplier": 1.0,
        "logits_scaling": 1.0,
        "residual_multiplier": 1.0,
        "layer_types": ["attention"],
        "num_local_experts": FUSED_EXPERTS,
        "num_experts_per_tok": FUSED_EXPERTS,
        "shared_intermediate_size": FUSED_HIDDEN,
        "quantization": { "group_size": 64, "bits": 4 },
    }))
    .expect("fused-geometry granite config must parse");
    let ff = build_feed_forward(&weights, &args, "model.layers.0")
        .expect("honest affine 4-bit granite experts must load");
    match ff {
        FeedForward::Moe { moe, .. } => moe,
        _ => panic!("num_local_experts 2 must build the MoE feed-forward"),
    }
}

/// Before issue #2245 granite's `block_sparse_moe` never called
/// `forward_fused_kernel`, so the fused single-token MoE kernel (#268) never
/// ran for the family and every decode step paid the `gather_qmm` fallback
/// (25.4% of decode GPU time on gfx1151, per the #2061 profile). The kernel
/// must decline nothing on an honest affine 4-bit expert triple of dff 64 and
/// compute the `forward` + `moe_weighted_sum` function within the tolerance
/// that test pins. It launches the kernel, which on a backend without a port
/// refuses across the bridge, so it runs only when
/// `fused_moe_kernels_available()` says both ports exist.
#[test]
fn granite_hybrid_fused_kernel_matches_the_gather_path_at_one_token() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !mlxcel_core::fused_moe_kernels_available() {
        eprintln!("skipping: this backend has no fused MoE kernel port (#1803)");
        return;
    }
    let moe = fused_moe_block();
    let x = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(
            &values(FUSED_HIDDEN as usize, -0.4, 0.0125),
            &[1, FUSED_HIDDEN],
        ),
        mlxcel_core::dtype::BFLOAT16,
    );
    let indices = mlxcel_core::from_slice_i32(&[0, 1], &[1, FUSED_EXPERTS]);
    let scores = mlxcel_core::from_slice_f32(&[0.25, 0.75], &[1, FUSED_EXPERTS]);

    let fused = moe
        .switch_mlp
        .forward_fused_kernel(&x, &indices, &scores)
        .expect("honest affine 4-bit experts of dff 64 must dispatch the fused kernel");
    let fused = mlxcel_core::reshape(&fused, &[1, FUSED_HIDDEN]);
    let gathered = moe_weighted_sum(
        &moe.switch_mlp.forward(&x, &indices),
        &scores,
        mlxcel_core::dtype::BFLOAT16,
    );
    // A structural check, not a numeric parity bound (that lives in
    // `fused_moe_parity_tests`): swapped planes or a dropped expert land near
    // 1, the bf16 quantized jitter between the two paths two orders lower.
    let fused = mlxcel_core::utils::array_to_vec_f32(&mlxcel_core::astype(
        &fused,
        mlxcel_core::dtype::FLOAT32,
    ));
    let gathered = mlxcel_core::utils::array_to_vec_f32(&mlxcel_core::astype(
        &gathered,
        mlxcel_core::dtype::FLOAT32,
    ));
    let diff_sq: f64 = fused
        .iter()
        .zip(&gathered)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum();
    let ref_sq: f64 = gathered.iter().map(|b| f64::from(*b).powi(2)).sum();
    let nrms = (diff_sq / ref_sq.max(1e-20)).sqrt();
    assert!(
        fused.iter().all(|v| v.is_finite()) && nrms < 0.1,
        "the fused kernel must compute the gather path's function: nrms {nrms:e}"
    );
}

/// The two candidate outputs of one granite MoE step at one token: the fused
/// kernel's and the gather path's, computed from the block's own router so
/// they use the exact indices and scores `forward_routed` hands either path.
/// Also returns the input. `None` when this backend has no fused MoE port.
fn one_token_routing_candidates(
    moe: &GraniteMoeHybridMoE,
) -> Option<(
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    Vec<f32>,
    Vec<f32>,
)> {
    if !mlxcel_core::fused_moe_kernels_available() {
        eprintln!("skipping: this backend has no fused MoE kernel port (#1803)");
        return None;
    }
    let x = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(
            &values(FUSED_HIDDEN as usize, -0.4, 0.0125),
            &[1, FUSED_HIDDEN],
        ),
        mlxcel_core::dtype::BFLOAT16,
    );

    let logits = moe.router.forward(&x);
    let kth = 0; // two experts, top_k 2: every expert is routed
    let indices = mlxcel_core::argpartition(&logits, kth, -1);
    let indices_shape = mlxcel_core::array_shape(&indices);
    let topk_indices =
        mlxcel_core::slice(&indices, &[0, kth], &[indices_shape[0], indices_shape[1]]);
    let topk_logits = mlxcel_core::take_along_axis(&logits, &topk_indices, -1);
    let topk_logits = mlxcel_core::astype(&topk_logits, mlxcel_core::dtype::FLOAT32);
    let scores = mlxcel_core::softmax(&topk_logits, -1);

    let fused = moe
        .switch_mlp
        .forward_fused_kernel(&x, &topk_indices, &scores)
        .expect("honest affine 4-bit experts of dff 64 must dispatch the fused kernel");
    let fused = mlxcel_core::reshape(&fused, &[1, FUSED_HIDDEN]);
    let gathered = moe_weighted_sum(
        &moe.switch_mlp.forward(&x, &topk_indices),
        &scores,
        mlxcel_core::dtype::BFLOAT16,
    );
    let fused = to_f32_vec(&fused);
    let gathered = to_f32_vec(&gathered);
    assert!(
        fused.iter().zip(&gathered).any(|(a, b)| a != b),
        "the two candidates must differ for this geometry, so a bit-exact match \
         against one of them is a routing check"
    );
    Some((x, fused, gathered))
}

fn to_f32_vec(a: &mlxcel_core::MlxArray) -> Vec<f32> {
    mlxcel_core::utils::array_to_vec_f32(&mlxcel_core::astype(a, mlxcel_core::dtype::FLOAT32))
}

/// Reproduction for issue #2245, restructured for issue #2492. Before #2245
/// `GraniteMoeHybridMoE::forward` always took the `SwitchGLU::forward` +
/// `moe_weighted_sum` gather path, so the fused single-token decode kernel
/// never ran for the family. With the fused arm selected, the routed forward
/// must return exactly the fused-kernel computation (bit for bit, since it IS
/// that computation) and not the gather computation. The arm is forced here
/// rather than read from `MLXCEL_FUSED_MOE`, so the fused routing stays pinned
/// on every device with a kernel port even when the environment switches the
/// kernel off, instead of the test skipping.
#[test]
fn granite_hybrid_fused_arm_routes_one_token_through_the_fused_kernel() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let moe = fused_moe_block();
    let Some((x, fused, _)) = one_token_routing_candidates(&moe) else {
        return;
    };
    let routed = to_f32_vec(&moe.forward_routed(&x, true));
    assert!(
        routed.iter().zip(&fused).all(|(a, b)| a == b),
        "the fused arm must take the fused kernel path, not the gather path"
    );
}

/// The other arm of the same step: with the fused arm declined, the routed
/// forward is exactly the gather computation.
#[test]
fn granite_hybrid_gather_arm_routes_one_token_through_the_gather_path() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let moe = fused_moe_block();
    let Some((x, _, gathered)) = one_token_routing_candidates(&moe) else {
        return;
    };
    let routed = to_f32_vec(&moe.forward_routed(&x, false));
    assert!(
        routed.iter().zip(&gathered).all(|(a, b)| a == b),
        "the gather arm must take the gather path, not the fused kernel"
    );
}

/// The production `forward` takes the arm the `MLXCEL_FUSED_MOE` gate selects:
/// bit-exact with the fused candidate under the default, and with the gather
/// candidate when the environment switches the kernel off, so the routing the
/// #2245 fix added stays pinned without skipping under either setting.
#[test]
fn granite_hybrid_forward_follows_the_fused_moe_gate() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let moe = fused_moe_block();
    let Some((x, fused, gathered)) = one_token_routing_candidates(&moe) else {
        return;
    };
    let expected = if crate::models::switch_layers::fused_moe_enabled() {
        &fused
    } else {
        &gathered
    };
    let routed = to_f32_vec(&moe.forward(&x));
    assert!(
        routed.iter().zip(expected).all(|(a, b)| a == b),
        "the production forward must take the path the MLXCEL_FUSED_MOE gate selects"
    );
}

/// Regression for the `slice_update`-is-functional footgun: `inject_at_positions`
/// MUST write the visual features into `h` at the image-token positions. A
/// dropped `slice_update` return leaves the image slots zero and silently makes
/// the VLM blind (Granite 4 Vision #541). Runs on the default device.
#[test]
fn inject_at_positions_writes_features_into_hidden_state() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use super::granitemoehybrid::inject_at_positions;

    let (seq, hidden) = (5i32, 4i32);
    // Image slots start zeroed, exactly as `get_input_embeddings` produces them.
    let h = mlxcel_core::zeros(&[1, seq, hidden], mlxcel_core::dtype::FLOAT32);
    // Image tokens occupy positions 1, 2, 3 (a contiguous single-image run).
    let mask = mlxcel_core::from_slice_i32(&[0, 1, 1, 1, 0], &[1, seq]);
    // Three feature rows, each a distinct non-zero constant.
    let feats = mlxcel_core::from_slice_f32(
        &[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0],
        &[3, hidden],
    );

    let out = inject_at_positions(&h, &mask, &feats);
    mlxcel_core::eval(&out);
    let val = |pos: i32, col: i32| {
        let c = mlxcel_core::slice(&out, &[0, pos, col], &[1, pos + 1, col + 1]);
        mlxcel_core::eval(&c);
        mlxcel_core::item_f32(&c)
    };

    // Non-image positions stay zero; image positions carry their feature row.
    assert_eq!(val(0, 0), 0.0, "non-image position must be untouched");
    assert_eq!(
        val(1, 0),
        1.0,
        "image position 1 must receive feature row 0"
    );
    assert_eq!(
        val(2, 2),
        2.0,
        "image position 2 must receive feature row 1"
    );
    assert_eq!(
        val(3, 3),
        3.0,
        "image position 3 must receive feature row 2"
    );
    assert_eq!(val(4, 0), 0.0, "non-image position must be untouched");
}

// transformers 5 nests `rope_theta` under `rope_parameters` and drops the flat
// key (#2384, ml-explore/mlx-lm#1605). The lift runs at deserialization, so
// every parse site (`special.rs`, the Granite 4 Vision text tower) inherits it.

fn granite_transformers5_config(rope_parameters: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "model_type": "granitemoehybrid",
        "vocab_size": 8,
        "hidden_size": 4,
        "intermediate_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "embedding_multiplier": 12.0,
        "attention_multiplier": 0.0078125,
        "logits_scaling": 4.0,
        "residual_multiplier": 0.22,
        "layer_types": ["mamba", "attention"],
        "position_embedding_type": "rope",
        "rope_parameters": rope_parameters,
    })
}

#[test]
fn granite_nested_rope_parameters_theta_is_read_at_deserialization() {
    let args: ModelArgs = serde_json::from_value(granite_transformers5_config(serde_json::json!({
        "rope_theta": 10000000,
        "rope_type": "default"
    })))
    .unwrap();
    assert_eq!(args.rope_theta, 10_000_000.0);
}

#[test]
fn granite_nested_yarn_rope_type_still_lifts_theta() {
    // GraniteMoeHybrid has no `rope_scaling` (upstream passes `None` to
    // `initialize_rope`), so the lifted `rope_scaling` key is ignored and
    // only the base reaches the model.
    let args: ModelArgs = serde_json::from_value(granite_transformers5_config(serde_json::json!({
        "rope_theta": 10000000,
        "rope_type": "yarn",
        "factor": 4.0
    })))
    .unwrap();
    assert_eq!(args.rope_theta, 10_000_000.0);
}

#[test]
fn granite_nested_rope_theta_wins_over_the_flat_one() {
    let mut config = granite_transformers5_config(serde_json::json!({
        "rope_theta": 10000000,
        "rope_type": "default"
    }));
    config["rope_theta"] = serde_json::json!(500_000);
    let args: ModelArgs = serde_json::from_value(config).unwrap();
    assert_eq!(args.rope_theta, 10_000_000.0);
}

pub(crate) fn batching_model() -> super::granitemoehybrid::GraniteMoeHybridModel {
    batching_model_with_rope(true)
}

fn batching_model_with_rope(rope: bool) -> super::granitemoehybrid::GraniteMoeHybridModel {
    batching_model_with(rope, |_, _| {})
}

/// The batching fixture with `edit` applied to its config and weights before
/// loading.
fn batching_model_with(
    rope: bool,
    edit: impl FnOnce(&mut ModelArgs, &mut WeightMap),
) -> super::granitemoehybrid::GraniteMoeHybridModel {
    use crate::models::embedding_test_support::Rng;
    use mlxcel_core::dtype;
    let mut config:ModelArgs=serde_json::from_value(serde_json::json!({"model_type":"granitemoehybrid","vocab_size":16,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"rms_norm_eps":1e-5,"embedding_multiplier":1.3,"attention_multiplier":0.5,"logits_scaling":2.0,"residual_multiplier":0.7,"layer_types":["mamba","attention"],"mamba_n_heads":2,"mamba_d_head":4,"mamba_d_state":32,"mamba_n_groups":1,"mamba_d_conv":4})).unwrap();
    if !rope {
        config.position_embedding_type = "nope".into();
    }
    let mut weights = WeightMap::new();
    let mut rng = Rng::new(2571);
    rng.insert(&mut weights, "model.embed_tokens.weight", &[16, 8], 0.2);
    weights.insert(
        "model.norm.weight".into(),
        mlxcel_core::ones(&[8], dtype::FLOAT32),
    );
    weights.insert(
        "model.layers.0.input_layernorm.weight".into(),
        mlxcel_core::ones(&[8], dtype::FLOAT32),
    );
    weights.insert(
        "model.layers.0.post_attention_layernorm.weight".into(),
        mlxcel_core::ones(&[8], dtype::FLOAT32),
    );
    weights.insert(
        "model.layers.0.mamba.norm.weight".into(),
        mlxcel_core::ones(&[8], dtype::FLOAT32),
    );
    rng.insert(
        &mut weights,
        "model.layers.0.mamba.in_proj.weight",
        &[82, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "model.layers.0.mamba.out_proj.weight",
        &[8, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "model.layers.0.mamba.conv1d.weight",
        &[72, 4, 1],
        0.1,
    );
    weights.insert(
        "model.layers.0.mamba.dt_bias".into(),
        mlxcel_core::zeros(&[2], dtype::FLOAT32),
    );
    weights.insert(
        "model.layers.0.mamba.A_log".into(),
        mlxcel_core::zeros(&[2], dtype::FLOAT32),
    );
    weights.insert(
        "model.layers.0.mamba.D".into(),
        mlxcel_core::ones(&[2], dtype::FLOAT32),
    );
    rng.insert(
        &mut weights,
        "model.layers.0.mlp.gate_proj.weight",
        &[16, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "model.layers.0.mlp.up_proj.weight",
        &[16, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "model.layers.0.mlp.down_proj.weight",
        &[8, 16],
        0.1,
    );
    weights.insert(
        "model.layers.1.input_layernorm.weight".into(),
        mlxcel_core::ones(&[8], dtype::FLOAT32),
    );
    weights.insert(
        "model.layers.1.post_attention_layernorm.weight".into(),
        mlxcel_core::ones(&[8], dtype::FLOAT32),
    );
    rng.insert(
        &mut weights,
        "model.layers.1.self_attn.q_proj.weight",
        &[8, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "model.layers.1.self_attn.k_proj.weight",
        &[4, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "model.layers.1.self_attn.v_proj.weight",
        &[4, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "model.layers.1.self_attn.o_proj.weight",
        &[8, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "model.layers.1.mlp.gate_proj.weight",
        &[16, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "model.layers.1.mlp.up_proj.weight",
        &[16, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "model.layers.1.mlp.down_proj.weight",
        &[8, 16],
        0.1,
    );
    edit(&mut config, &mut weights);
    super::granitemoehybrid::GraniteMoeHybridModel::from_weights(config, weights).unwrap()
}
#[test]
fn granitemoehybrid_model_owned_batched_multistep() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::batched_decode_harness::assert_model_owned_multistep_with_paged_lengths(
        || crate::models::pooled_model::Pooled::new(batching_model()),
        &[0, 3],
    );
}
#[test]
fn granitemoehybrid_fresh_and_mixed_recurrent_states_match_solo_rows() {
    use mlxcel_core::cache::SequenceId;
    use mlxcel_core::generate::LanguageModel;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for mixed in [false, true] {
        let batched = crate::models::pooled_model::Pooled::new(batching_model());
        let solo = [
            crate::models::pooled_model::Pooled::new(batching_model()),
            crate::models::pooled_model::Pooled::new(batching_model()),
        ];
        let ids = [SequenceId::from_raw(1001), SequenceId::from_raw(1002)];
        let mut caches: Vec<_> = ids
            .iter()
            .map(|id| {
                batched.prepare_sequence_state(*id);
                LanguageModel::make_caches(&batched)
            })
            .collect();
        let mut single: Vec<_> = solo
            .iter()
            .zip(ids)
            .map(|(m, id)| {
                m.prepare_sequence_state(id);
                LanguageModel::make_caches(m)
            })
            .collect();
        if mixed {
            let prompt = mlxcel_core::from_slice_i32(&[1, 2, 3], &[1, 3]);
            let _ = batched.forward_with_sequence_id(&prompt, Some(ids[0]), &mut caches[0], None);
            let _ = solo[0].forward_with_sequence_id(&prompt, Some(ids[0]), &mut single[0], None);
        }
        for step in 0..3 {
            let tokens = [2 + step, 3 + step];
            let input = mlxcel_core::from_slice_i32(&tokens, &[2, 1]);
            let mut refs: Vec<_> = caches.iter_mut().map(Vec::as_mut_slice).collect();
            let actual = batched.forward_batched_with_ids(&input, Some(&ids), &mut refs, None);
            for row in 0..2 {
                let input = mlxcel_core::from_slice_i32(&[tokens[row]], &[1, 1]);
                let expected = solo[row].forward_with_sequence_id(
                    &input,
                    Some(ids[row]),
                    &mut single[row],
                    None,
                );
                let actual = mlxcel_core::utils::slice_axis(&actual, 0, row as i32, row as i32 + 1);
                let delta = mlxcel_core::max_all(&mlxcel_core::abs(&mlxcel_core::subtract(
                    &actual, &expected,
                )));
                assert!(mlxcel_core::item_f32(&delta) <= 1e-5);
            }
        }
    }
}

#[test]
fn granite_hybrid_nope_native_batch_multistep() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::batched_decode_harness::assert_model_owned_multistep_with_paged_lengths(
        || crate::models::pooled_model::Pooled::new(batching_model_with_rope(false)),
        &[0, 3],
    );
}

/// Issue #3057: the SSD scan computes `A` from a float32 copy of `A_log`, so
/// an f16 `A_log` (values up to 19.5, past the 11.09 where f16 `exp`
/// overflows) keeps a finite `A`. With the Hugging Face default
/// `time_step_limit` of `(0, inf)` a step whose `softplus` is zero then decays
/// by `exp(0 * A) = 1` instead of `exp(0 * -inf) = NaN`, so the prefill logits
/// stay finite and match a float32 copy bit for bit.
#[test]
fn granitemoehybrid_ssm_a_is_float32_and_finite_for_an_f16_a_log() {
    use crate::models::ssm_test_support::{
        assert_f16_a_log_prefill_matches_its_f32_copy, zero_step_dt_bias,
    };
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let build = |a_log: &mlxcel_core::MlxArray| {
        batching_model_with(true, |config, weights| {
            config.time_step_limit = (0.0, f32::INFINITY);
            let mamba = "model.layers.0.mamba";
            weights.insert(format!("{mamba}.A_log"), mlxcel_core::copy(a_log));
            weights.insert(format!("{mamba}.dt_bias"), zero_step_dt_bias(2));
        })
    };
    assert_f16_a_log_prefill_matches_its_f32_copy(build, &[2], "granitemoehybrid");
}

/// The unquantized `block_sparse_moe.input_linear` split stores each half in
/// its own packed buffer (lablup/mlxcel#3760). A plain slice would be a view
/// whose expert stride is `2F * H`, which the CUDA grouped `gather_mm` arms
/// repack on every prefill and batched-decode call.
#[test]
fn granite_hybrid_sanitize_stores_gate_and_up_batch_packed() {
    use super::granitemoehybrid::sanitize_weights;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    const E: usize = 4;
    const F: usize = 8;
    const H: usize = 16;
    let moe_cfg = GRANITE_4_350M_CONFIG
        .replace("\"num_experts_per_tok\": 0,", "\"num_experts_per_tok\": 2,")
        .replace(
            "\"num_local_experts\": 0,",
            &format!("\"num_local_experts\": {E},"),
        );
    let args: ModelArgs = serde_json::from_str(&moe_cfg).expect("parse moe config");
    let p = "model.layers.0.block_sparse_moe";
    let mut weights = WeightMap::new();
    let host = values(E * 2 * F * H, -1.0, 0.001);
    let shape = [E as i32, (2 * F) as i32, H as i32];
    insert_tensor(
        &mut weights,
        &format!("{p}.input_linear.weight"),
        host.clone(),
        &shape,
    );
    // The control: the split itself is the view the grouped GEMM repacks.
    let fused = mlxcel_core::from_slice_f32(&host, &shape);
    let split_gate = mlxcel_core::utils::slice_axis(&fused, 1, 0, F as i32);
    mlxcel_core::eval(&split_gate);
    assert_eq!(
        mlxcel_core::array_strides(&split_gate),
        vec![(2 * F * H) as i64, H as i64, 1]
    );

    let weights = sanitize_weights(weights, &args);

    let packed = vec![(F * H) as i64, H as i64, 1];
    for (half, name) in ["gate_proj", "up_proj"].into_iter().enumerate() {
        let want: Vec<f32> = (0..E)
            .flat_map(|e| {
                let start = e * 2 * F * H + half * F * H;
                host[start..start + F * H].to_vec()
            })
            .collect();
        let stored = weights
            .get(&format!("{p}.switch_mlp.{name}.weight"))
            .unwrap_or_else(|| panic!("{p}.switch_mlp.{name}.weight is stored"));
        // Already materialized by the sanitizer; this eval only makes the
        // check independent of that.
        mlxcel_core::eval(stored);
        assert_eq!(
            mlxcel_core::array_strides(stored),
            packed,
            "{p}.switch_mlp.{name}.weight must be batch-packed"
        );
        assert_eq!(to_f32_vec(stored), want, "{name} values");
    }
    assert!(!weights.contains_key(&format!("{p}.input_linear.weight")));
}
