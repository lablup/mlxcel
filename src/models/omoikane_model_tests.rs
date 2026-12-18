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

//! Whole-model checks over a tiny random-weight Omoikane: one Gated DeltaNet
//! layer with routed experts and one MLA layer with a dense FFN.

use super::*;
use mlxcel_core::cache::LayerStateForward;

const VOCAB: i32 = 16;
const TOKENS: &[i32] = &[3, 1, 4, 1, 5, 9, 2];

fn tiny_args() -> ModelArgs {
    // kv_lora_rank 8 against qk_nope + v = 8 makes a cold multi-token prefill
    // take the materialized K/V path while decode takes the absorbed path, so
    // comparing them checks that the two MLA paths agree.
    serde_json::from_value(serde_json::json!({
        "vocab_size": VOCAB, "hidden_size": 8, "num_hidden_layers": 2,
        "intermediate_size": 8,
        "gdn_config": {"num_heads": 1, "head_dim_k": 4, "head_dim_v": 4, "short_conv_kernel": 3},
        "mla_config": {"num_heads": 2, "q_lora_rank": 8, "kv_lora_rank": 8,
                       "qk_nope_head_dim": 4, "qk_rope_head_dim": 2, "v_head_dim": 4,
                       "rope_theta": 10000.0},
        "moe_config": {"n_routed_experts": 4, "moe_intermediate_size": 4,
                       "num_experts_per_tok": 2,
                       "group_limited_routing": {"n_group": 2, "topk_group": 1}},
        "mla_layer_indices": [1], "dense_layer_indices": [1]
    }))
    .unwrap()
}

/// Raw Hugging Face layout, including the fused expert planes, the
/// `[channels, 1, kernel]` convolutions, the unsplit `kv_b_proj` and an MTP
/// layer the sanitizer must drop.
fn tiny_weights() -> WeightMap {
    let mut seed = 0x2545_f491_u32;
    let mut weights = WeightMap::new();
    let mut put = |name: &str, shape: &[i32]| {
        let n: i32 = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect();
        weights.insert(name.to_owned(), mlxcel_core::from_slice_f32(&data, shape));
    };
    put("model.embed_tokens.weight", &[VOCAB, 8]);
    put("model.norm.weight", &[8]);
    for layer in 0..2 {
        put(
            &format!("model.layers.{layer}.input_layernorm.weight"),
            &[8],
        );
        put(
            &format!("model.layers.{layer}.post_attention_layernorm.weight"),
            &[8],
        );
    }
    let gdn = "model.layers.0.self_attn";
    for (name, shape) in [
        ("q_proj.weight", &[4, 8][..]),
        ("k_proj.weight", &[4, 8]),
        ("v_proj.weight", &[4, 8]),
        ("g_proj.weight", &[4, 8]),
        ("a_proj.weight", &[1, 8]),
        ("b_proj.weight", &[1, 8]),
        ("o_proj.weight", &[8, 4]),
        ("q_conv1d.weight", &[4, 1, 3]),
        ("k_conv1d.weight", &[4, 1, 3]),
        ("v_conv1d.weight", &[4, 1, 3]),
        ("A_log", &[1]),
        ("dt_bias", &[1]),
        ("o_norm.weight", &[4]),
    ] {
        put(&format!("{gdn}.{name}"), shape);
    }
    let moe = "model.layers.0.mlp";
    for (name, shape) in [
        ("gate.weight", &[4, 8][..]),
        ("gate.e_score_correction_bias", &[4]),
        ("experts.gate_up_proj", &[4, 8, 8]),
        ("experts.down_proj", &[4, 8, 4]),
        ("shared_experts.gate_proj.weight", &[4, 8]),
        ("shared_experts.up_proj.weight", &[4, 8]),
        ("shared_experts.down_proj.weight", &[8, 4]),
    ] {
        put(&format!("{moe}.{name}"), shape);
    }
    let mla = "model.layers.1.self_attn";
    for (name, shape) in [
        ("q_a_proj.weight", &[8, 8][..]),
        ("q_a_layernorm.weight", &[8]),
        ("q_b_proj.weight", &[12, 8]),
        ("kv_a_proj_with_mqa.weight", &[10, 8]),
        ("kv_a_layernorm.weight", &[8]),
        ("kv_b_proj.weight", &[16, 8]),
        ("o_gate_proj.weight", &[8, 8]),
        ("o_proj.weight", &[8, 8]),
    ] {
        put(&format!("{mla}.{name}"), shape);
    }
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        put(&format!("model.layers.1.mlp.{proj}.weight"), &[8, 8]);
    }
    put("model.layers.2.eh_proj.weight", &[8, 16]);
    weights
}

fn tiny_model() -> OmoikaneModel {
    OmoikaneModel::build(tiny_weights(), &tiny_args()).unwrap()
}

fn ids(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

fn assert_close(actual: &MlxArray, expected: &MlxArray, what: &str) {
    assert_eq!(
        mlxcel_core::array_shape(actual),
        mlxcel_core::array_shape(expected),
        "{what}: shape"
    );
    let close = mlxcel_core::allclose(actual, expected, 1e-4, 1e-4);
    assert!(mlxcel_core::item_bool(&close), "{what}: values differ");
}

fn row(logits: &MlxArray, pos: i32) -> UniquePtr<MlxArray> {
    slice_axis(logits, 1, pos, pos + 1)
}

#[test]
fn prefill_then_decode_matches_one_pass_on_every_entry_point() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let last = TOKENS.len() as i32 - 1;
    let reference = tiny_model();
    let mut caches = reference.make_caches();
    let full = reference.forward(&ids(TOKENS), &mut caches, None);
    assert_eq!(
        mlxcel_core::array_shape(&full),
        [1, TOKENS.len() as i32, VOCAB]
    );
    let values = mlxcel_core::utils::array_to_vec_f32(&full);
    assert!(values.iter().all(|v| v.is_finite()), "non-finite logits");

    // The hook projects only the sampled row.
    let model = tiny_model();
    let mut caches = model.make_caches();
    let hook = model
        .last_row_logits(&ids(TOKENS), None, None, &mut caches, None, last as usize)
        .expect("Omoikane implements last_row_logits");
    assert_close(&hook, &row(&full, last), "last_row_logits");

    // Fallback slot: a prefill followed by one decode step carries both the
    // GDN conv/recurrent state and the MLA latent cache.
    let model = tiny_model();
    let mut caches = model.make_caches();
    let prefix = &TOKENS[..TOKENS.len() - 1];
    let head = model.forward(&ids(prefix), &mut caches, None);
    assert_close(&head, &slice_axis(&full, 1, 0, last), "prefill rows");
    let step = model.forward(&ids(&TOKENS[TOKENS.len() - 1..]), &mut caches, None);
    assert_close(&step, &row(&full, last), "fallback decode step");

    // `make_caches` starts a new sequence on the fallback slot, so a
    // one-token prompt does not continue the previous sequence's state.
    let mut caches = model.make_caches();
    let restarted = model.forward(&ids(&TOKENS[..1]), &mut caches, None);
    assert_close(&restarted, &row(&full, 0), "fallback after make_caches");

    // Scheduler-owned state: prefill, then a two-row decode batch whose rows
    // carry the same history and so produce the same logits.
    let model = tiny_model();
    let mut first = model.make_layer_state().unwrap();
    let mut second = model.make_layer_state().unwrap();
    for state in [&mut first, &mut second] {
        let prefill = model
            .forward_layer_state(&LayerStateForward::tokens(&ids(prefix)), &mut [state])
            .unwrap();
        assert_close(
            &prefill,
            &slice_axis(&full, 1, 0, last),
            "layer-state prefill",
        );
    }
    let next = TOKENS[TOKENS.len() - 1];
    let batch = mlxcel_core::from_slice_i32(&[next, next], &[2, 1]);
    let decoded = model
        .forward_layer_state(
            &LayerStateForward::tokens(&batch),
            &mut [&mut first, &mut second],
        )
        .unwrap();
    let expected = row(&full, last);
    assert_close(
        &row_of_batch(&decoded, 0),
        &expected,
        "batched decode row 0",
    );
    assert_close(
        &row_of_batch(&decoded, 1),
        &expected,
        "batched decode row 1",
    );
}

fn row_of_batch(logits: &MlxArray, index: i32) -> UniquePtr<MlxArray> {
    slice_axis(logits, 0, index, index + 1)
}

#[test]
fn mtp_layer_is_dropped_and_wrong_state_kinds_are_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    assert_eq!(model.num_layers(), 2);
    assert_eq!(
        model.layer_state_kinds().unwrap(),
        [LayerStateKind::Recurrent, LayerStateKind::Full]
    );
    let mut state = model.make_layer_state().unwrap();
    state.swap(0, 1);
    let Err(err) =
        model.forward_layer_state(&LayerStateForward::tokens(&ids(&[1])), &mut [&mut state])
    else {
        panic!("swapped layer states must be refused");
    };
    assert!(err.contains("wrong state type"), "{err}");
}

#[test]
fn malformed_kv_b_proj_is_refused_before_the_split() {
    // Issue #4115: `checked_linear` reads only the first and last axes, so a
    // 3-D or integer `kv_b_proj` reached the split and threw inside MLX.
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let key = "model.layers.1.self_attn.kv_b_proj.weight";
    for (shape, dt) in [
        (&[16, 2, 8][..], mlxcel_core::dtype::FLOAT32),
        (&[16, 8][..], mlxcel_core::dtype::INT32),
    ] {
        let mut weights = tiny_weights();
        weights.insert(key.into(), mlxcel_core::zeros(shape, dt));
        let Err(err) = OmoikaneModel::build(weights, &tiny_args()) else {
            panic!(
                "{shape:?} {} kv_b_proj must be refused",
                mlxcel_core::dtype::name(dt)
            );
        };
        assert!(err.contains("kv_b_proj"), "{err}");
    }
}
