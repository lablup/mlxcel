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

//! YaRN rope parameters of Ministral 3.

use super::*;

/// `rope_parameters` exactly as every released Ministral 3 checkpoint ships
/// it (both `type` and `rope_type`).
const CHECKPOINT_ROPE: &str = r#"{
    "beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0,
    "llama_4_scaling_beta": 0.1, "mscale": 1.0, "mscale_all_dim": 1.0,
    "original_max_position_embeddings": 16384, "rope_theta": 1000000.0,
    "rope_type": "yarn", "type": "yarn"
}"#;

#[test]
fn checkpoint_rope_parameters_select_yarn_with_mlx_lm_frequencies() {
    let params: RopeParameters = serde_json::from_str(CHECKPOINT_ROPE).unwrap();
    let (freqs, mscale) = params.yarn_freqs(128).expect("checkpoints declare yarn");
    assert_eq!(freqs.len(), 64);
    assert_eq!(mscale, 1.0);
    // mlx-lm 0.32.3 `initialize_rope(128, 1e6, False, <above>, 262144)._freqs`.
    let upstream = [
        (0, 1.0_f32),
        (10, 8.659643),
        (20, 74.98942),
        (30, 1447.8018),
        (40, 89974.61),
        (50, 779148.06),
        (63, 1.2893475e7),
    ];
    for (i, want) in upstream {
        let got = freqs[i];
        assert!(
            (got - want).abs() <= want * 1e-5,
            "freq {i}: got {got}, mlx-lm {want}"
        );
    }
    // The high-frequency end is the plain base^(2i/d) table; the low end is
    // stretched by the factor, which plain `rope_theta` rotation misses.
    let plain_63 = 1_000_000.0_f32.powf(126.0 / 128.0);
    assert!((freqs[63] / plain_63 - 16.0).abs() < 1e-3);
}

#[test]
fn non_yarn_rope_parameters_keep_the_plain_rotation() {
    let params: RopeParameters = serde_json::from_str(
        r#"{"rope_theta": 1000000.0, "llama_4_scaling_beta": 0.1,
            "original_max_position_embeddings": 16384}"#,
    )
    .unwrap();
    assert!(params.yarn_freqs(128).is_none());
    let params = RopeParameters {
        rope_type: Some("default".into()),
        ..params
    };
    assert!(params.yarn_freqs(128).is_none());
}

fn ministral3_args(extra: serde_json::Value) -> ModelArgs {
    let mut base = serde_json::json!({
        "model_type": "ministral3",
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "vocab_size": 256
    });
    if let (Some(obj), Some(extra)) = (base.as_object_mut(), extra.as_object()) {
        for (k, v) in extra {
            obj.insert(k.clone(), v.clone());
        }
    }
    serde_json::from_value(base).expect("parses as Ministral3 ModelArgs")
}

#[test]
fn rope_parameters_may_omit_the_optional_keys() {
    // A checkpoint that declares no llama_4_scaling_beta means 0, and a
    // missing original_max_position_embeddings means 0 (issue #4358).
    let args = ministral3_args(serde_json::json!({
        "rope_parameters": { "rope_theta": 1_000_000.0 }
    }));
    let params = args.rope_parameters.as_ref().expect("block parsed");
    assert_eq!(params.llama_4_scaling_beta, 0.0);
    assert_eq!(params.original_max_position_embeddings, 0);
    // Beta 0 is a no-op scale everywhere, even with a zero threshold.
    let scale = super::get_llama4_attn_scale(4, 0, 0.0, 0);
    assert_eq!(scale, vec![1.0; 4]);
    // And resolving the rope does not error on the missing threshold.
    assert!(args.rope_scaling_kind().is_ok());
}

#[test]
fn a_nonzero_beta_without_a_positive_threshold_is_a_named_error() {
    let args = ministral3_args(serde_json::json!({
        "rope_parameters": { "rope_theta": 1_000_000.0, "llama_4_scaling_beta": 0.1 }
    }));
    let err = match args.rope_scaling_kind() {
        Err(e) => e,
        Ok(_) => panic!("a nonzero beta without a positive original context must be refused"),
    };
    assert!(
        err.contains("llama_4_scaling_beta") && err.contains("original_max_position_embeddings"),
        "the error must name both keys, got: {err}"
    );

    // A nonzero beta with an explicit zero threshold is refused the same way.
    let args = ministral3_args(serde_json::json!({
        "rope_parameters": {
            "rope_theta": 1_000_000.0,
            "llama_4_scaling_beta": 0.1,
            "original_max_position_embeddings": 0
        }
    }));
    let err = match args.rope_scaling_kind() {
        Err(e) => e,
        Ok(_) => panic!("zero threshold is not positive"),
    };
    assert!(
        err.contains("original_max_position_embeddings"),
        "got: {err}"
    );
}

#[test]
fn llama4_attention_scale_is_one_up_to_the_threshold_and_rises_past_it() {
    // beta 0.1, threshold 16384: positions below the threshold keep scale 1;
    // past it the scale is 1 + beta * ln(1 + floor(pos / threshold)).
    let below = super::get_llama4_attn_scale(8, 0, 0.1, 16_384);
    assert!(
        below.iter().all(|s| *s == 1.0),
        "below the threshold: {below:?}"
    );

    // offset 16384, size 1: floor(16384/16384) = 1 -> 1 + 0.1 * ln(2).
    let past = super::get_llama4_attn_scale(1, 16_384, 0.1, 16_384);
    let want = 1.0 + 0.1 * 2.0_f32.ln();
    assert!(
        (past[0] - want).abs() < 1e-6,
        "past the threshold: got {}, want {want}",
        past[0]
    );
}

#[test]
fn eos_token_ids_come_from_the_checkpoint_or_default_to_two() {
    // Default when the config declares none.
    let args = ministral3_args(serde_json::json!({}));
    assert!(args.eos_token_id.is_none());
    assert_eq!(
        crate::loading::checked_eos_token_ids(args.eos_token_id.as_ref()).unwrap(),
        Vec::<i32>::new()
    );

    // A single id.
    let args = ministral3_args(serde_json::json!({ "eos_token_id": 1 }));
    assert_eq!(
        crate::loading::checked_eos_token_ids(args.eos_token_id.as_ref()).unwrap(),
        vec![1]
    );

    // A list.
    let args = ministral3_args(serde_json::json!({ "eos_token_id": [2, 42] }));
    assert_eq!(
        crate::loading::checked_eos_token_ids(args.eos_token_id.as_ref()).unwrap(),
        vec![2, 42]
    );
}

fn tiny_weight(name: &str, shape: &[usize], seed: u32) -> UniquePtr<MlxArray> {
    let count: usize = shape.iter().product();
    let values: Vec<f32> = (0..count)
        .map(|i| ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) % 1000) as f32 * 1e-2)
        .collect();
    let dims: Vec<i32> = shape.iter().map(|d| *d as i32).collect();
    let _ = name;
    mlxcel_core::from_slice_f32(&values, &dims)
}

fn tiny_model_weights(args: &ModelArgs) -> WeightMap {
    let mut w = WeightMap::new();
    let h = args.hidden_size as i32;
    let hd = args.head_dim() as i32;
    let q_out = args.num_attention_heads as i32 * hd;
    let kv_out = args.num_kv_heads() as i32 * hd;
    let inter = args.intermediate_size as i32;
    let mut put = |name: String, dims: &[i32], seed: u32| {
        let shape: Vec<usize> = dims.iter().map(|d| *d as usize).collect();
        w.insert(name.clone(), tiny_weight(&name, &shape, seed));
    };
    put(
        "model.embed_tokens.weight".to_string(),
        &[args.vocab_size as i32, h],
        1,
    );
    for i in 0..args.num_hidden_layers {
        let p = format!("model.layers.{i}");
        put(format!("{p}.self_attn.q_proj.weight"), &[q_out, h], 2);
        put(format!("{p}.self_attn.k_proj.weight"), &[kv_out, h], 3);
        put(format!("{p}.self_attn.v_proj.weight"), &[kv_out, h], 4);
        put(format!("{p}.self_attn.o_proj.weight"), &[h, q_out], 5);
        put(format!("{p}.mlp.gate_proj.weight"), &[inter, h], 6);
        put(format!("{p}.mlp.up_proj.weight"), &[inter, h], 7);
        put(format!("{p}.mlp.down_proj.weight"), &[h, inter], 8);
        put(format!("{p}.input_layernorm.weight"), &[h], 9);
        put(format!("{p}.post_attention_layernorm.weight"), &[h], 10);
    }
    put("model.norm.weight".to_string(), &[h], 11);
    w
}

#[test]
fn layer_state_forward_uses_input_embeddings() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = ministral3_args(serde_json::json!({}));
    let weights = tiny_model_weights(&args);

    let model = Ministral3Model::from_weights(&weights, &args).expect("builds from tiny weights");

    let ids = mlxcel_core::from_slice_i32(&[1, 2, 3], &[1, 3]);
    let mut caches = model.make_caches_with_modes(None);
    let baseline = model.forward_with_caches(&ids, &mut caches);
    mlxcel_core::eval(&baseline);

    // A wholly different embedding row must move the logits.
    let h = args.hidden_size as i32;
    let other = mlxcel_core::from_slice_f32(&vec![5.0_f32; 3 * h as usize], &[1, 3, h]);
    let mut caches = model.make_caches_with_modes(None);
    let via_embeds =
        model.forward_with_caches_and_embeddings(&ids, Some(&other), &mut caches, None);
    mlxcel_core::eval(&via_embeds);
    let a = mlxcel_core::utils::array_to_vec_f32(&baseline);
    let b = mlxcel_core::utils::array_to_vec_f32(&via_embeds);
    let d = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        d > 1e-3,
        "changing the input embeddings must change the logits (max diff {d}, lens {}/{})",
        a.len(),
        b.len()
    );

    // The single-row layer-state path honours the embeddings too.
    let wrapper = Ministral3Wrapper::new(model);
    let mut state = mlxcel_core::generate::LanguageModel::make_layer_state(&wrapper)
        .expect("layer state exists");
    let mut rows: Vec<&mut [LayerState]> = vec![state.as_mut_slice()];
    let request = mlxcel_core::cache::LayerStateForward::tokens(&ids).with_embeddings(Some(&other));
    let out =
        mlxcel_core::generate::LanguageModel::forward_layer_state(&wrapper, &request, &mut rows)
            .expect("layer-state forward with embeddings");
    mlxcel_core::eval(&out);
    let c = mlxcel_core::utils::array_to_vec_f32(&out);
    assert!(
        a.iter().zip(c.iter()).any(|(x, y)| (x - y).abs() > 1e-3),
        "the layer-state path must honour the input embeddings too"
    );
}

#[test]
fn lookahead_rewind_is_offered_only_on_a_full_attention_layout() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let full = ministral3_args(serde_json::json!({}));
    let full_model = Ministral3Model::from_weights(&tiny_model_weights(&full), &full)
        .expect("full-attention model builds");
    let full_wrapper = Ministral3Wrapper::new(full_model);
    assert!(
        mlxcel_core::generate::LanguageModel::supports_decode_lookahead_rewind(&full_wrapper),
        "a full-attention layout has no sliding-window undo log to lose, so rewind is exact"
    );

    let sliding = ministral3_args(serde_json::json!({
        "layer_types": ["sliding_attention"],
        "sliding_window": 4
    }));
    let sliding_model = Ministral3Model::from_weights(&tiny_model_weights(&sliding), &sliding)
        .expect("sliding-window model builds");
    let sliding_wrapper = Ministral3Wrapper::new(sliding_model);
    assert!(
        !mlxcel_core::generate::LanguageModel::supports_decode_lookahead_rewind(&sliding_wrapper),
        "a sliding-window layout does not record rewind undo logs, so it must decline"
    );
}
