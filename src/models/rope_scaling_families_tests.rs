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

//! `rope_scaling` resolution across the six families that shared the plain
//! `rope_base` rotation: Mixtral, StableLM, StarCoder2, Cohere, Gemma and Phi.
//!
//! One common config (hidden 64, 4 heads, one layer) so the only difference in
//! a case is the family's own field names.

use crate::models::rope_utils::RopeScalingKind;

fn linear_block() -> serde_json::Value {
    serde_json::json!({"type": "linear", "factor": 4.0})
}

fn llama3_block() -> serde_json::Value {
    serde_json::json!({
        "rope_type": "llama3",
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 8192
    })
}

fn common() -> serde_json::Value {
    serde_json::json!({
        "hidden_size": 64,
        "num_attention_heads": 4,
        "num_hidden_layers": 1,
        "num_key_value_heads": 4,
        "intermediate_size": 16,
        "vocab_size": 32,
        "layer_norm_eps": 1e-5,
        "rms_norm_eps": 1e-5,
        "norm_epsilon": 1e-5,
        "rope_theta": 10000.0
    })
}

fn with(mut base: serde_json::Value, extra: serde_json::Value) -> serde_json::Value {
    let obj = base.as_object_mut().unwrap();
    for (k, v) in extra.as_object().unwrap() {
        obj.insert(k.clone(), v.clone());
    }
    base
}

#[test]
fn mixtral_resolves_rope_scaling() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let extra = serde_json::json!({
        "model_type": "mixtral",
        "num_experts_per_tok": 2,
        "num_local_experts": 3,
    });
    let base = with(common(), extra);
    let args: crate::models::mixtral::ModelArgs = serde_json::from_value(with(
        base.clone(),
        serde_json::json!({"rope_scaling": linear_block()}),
    ))
    .unwrap();
    match args.rope_scaling_kind() {
        RopeScalingKind::Linear { scale } => assert!((scale - 0.25).abs() < 1e-6),
        _ => panic!("mixtral linear block did not resolve to Linear"),
    }
    assert_eq!(args.head_dim(), 16);
    let kind = args.rope_scaling_kind();
    assert!((kind.scale() - 0.25).abs() < 1e-6);
    assert!(kind.freqs().is_none());

    let args: crate::models::mixtral::ModelArgs = serde_json::from_value(with(
        base.clone(),
        serde_json::json!({"rope_scaling": llama3_block()}),
    ))
    .unwrap();
    let kind = args.rope_scaling_kind();
    assert!(matches!(kind, RopeScalingKind::Llama3 { .. }));
    assert_eq!(
        mlxcel_core::array_shape(kind.freqs().expect("llama3 table"))[0],
        8,
        "mixtral table width is head_dim / 2 = 8"
    );

    let args: crate::models::mixtral::ModelArgs = serde_json::from_value(base).unwrap();
    assert!(matches!(args.rope_scaling_kind(), RopeScalingKind::Default));
}

#[test]
fn mixtral_resolves_a_nested_rope_parameters_block() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args: crate::models::mixtral::ModelArgs = serde_json::from_value(with(
        common(),
        serde_json::json!({
            "model_type": "mixtral",
            "num_experts_per_tok": 2,
            "num_local_experts": 3,
            "rope_parameters": {"rope_type": "linear", "factor": 4.0}
        }),
    ))
    .unwrap();
    match args.rope_scaling_kind() {
        RopeScalingKind::Linear { scale } => assert!((scale - 0.25).abs() < 1e-6),
        _ => panic!("nested rope_parameters block did not resolve to Linear"),
    }
}

#[test]
fn stablelm_resolves_rope_scaling() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let base = with(
        common(),
        serde_json::json!({
            "model_type": "stablelm",
            "use_qkv_bias": false,
            "partial_rotary_factor": 0.25,
        }),
    );
    let args: crate::models::stablelm::ModelArgs = serde_json::from_value(with(
        base.clone(),
        serde_json::json!({"rope_scaling": linear_block()}),
    ))
    .unwrap();
    assert_eq!(args.rope_dims(), 4);
    match args.rope_scaling_kind() {
        RopeScalingKind::Linear { scale } => assert!((scale - 0.25).abs() < 1e-6),
        _ => panic!("stablelm linear block did not resolve to Linear"),
    }
    let args: crate::models::stablelm::ModelArgs = serde_json::from_value(with(
        base.clone(),
        serde_json::json!({"rope_scaling": llama3_block()}),
    ))
    .unwrap();
    let kind = args.rope_scaling_kind();
    assert!(matches!(kind, RopeScalingKind::Llama3 { .. }));
    assert_eq!(
        mlxcel_core::array_shape(kind.freqs().expect("llama3 table"))[0],
        2,
        "stablelm table width is rope_dims / 2"
    );
    let args: crate::models::stablelm::ModelArgs = serde_json::from_value(base).unwrap();
    assert!(matches!(args.rope_scaling_kind(), RopeScalingKind::Default));
}

#[test]
fn starcoder2_resolves_rope_scaling() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let base = with(
        common(),
        serde_json::json!({
            "model_type": "starcoder2",
        }),
    );
    let args: crate::models::starcoder2::StarCoder2Config = serde_json::from_value(with(
        base.clone(),
        serde_json::json!({"rope_scaling": linear_block()}),
    ))
    .unwrap();
    assert_eq!(args.head_dim(), 16);
    match args.rope_scaling_kind() {
        RopeScalingKind::Linear { scale } => assert!((scale - 0.25).abs() < 1e-6),
        _ => panic!("starcoder2 linear block did not resolve to Linear"),
    }
    let args: crate::models::starcoder2::StarCoder2Config = serde_json::from_value(with(
        base.clone(),
        serde_json::json!({"rope_scaling": llama3_block()}),
    ))
    .unwrap();
    let kind = args.rope_scaling_kind();
    assert!(matches!(kind, RopeScalingKind::Llama3 { .. }));
    assert_eq!(
        mlxcel_core::array_shape(kind.freqs().expect("llama3 table"))[0],
        8,
        "starcoder2 table width is rope_dims / 2"
    );
    let args: crate::models::starcoder2::StarCoder2Config = serde_json::from_value(base).unwrap();
    assert!(matches!(args.rope_scaling_kind(), RopeScalingKind::Default));
}

#[test]
fn cohere_resolves_rope_scaling() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let base = with(
        common(),
        serde_json::json!({
            "model_type": "cohere",
            "logit_scale": 0.0625,
        }),
    );
    let args: crate::models::cohere::ModelArgs = serde_json::from_value(with(
        base.clone(),
        serde_json::json!({"rope_scaling": linear_block()}),
    ))
    .unwrap();
    assert_eq!(args.head_dim(), 16);
    match args.rope_scaling_kind() {
        RopeScalingKind::Linear { scale } => assert!((scale - 0.25).abs() < 1e-6),
        _ => panic!("cohere linear block did not resolve to Linear"),
    }
    let args: crate::models::cohere::ModelArgs = serde_json::from_value(with(
        base.clone(),
        serde_json::json!({"rope_scaling": llama3_block()}),
    ))
    .unwrap();
    let kind = args.rope_scaling_kind();
    assert!(matches!(kind, RopeScalingKind::Llama3 { .. }));
    assert_eq!(
        mlxcel_core::array_shape(kind.freqs().expect("llama3 table"))[0],
        8,
        "cohere table width is rope_dims / 2"
    );
    let args: crate::models::cohere::ModelArgs = serde_json::from_value(base).unwrap();
    assert!(matches!(args.rope_scaling_kind(), RopeScalingKind::Default));
}

#[test]
fn gemma_resolves_rope_scaling() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let base = with(
        common(),
        serde_json::json!({
            "model_type": "gemma",
            "head_dim": 16,
        }),
    );
    let args: crate::models::gemma::ModelArgs = serde_json::from_value(with(
        base.clone(),
        serde_json::json!({"rope_scaling": linear_block()}),
    ))
    .unwrap();
    assert_eq!(args.head_dim, 16);
    match args.rope_scaling_kind() {
        RopeScalingKind::Linear { scale } => assert!((scale - 0.25).abs() < 1e-6),
        _ => panic!("gemma linear block did not resolve to Linear"),
    }
    let args: crate::models::gemma::ModelArgs = serde_json::from_value(with(
        base.clone(),
        serde_json::json!({"rope_scaling": llama3_block()}),
    ))
    .unwrap();
    let kind = args.rope_scaling_kind();
    assert!(matches!(kind, RopeScalingKind::Llama3 { .. }));
    assert_eq!(
        mlxcel_core::array_shape(kind.freqs().expect("llama3 table"))[0],
        8,
        "gemma table width is rope_dims / 2"
    );
    let args: crate::models::gemma::ModelArgs = serde_json::from_value(base).unwrap();
    assert!(matches!(args.rope_scaling_kind(), RopeScalingKind::Default));
}

#[test]
fn phi_resolves_rope_scaling() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let base = with(
        common(),
        serde_json::json!({
            "model_type": "phi",
            "partial_rotary_factor": 0.5,
        }),
    );
    let args: crate::models::phi::ModelArgs = serde_json::from_value(with(
        base.clone(),
        serde_json::json!({"rope_scaling": linear_block()}),
    ))
    .unwrap();
    assert_eq!(args.rope_dims(), 8);
    match args.rope_scaling_kind() {
        RopeScalingKind::Linear { scale } => assert!((scale - 0.25).abs() < 1e-6),
        _ => panic!("phi linear block did not resolve to Linear"),
    }
    let args: crate::models::phi::ModelArgs = serde_json::from_value(with(
        base.clone(),
        serde_json::json!({"rope_scaling": llama3_block()}),
    ))
    .unwrap();
    let kind = args.rope_scaling_kind();
    assert!(matches!(kind, RopeScalingKind::Llama3 { .. }));
    assert_eq!(
        mlxcel_core::array_shape(kind.freqs().expect("llama3 table"))[0],
        4,
        "phi table width is rope_dims / 2"
    );
    let args: crate::models::phi::ModelArgs = serde_json::from_value(base).unwrap();
    assert!(matches!(args.rope_scaling_kind(), RopeScalingKind::Default));
}
