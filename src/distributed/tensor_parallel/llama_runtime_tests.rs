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

use std::collections::HashMap;
use std::fs;

use mlxcel_core::cache::SequenceId;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::KVCache;
use mlxcel_core::weights::WeightMap;

use super::{
    TensorParallelErnie45Model, TensorParallelGemma3Model, TensorParallelGemma4Model,
    TensorParallelHunyuanV1DenseModel, TensorParallelLlamaModel, TensorParallelQwen3Model,
    TensorParallelQwen3MoeModel, TensorParallelQwen35Model, TensorParallelRuntimeKind,
    local_llama_args, local_qwen3_args, local_qwen3_moe_args, logical_weight_name,
    shard_ernie45_weight_map, shard_gemma3_weight_map, shard_gemma4_weight_map,
    shard_qwen3_moe_weight_map, shard_qwen35_weight_map, shard_weight_map,
    validate_supported_runtime,
};
use crate::distributed::tensor_parallel::{ShardConfig, generate_shard_plan};
use crate::models::batched_decode_harness::{
    assert_batched_decode_matches_sequential_with_ids, assert_empty_batch_returns_empty_logits,
    assert_single_row_batch_is_single_sequence_forward_with_ids,
};
use crate::models::ernie4_5::{Ernie45Model, ModelArgs as Ernie45ModelArgs};
use crate::models::gemma3::{Gemma3Wrapper, ModelArgs as Gemma3ModelArgs};
use crate::models::gemma4::{
    Gemma4Wrapper, ModelArgs as Gemma4ModelArgs, RopeParameters as Gemma4RopeParameters,
};
use crate::models::hunyuan_v1_dense::{HunyuanV1DenseModel, ModelArgs as HunyuanV1DenseModelArgs};
use crate::models::llama3::{Llama3Model, ModelArgs as LlamaModelArgs};
use crate::models::qwen2::Qwen2Model;
use crate::models::qwen3::{ModelArgs as Qwen3ModelArgs, Qwen3Model};
use crate::models::qwen3_5::{Qwen35Config, Qwen35Model};
use crate::models::qwen3_moe::{
    MLPType as Qwen3MoeMlp, ModelArgs as Qwen3MoeModelArgs, Quantization as Qwen3MoeQuantization,
    Qwen3MoeModel,
};

fn make_test_model_args() -> LlamaModelArgs {
    LlamaModelArgs {
        model_type: "llama".to_string(),
        max_position_embeddings: None,
        hidden_size: 4,
        num_hidden_layers: 1,
        intermediate_size: 8,
        num_attention_heads: 2,
        rms_norm_eps: 1e-5,
        vocab_size: 8,
        head_dim: Some(2),
        num_key_value_heads: Some(2),
        attention_bias: false,
        mlp_bias: false,
        rope_theta: 10_000.0,
        rope_scaling: None,
        quantization: None,
        quantization_config: None,
        tie_word_embeddings: false,
        // Every published Llama-family checkpoint rotates split-half, and none
        // declares the key, so this is the shape the runtime actually sees. The
        // other direction is covered by
        // `tensor_parallel_llama_propagates_rope_traditional_to_every_rank`.
        rope_traditional: false,
        eos_token_id: None,
        checkpoint_label: None,
    }
}

fn make_test_qwen3_args() -> Qwen3ModelArgs {
    Qwen3ModelArgs {
        model_type: "qwen3".to_string(),
        hidden_size: 4,
        num_hidden_layers: 1,
        intermediate_size: 8,
        num_attention_heads: 2,
        rms_norm_eps: 1e-5,
        vocab_size: 8,
        num_key_value_heads: 2,
        head_dim: 2,
        max_position_embeddings: None,
        rope_theta: 10_000.0,
        rope_scaling: None,
        checkpoint_label: None,
        tie_word_embeddings: false,
        quantization: None,
        quantization_config: None,
    }
}

fn make_test_qwen35_args() -> Qwen35Config {
    Qwen35Config {
        model_type: "qwen3_5".to_string(),
        hidden_size: 8,
        num_hidden_layers: 1,
        intermediate_size: 8,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: Some(4),
        linear_num_value_heads: 2,
        linear_num_key_heads: 2,
        linear_key_head_dim: 2,
        linear_value_head_dim: 2,
        linear_conv_kernel_dim: 4,
        num_experts: 0,
        num_experts_per_tok: 0,
        decoder_sparse_step: 1,
        moe_intermediate_size: 0,
        shared_expert_intermediate_size: 0,
        rope_parameters: None,
        max_position_embeddings: None,
        full_attention_interval: 2,
        rms_norm_eps: 1e-6,
        tie_word_embeddings: false,
        attention_bias: false,
        vocab_size: 8,
        quantization: None,
        mlp_only_layers: Vec::new(),
        norm_topk_prob: true,
        output_gate_type: None,
        eos_token_id: None,
        layer_types: None,
    }
}

fn make_test_qwen35_hybrid_args() -> Qwen35Config {
    let mut args = make_test_qwen35_args();
    args.num_hidden_layers = 2;
    args.rope_parameters = Some(serde_json::json!({
        "rope_theta": 10_000.0,
        "partial_rotary_factor": 0.5
    }));
    args
}

fn make_test_ernie45_args() -> Ernie45ModelArgs {
    Ernie45ModelArgs {
        model_type: "ernie4_5".to_string(),
        hidden_size: 4,
        num_hidden_layers: 1,
        intermediate_size: 8,
        num_attention_heads: 2,
        rms_norm_eps: 1e-5,
        vocab_size: 8,
        head_dim: Some(2),
        num_key_value_heads: Some(2),
        use_bias: false,
        rope_theta: 10_000.0,
        max_position_embeddings: 4096,
        tie_word_embeddings: false,
        quantization: None,
    }
}

fn make_test_hunyuan_v1_dense_args() -> HunyuanV1DenseModelArgs {
    HunyuanV1DenseModelArgs {
        model_type: "hunyuan_v1_dense".to_string(),
        vocab_size: 8,
        hidden_size: 4,
        num_hidden_layers: 1,
        intermediate_size: 8,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        max_position_embeddings: 4096,
        attention_bias: false,
        use_qk_norm: true,
        rope_scaling: None,
        tie_word_embeddings: false,
        head_dim: Some(2),
        quantization: None,
    }
}

fn make_test_gemma3_args() -> Gemma3ModelArgs {
    Gemma3ModelArgs {
        model_type: "gemma3_text".to_string(),
        hidden_size: 4,
        num_hidden_layers: 1,
        intermediate_size: 8,
        num_attention_heads: 2,
        head_dim: 2,
        rms_norm_eps: 1e-6,
        vocab_size: 8,
        num_key_value_heads: 1,
        rope_theta: 10_000.0,
        rope_local_base_freq: 10_000.0,
        query_pre_attn_scalar: 2.0,
        sliding_window: 8,
        sliding_window_pattern: 1,
        max_position_embeddings: 4096,
        rope_scaling: None,
        quantization: None,
    }
}

fn make_test_gemma4_args() -> Gemma4ModelArgs {
    let mut rope_parameters = HashMap::new();
    rope_parameters.insert(
        "sliding_attention".to_string(),
        Gemma4RopeParameters {
            rope_theta: 10_000.0,
            partial_rotary_factor: 1.0,
            rope_type: "default".to_string(),
        },
    );
    rope_parameters.insert(
        "full_attention".to_string(),
        Gemma4RopeParameters {
            rope_theta: 10_000.0,
            partial_rotary_factor: 1.0,
            rope_type: "default".to_string(),
        },
    );

    Gemma4ModelArgs {
        model_type: "gemma4".to_string(),
        text_config: serde_json::json!({
            "model_type": "gemma4_text",
            "hidden_size": 4,
            "num_hidden_layers": 1,
            "intermediate_size": 8,
            "num_attention_heads": 2,
            "head_dim": 2,
            "rms_norm_eps": 1e-6,
            "vocab_size": 8,
            "vocab_size_per_layer_input": 0,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": null,
            "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 0,
            "rope_traditional": false,
            "rope_parameters": rope_parameters,
            "sliding_window": 8,
            "sliding_window_pattern": 1,
            "max_position_embeddings": 4096,
            "attention_k_eq_v": false,
            "final_logit_softcapping": null,
            "use_double_wide_mlp": false,
            "enable_moe_block": false,
            "num_experts": null,
            "top_k_experts": null,
            "moe_intermediate_size": null,
            "layer_types": ["sliding_attention"],
            "quantization": null
        }),
        eos_token_id: Some(serde_json::json!([1])),
        quantization: None,
        quantization_config: None,
    }
}

fn tensor(values: &[f32], shape: &[i32]) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    mlxcel_core::from_slice_f32(values, shape)
}

fn insert_tensor(weights: &mut WeightMap, name: &str, values: &[f32], shape: &[i32]) {
    weights.insert(name.to_string(), tensor(values, shape));
}

fn seq_values(len: usize, start: f32, step: f32) -> Vec<f32> {
    (0..len).map(|idx| start + idx as f32 * step).collect()
}

fn concat_axis(
    parts: Vec<mlxcel_core::UniquePtr<mlxcel_core::MlxArray>>,
    axis: i32,
) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let mut iter = parts.into_iter();
    let first = iter.next().expect("concat_axis requires at least one part");
    iter.fold(first, |acc, part| {
        mlxcel_core::concatenate(&acc, &part, axis)
    })
}

fn slice_last_dim(
    tensor: &mlxcel_core::MlxArray,
    start: i32,
    end: i32,
) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let shape = mlxcel_core::array_shape(tensor);
    let mut starts = vec![0; shape.len()];
    let mut stops = shape.clone();
    let last = shape.len() - 1;
    starts[last] = start;
    stops[last] = end;
    mlxcel_core::slice(tensor, &starts, &stops)
}

fn make_test_weight_map() -> WeightMap {
    let mut weights = HashMap::new();
    insert_tensor(
        &mut weights,
        "model.embed_tokens.weight",
        &[
            0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30,
            1.40, 1.50, 1.60, 1.70, 1.80, 1.90, 2.00, 2.10, 2.20, 2.30, 2.40, 2.50, 2.60, 2.70,
            2.80, 2.90, 3.00, 3.10,
        ],
        &[8, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.self_attn.q_proj.weight",
        &[
            0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5, 0.3, 0.4, 0.5, 0.6, 0.4, 0.5, 0.6, 0.7,
        ],
        &[4, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.self_attn.k_proj.weight",
        &[
            0.7, 0.6, 0.5, 0.4, 0.6, 0.5, 0.4, 0.3, 0.5, 0.4, 0.3, 0.2, 0.4, 0.3, 0.2, 0.1,
        ],
        &[4, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.self_attn.v_proj.weight",
        &[
            0.05, 0.10, 0.15, 0.20, 0.10, 0.15, 0.20, 0.25, 0.15, 0.20, 0.25, 0.30, 0.20, 0.25,
            0.30, 0.35,
        ],
        &[4, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.self_attn.o_proj.weight",
        &[
            0.20, 0.10, 0.30, 0.40, 0.10, 0.30, 0.20, 0.40, 0.40, 0.30, 0.10, 0.20, 0.30, 0.40,
            0.20, 0.10,
        ],
        &[4, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.mlp.gate_proj.weight",
        &[
            0.10, 0.20, 0.30, 0.40, 0.20, 0.30, 0.40, 0.50, 0.30, 0.40, 0.50, 0.60, 0.40, 0.50,
            0.60, 0.70, 0.50, 0.60, 0.70, 0.80, 0.60, 0.70, 0.80, 0.90, 0.70, 0.80, 0.90, 1.00,
            0.80, 0.90, 1.00, 1.10,
        ],
        &[8, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.mlp.up_proj.weight",
        &[
            0.15, 0.25, 0.35, 0.45, 0.25, 0.35, 0.45, 0.55, 0.35, 0.45, 0.55, 0.65, 0.45, 0.55,
            0.65, 0.75, 0.55, 0.65, 0.75, 0.85, 0.65, 0.75, 0.85, 0.95, 0.75, 0.85, 0.95, 1.05,
            0.85, 0.95, 1.05, 1.15,
        ],
        &[8, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.mlp.down_proj.weight",
        &[
            0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35,
            0.40, 0.45, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.20, 0.25, 0.30, 0.35,
            0.40, 0.45, 0.50, 0.55,
        ],
        &[4, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.input_layernorm.weight",
        &[1.0, 1.0, 1.0, 1.0],
        &[4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.post_attention_layernorm.weight",
        &[1.0, 1.0, 1.0, 1.0],
        &[4],
    );
    insert_tensor(
        &mut weights,
        "model.norm.weight",
        &[1.0, 1.0, 1.0, 1.0],
        &[4],
    );
    insert_tensor(
        &mut weights,
        "lm_head.weight",
        &[
            0.10, 0.20, 0.30, 0.40, 0.20, 0.30, 0.40, 0.50, 0.30, 0.40, 0.50, 0.60, 0.40, 0.50,
            0.60, 0.70, 0.50, 0.60, 0.70, 0.80, 0.60, 0.70, 0.80, 0.90, 0.70, 0.80, 0.90, 1.00,
            0.80, 0.90, 1.00, 1.10,
        ],
        &[8, 4],
    );
    weights
}

fn make_test_qwen3_weight_map() -> WeightMap {
    let mut weights = make_test_weight_map();
    insert_tensor(
        &mut weights,
        "model.layers.0.self_attn.q_norm.weight",
        &[1.0, 1.0],
        &[2],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.self_attn.k_norm.weight",
        &[1.0, 1.0],
        &[2],
    );
    weights
}

fn make_test_qwen35_weight_map() -> WeightMap {
    let mut weights = HashMap::new();
    insert_tensor(
        &mut weights,
        "model.embed_tokens.weight",
        &seq_values(64, 0.01, 0.01),
        &[8, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        &seq_values(96, 0.01, 0.005),
        &[12, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.linear_attn.in_proj_z.weight",
        &seq_values(32, 0.02, 0.005),
        &[4, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.linear_attn.in_proj_b.weight",
        &seq_values(16, 0.03, 0.005),
        &[2, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.linear_attn.in_proj_a.weight",
        &seq_values(16, 0.04, 0.005),
        &[2, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.linear_attn.conv1d.weight",
        &seq_values(48, 0.05, 0.0025),
        &[12, 4, 1],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.linear_attn.dt_bias",
        &[0.1, 0.2],
        &[2],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.linear_attn.A_log",
        &[0.3, 0.4],
        &[2],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.linear_attn.norm.weight",
        &[1.0, 1.0],
        &[2],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.linear_attn.out_proj.weight",
        &seq_values(32, 0.06, 0.005),
        &[8, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.mlp.gate_proj.weight",
        &seq_values(64, 0.07, 0.005),
        &[8, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.mlp.up_proj.weight",
        &seq_values(64, 0.08, 0.005),
        &[8, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.mlp.down_proj.weight",
        &seq_values(64, 0.09, 0.005),
        &[8, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.input_layernorm.weight",
        &[1.0; 8],
        &[8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.post_attention_layernorm.weight",
        &[1.0; 8],
        &[8],
    );
    insert_tensor(&mut weights, "model.norm.weight", &[1.0; 8], &[8]);
    insert_tensor(
        &mut weights,
        "lm_head.weight",
        &seq_values(64, 0.1, 0.01),
        &[8, 8],
    );
    weights
}

fn make_test_qwen35_hybrid_weight_map() -> WeightMap {
    let mut weights = make_test_qwen35_weight_map();
    insert_tensor(
        &mut weights,
        "model.layers.1.self_attn.q_proj.weight",
        &seq_values(128, 0.11, 0.0025),
        &[16, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.1.self_attn.k_proj.weight",
        &seq_values(64, 0.12, 0.0025),
        &[8, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.1.self_attn.v_proj.weight",
        &seq_values(64, 0.13, 0.0025),
        &[8, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.1.self_attn.o_proj.weight",
        &seq_values(64, 0.14, 0.0025),
        &[8, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.1.self_attn.q_norm.weight",
        &[0.8, 0.9, 1.1, 1.2],
        &[4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.1.self_attn.k_norm.weight",
        &[1.2, 1.1, 0.9, 0.8],
        &[4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.1.mlp.gate_proj.weight",
        &seq_values(64, 0.15, 0.0025),
        &[8, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.1.mlp.up_proj.weight",
        &seq_values(64, 0.16, 0.0025),
        &[8, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.1.mlp.down_proj.weight",
        &seq_values(64, 0.17, 0.0025),
        &[8, 8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.1.input_layernorm.weight",
        &[0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
        &[8],
    );
    insert_tensor(
        &mut weights,
        "model.layers.1.post_attention_layernorm.weight",
        &[1.5, 1.4, 1.3, 1.2, 1.1, 1.0, 0.9, 0.8],
        &[8],
    );
    weights
}

fn make_test_hunyuan_v1_dense_weight_map() -> WeightMap {
    let mut weights = make_test_weight_map();
    insert_tensor(
        &mut weights,
        "model.layers.0.self_attn.query_layernorm.weight",
        &[1.0, 1.0],
        &[2],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.self_attn.key_layernorm.weight",
        &[1.0, 1.0],
        &[2],
    );
    weights
}

fn make_test_gemma3_weight_map() -> WeightMap {
    let mut weights = HashMap::new();
    insert_tensor(
        &mut weights,
        "model.embed_tokens.weight",
        &[
            0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30,
            1.40, 1.50, 1.60, 1.70, 1.80, 1.90, 2.00, 2.10, 2.20, 2.30, 2.40, 2.50, 2.60, 2.70,
            2.80, 2.90, 3.00, 3.10,
        ],
        &[8, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.self_attn.q_proj.weight",
        &[
            0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5, 0.3, 0.4, 0.5, 0.6, 0.4, 0.5, 0.6, 0.7,
        ],
        &[4, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.self_attn.k_proj.weight",
        &[0.7, 0.6, 0.5, 0.4, 0.6, 0.5, 0.4, 0.3],
        &[2, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.self_attn.v_proj.weight",
        &[0.05, 0.10, 0.15, 0.20, 0.10, 0.15, 0.20, 0.25],
        &[2, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.self_attn.o_proj.weight",
        &[
            0.20, 0.10, 0.30, 0.40, 0.10, 0.30, 0.20, 0.40, 0.40, 0.30, 0.10, 0.20, 0.30, 0.40,
            0.20, 0.10,
        ],
        &[4, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.self_attn.q_norm.weight",
        &[1.0, 1.0],
        &[2],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.self_attn.k_norm.weight",
        &[1.0, 1.0],
        &[2],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.mlp.gate_proj.weight",
        &[
            0.10, 0.20, 0.30, 0.40, 0.20, 0.30, 0.40, 0.50, 0.30, 0.40, 0.50, 0.60, 0.40, 0.50,
            0.60, 0.70, 0.50, 0.60, 0.70, 0.80, 0.60, 0.70, 0.80, 0.90, 0.70, 0.80, 0.90, 1.00,
            0.80, 0.90, 1.00, 1.10,
        ],
        &[8, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.mlp.up_proj.weight",
        &[
            0.15, 0.25, 0.35, 0.45, 0.25, 0.35, 0.45, 0.55, 0.35, 0.45, 0.55, 0.65, 0.45, 0.55,
            0.65, 0.75, 0.55, 0.65, 0.75, 0.85, 0.65, 0.75, 0.85, 0.95, 0.75, 0.85, 0.95, 1.05,
            0.85, 0.95, 1.05, 1.15,
        ],
        &[8, 4],
    );
    insert_tensor(
        &mut weights,
        "model.layers.0.mlp.down_proj.weight",
        &[
            0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35,
            0.40, 0.45, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.20, 0.25, 0.30, 0.35,
            0.40, 0.45, 0.50, 0.55,
        ],
        &[4, 8],
    );
    for norm_name in [
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.pre_feedforward_layernorm.weight",
        "model.layers.0.post_feedforward_layernorm.weight",
        "model.norm.weight",
    ] {
        insert_tensor(&mut weights, norm_name, &[1.0, 1.0, 1.0, 1.0], &[4]);
    }
    insert_tensor(
        &mut weights,
        "lm_head.weight",
        &[
            0.10, 0.20, 0.30, 0.40, 0.20, 0.30, 0.40, 0.50, 0.30, 0.40, 0.50, 0.60, 0.40, 0.50,
            0.60, 0.70, 0.50, 0.60, 0.70, 0.80, 0.60, 0.70, 0.80, 0.90, 0.70, 0.80, 0.90, 1.00,
            0.80, 0.90, 1.00, 1.10,
        ],
        &[8, 4],
    );
    weights
}

fn make_test_gemma4_weight_map() -> WeightMap {
    let mut weights = HashMap::new();
    insert_tensor(
        &mut weights,
        "language_model.model.embed_tokens.weight",
        &seq_values(32, 0.0, 0.1),
        &[8, 4],
    );
    insert_tensor(
        &mut weights,
        "language_model.model.layers.0.self_attn.q_proj.weight",
        &[
            0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5, 0.3, 0.4, 0.5, 0.6, 0.4, 0.5, 0.6, 0.7,
        ],
        &[4, 4],
    );
    insert_tensor(
        &mut weights,
        "language_model.model.layers.0.self_attn.k_proj.weight",
        &[0.7, 0.6, 0.5, 0.4, 0.6, 0.5, 0.4, 0.3],
        &[2, 4],
    );
    insert_tensor(
        &mut weights,
        "language_model.model.layers.0.self_attn.v_proj.weight",
        &[0.05, 0.10, 0.15, 0.20, 0.10, 0.15, 0.20, 0.25],
        &[2, 4],
    );
    insert_tensor(
        &mut weights,
        "language_model.model.layers.0.self_attn.o_proj.weight",
        &[
            0.20, 0.10, 0.30, 0.40, 0.10, 0.30, 0.20, 0.40, 0.40, 0.30, 0.10, 0.20, 0.30, 0.40,
            0.20, 0.10,
        ],
        &[4, 4],
    );
    insert_tensor(
        &mut weights,
        "language_model.model.layers.0.self_attn.q_norm.weight",
        &[1.0, 1.0],
        &[2],
    );
    insert_tensor(
        &mut weights,
        "language_model.model.layers.0.self_attn.k_norm.weight",
        &[1.0, 1.0],
        &[2],
    );
    insert_tensor(
        &mut weights,
        "language_model.model.layers.0.mlp.gate_proj.weight",
        &seq_values(32, 0.01, 0.01),
        &[8, 4],
    );
    insert_tensor(
        &mut weights,
        "language_model.model.layers.0.mlp.up_proj.weight",
        &seq_values(32, 0.02, 0.01),
        &[8, 4],
    );
    insert_tensor(
        &mut weights,
        "language_model.model.layers.0.mlp.down_proj.weight",
        &seq_values(32, 0.03, 0.01),
        &[4, 8],
    );
    for norm in [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ] {
        insert_tensor(
            &mut weights,
            &format!("language_model.model.layers.0.{norm}.weight"),
            &[1.0, 1.0, 1.0, 1.0],
            &[4],
        );
    }
    insert_tensor(
        &mut weights,
        "language_model.model.layers.0.layer_scalar",
        &[1.0],
        &[1],
    );
    insert_tensor(
        &mut weights,
        "language_model.model.norm.weight",
        &[1.0, 1.0, 1.0, 1.0],
        &[4],
    );
    weights
}

fn make_tp_llama_model(tp_size: usize) -> TensorParallelLlamaModel {
    let args = make_test_model_args();
    let weights = make_test_weight_map();
    let plan = generate_shard_plan(
        "llama",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(tp_size),
    )
    .unwrap();
    TensorParallelLlamaModel::from_full_weights(&args, &weights, &plan).unwrap()
}

/// #2729: the setter reaches every rank, and the model reports the new ids.
#[test]
fn tensor_parallel_llama_set_eos_token_ids_updates_every_rank() {
    let mut model = make_tp_llama_model(2);
    model.set_eos_token_ids(vec![1, 7]);
    assert_eq!(model.ranks.len(), 2);
    for rank in &model.ranks {
        assert_eq!(LanguageModel::eos_token_ids(rank), vec![1, 7]);
    }
    assert_eq!(LanguageModel::eos_token_ids(&model), vec![1, 7]);
}

fn make_tp_qwen3_model(tp_size: usize) -> TensorParallelQwen3Model {
    let args = make_test_qwen3_args();
    let weights = make_test_qwen3_weight_map();
    let plan = generate_shard_plan(
        "qwen3",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(tp_size),
    )
    .unwrap();
    TensorParallelQwen3Model::from_full_weights(&args, &weights, &plan).unwrap()
}

fn make_tp_qwen35_model(tp_size: usize) -> TensorParallelQwen35Model {
    let args = make_test_qwen35_hybrid_args();
    let weights = make_test_qwen35_hybrid_weight_map();
    let plan = generate_shard_plan(
        "qwen3_5",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(tp_size),
    )
    .unwrap();
    TensorParallelQwen35Model::from_full_weights(&args, &weights, &plan, None).unwrap()
}

fn make_tp_ernie45_model(tp_size: usize) -> TensorParallelErnie45Model {
    let args = make_test_ernie45_args();
    let weights = make_test_weight_map();
    let plan = generate_shard_plan(
        "ernie4_5",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(tp_size),
    )
    .unwrap();
    TensorParallelErnie45Model::from_full_weights(&args, &weights, &plan).unwrap()
}

fn make_tp_hunyuan_v1_dense_model(tp_size: usize) -> TensorParallelHunyuanV1DenseModel {
    let args = make_test_hunyuan_v1_dense_args();
    let weights = make_test_hunyuan_v1_dense_weight_map();
    let plan = generate_shard_plan(
        "hunyuan_v1_dense",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(tp_size),
    )
    .unwrap();
    TensorParallelHunyuanV1DenseModel::from_full_weights(&args, &weights, &plan).unwrap()
}

fn make_tp_gemma3_model(tp_size: usize) -> TensorParallelGemma3Model {
    let args = make_test_gemma3_args();
    let weights = make_test_gemma3_weight_map();
    let plan = generate_shard_plan(
        "gemma3_text",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(tp_size),
    )
    .unwrap();
    TensorParallelGemma3Model::from_full_weights(&args, &weights, &plan).unwrap()
}

fn assert_tp_batched_decode_contract<M: LanguageModel>(model: &M) {
    assert_eq!(model.batched_decode_kind(), BatchedDecodeKind::Native);
    assert_batched_decode_matches_sequential_with_ids(
        model,
        &[&[1], &[2, 3], &[4, 5, 6, 7]],
        &[2, 4, 6],
        1e-4,
    );
    assert_single_row_batch_is_single_sequence_forward_with_ids(model, &[1, 3, 5], 7);
    assert_empty_batch_returns_empty_logits(model);
}

macro_rules! tp_batched_decode_test {
    ($name:ident, $builder:ident, $tp_size:literal) => {
        #[test]
        fn $name() {
            let _guard = crate::models::embedding_test_support::mlx_test_guard();
            assert_tp_batched_decode_contract(&$builder($tp_size));
        }
    };
}

tp_batched_decode_test!(
    tensor_parallel_llama_tp2_native_batched_decode,
    make_tp_llama_model,
    2
);
tp_batched_decode_test!(
    tensor_parallel_llama_tp1_native_batched_decode,
    make_tp_llama_model,
    1
);
tp_batched_decode_test!(
    tensor_parallel_qwen3_tp2_native_batched_decode,
    make_tp_qwen3_model,
    2
);
tp_batched_decode_test!(
    tensor_parallel_qwen3_tp1_native_batched_decode,
    make_tp_qwen3_model,
    1
);
tp_batched_decode_test!(
    tensor_parallel_qwen35_tp2_native_batched_decode,
    make_tp_qwen35_model,
    2
);
tp_batched_decode_test!(
    tensor_parallel_qwen35_tp1_native_batched_decode,
    make_tp_qwen35_model,
    1
);
tp_batched_decode_test!(
    tensor_parallel_ernie45_tp2_native_batched_decode,
    make_tp_ernie45_model,
    2
);
tp_batched_decode_test!(
    tensor_parallel_ernie45_tp1_native_batched_decode,
    make_tp_ernie45_model,
    1
);
tp_batched_decode_test!(
    tensor_parallel_hunyuan_v1_dense_tp2_native_batched_decode,
    make_tp_hunyuan_v1_dense_model,
    2
);
tp_batched_decode_test!(
    tensor_parallel_hunyuan_v1_dense_tp1_native_batched_decode,
    make_tp_hunyuan_v1_dense_model,
    1
);
tp_batched_decode_test!(
    tensor_parallel_gemma3_tp2_native_batched_decode,
    make_tp_gemma3_model,
    2
);
tp_batched_decode_test!(
    tensor_parallel_gemma3_tp1_native_batched_decode,
    make_tp_gemma3_model,
    1
);

fn qwen35_decode_rows(
    model: &TensorParallelQwen35Model,
    seq_ids: &[SequenceId],
    caches: &mut [Vec<KVCache>],
    tokens: &[i32],
) -> Vec<mlxcel_core::UniquePtr<mlxcel_core::MlxArray>> {
    caches
        .iter_mut()
        .zip(seq_ids)
        .zip(tokens)
        .map(|((cache, &seq_id), &token)| {
            let input = mlxcel_core::from_slice_i32(&[token], &[1, 1]);
            let logits =
                model.forward_with_sequence_id(&input, Some(seq_id), cache.as_mut_slice(), None);
            mlxcel_core::eval(&logits);
            logits
        })
        .collect()
}

fn assert_batched_rows_close(
    actual: &mlxcel_core::MlxArray,
    expected: &[mlxcel_core::UniquePtr<mlxcel_core::MlxArray>],
    tolerance: f64,
) {
    let shape = mlxcel_core::array_shape(actual);
    assert_eq!(shape, vec![expected.len() as i32, 1, 8]);
    for (row_idx, expected) in expected.iter().enumerate() {
        let actual_row = mlxcel_core::slice(
            actual,
            &[row_idx as i32, 0, 0],
            &[row_idx as i32 + 1, 1, shape[2]],
        );
        let close = mlxcel_core::allclose(&actual_row, expected, tolerance, tolerance);
        assert!(
            mlxcel_core::item_bool(&close),
            "Qwen3.5 lifecycle row {row_idx} differs beyond {tolerance}"
        );
    }
}

fn qwen35_batched_step(
    model: &TensorParallelQwen35Model,
    seq_ids: &[SequenceId],
    caches: &mut [Vec<KVCache>],
    tokens: &[i32],
) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let input = mlxcel_core::from_slice_i32(tokens, &[tokens.len() as i32, 1]);
    let mut rows: Vec<&mut [KVCache]> = caches.iter_mut().map(Vec::as_mut_slice).collect();
    let logits = model.forward_batched_with_ids(&input, Some(seq_ids), &mut rows, None);
    mlxcel_core::eval(&logits);
    logits
}

#[test]
fn tensor_parallel_qwen35_tp2_preserves_mixed_and_released_sequence_state() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let sequential = make_tp_qwen35_model(2);
    let batched = make_tp_qwen35_model(2);
    let seq_ids = [SequenceId::from_raw(50_001), SequenceId::from_raw(50_002)];
    for &seq_id in &seq_ids {
        sequential.prepare_sequence_state(seq_id);
        batched.prepare_sequence_state(seq_id);
    }

    let mut sequential_caches = vec![sequential.make_caches(), sequential.make_caches()];
    let mut batched_caches = vec![batched.make_caches(), batched.make_caches()];
    let established_prompt = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let sequential_prefill = sequential.forward_with_sequence_id(
        &established_prompt,
        Some(seq_ids[0]),
        &mut sequential_caches[0],
        None,
    );
    let batched_prefill = batched.forward_with_sequence_id(
        &established_prompt,
        Some(seq_ids[0]),
        &mut batched_caches[0],
        None,
    );
    mlxcel_core::eval(&sequential_prefill);
    mlxcel_core::eval(&batched_prefill);

    let expected = qwen35_decode_rows(&sequential, &seq_ids, &mut sequential_caches, &[3, 4]);
    let actual = qwen35_batched_step(&batched, &seq_ids, &mut batched_caches, &[3, 4]);
    assert_batched_rows_close(&actual, &expected, 1e-4);
    assert_eq!(
        batched_caches
            .iter()
            .map(|layers| layers[0].offset)
            .collect::<Vec<_>>(),
        vec![3, 1]
    );

    sequential.release_sequence_state_by_id(seq_ids[0]);
    sequential.release_sequence_state(&mut sequential_caches[0]);
    sequential.prepare_sequence_state(seq_ids[0]);
    batched.release_sequence_state_by_id(seq_ids[0]);
    batched.release_sequence_state(&mut batched_caches[0]);
    batched.prepare_sequence_state(seq_ids[0]);

    let expected = qwen35_decode_rows(&sequential, &seq_ids, &mut sequential_caches, &[5, 6]);
    let actual = qwen35_batched_step(&batched, &seq_ids, &mut batched_caches, &[5, 6]);
    assert_batched_rows_close(&actual, &expected, 1e-4);
    assert_eq!(
        batched_caches
            .iter()
            .map(|layers| layers[0].offset)
            .collect::<Vec<_>>(),
        vec![1, 2]
    );

    for (row_idx, &seq_id) in seq_ids.iter().enumerate() {
        sequential.release_sequence_state_by_id(seq_id);
        sequential.release_sequence_state(&mut sequential_caches[row_idx]);
        batched.release_sequence_state_by_id(seq_id);
        batched.release_sequence_state(&mut batched_caches[row_idx]);
    }
}

#[test]
fn logical_weight_name_maps_auxiliary_quantization_keys_to_weight_name() {
    assert_eq!(
        logical_weight_name("model.layers.0.self_attn.q_proj.scales"),
        "model.layers.0.self_attn.q_proj.weight"
    );
    assert_eq!(
        logical_weight_name("model.layers.0.self_attn.q_proj.biases"),
        "model.layers.0.self_attn.q_proj.weight"
    );
}

#[test]
fn validate_supported_runtime_accepts_llama_replicated_path() {
    let dir = std::env::temp_dir().join(format!("mlxcel-tp-llama-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "llama",
            "num_hidden_layers": 1
        }"#,
    )
    .unwrap();

    let support = validate_supported_runtime(&dir, ShardConfig::with_tp_size(2), None).unwrap();
    assert!(!support.force_no_batch);

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_supported_runtime_accepts_qwen3_replicated_path() {
    let dir = std::env::temp_dir().join(format!("mlxcel-tp-qwen3-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "qwen3",
            "num_hidden_layers": 1
        }"#,
    )
    .unwrap();

    let support = validate_supported_runtime(&dir, ShardConfig::with_tp_size(2), None).unwrap();
    assert!(!support.force_no_batch);

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_supported_runtime_accepts_qwen35_replicated_path() {
    let dir = std::env::temp_dir().join(format!("mlxcel-tp-qwen35-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "qwen3_5",
            "num_hidden_layers": 24
        }"#,
    )
    .unwrap();

    let support = validate_supported_runtime(&dir, ShardConfig::with_tp_size(2), None).unwrap();
    assert!(!support.force_no_batch);

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_supported_runtime_accepts_qwen2_replicated_path() {
    let dir = std::env::temp_dir().join(format!("mlxcel-tp-qwen2-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "qwen2",
            "num_hidden_layers": 24
        }"#,
    )
    .unwrap();

    let support = validate_supported_runtime(&dir, ShardConfig::with_tp_size(2), None).unwrap();
    assert!(!support.force_no_batch);

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_supported_runtime_accepts_ernie45_replicated_path() {
    let dir = std::env::temp_dir().join(format!("mlxcel-tp-ernie45-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "ernie4_5",
            "num_hidden_layers": 18
        }"#,
    )
    .unwrap();

    let support = validate_supported_runtime(&dir, ShardConfig::with_tp_size(2), None).unwrap();
    assert!(!support.force_no_batch);

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_supported_runtime_accepts_hunyuan_v1_dense_replicated_path() {
    let dir = std::env::temp_dir().join(format!(
        "mlxcel-tp-hunyuan-v1-dense-{}",
        uuid::Uuid::new_v4()
    ));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "hunyuan_v1_dense",
            "num_hidden_layers": 32
        }"#,
    )
    .unwrap();

    let support = validate_supported_runtime(&dir, ShardConfig::with_tp_size(2), None).unwrap();
    assert!(!support.force_no_batch);

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_supported_runtime_accepts_gemma3_replicated_path() {
    let dir = std::env::temp_dir().join(format!("mlxcel-tp-gemma3-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "gemma3_text",
            "num_hidden_layers": 26
        }"#,
    )
    .unwrap();

    let support = validate_supported_runtime(&dir, ShardConfig::with_tp_size(2), None).unwrap();
    assert!(!support.force_no_batch);

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn validate_supported_runtime_accepts_gemma4_replicated_path() {
    let dir = std::env::temp_dir().join(format!("mlxcel-tp-gemma4-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "num_hidden_layers": 26
            }
        }"#,
    )
    .unwrap();

    let support = validate_supported_runtime(&dir, ShardConfig::with_tp_size(2), None).unwrap();
    assert!(!support.force_no_batch);

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn tensor_parallel_llama_matches_full_model_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_model_args();
    let weights = make_test_weight_map();
    let full = Llama3Model::from_weights(&weights, &args).unwrap();
    let plan = generate_shard_plan(
        "llama",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    let tp = TensorParallelLlamaModel::from_full_weights(&args, &weights, &plan).unwrap();

    let input_ids = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let mut full_caches = full.make_caches();
    let mut tp_caches = tp.make_caches();
    let full_logits = full.forward(&input_ids, &mut full_caches, None);
    let tp_logits = tp.forward(&input_ids, &mut tp_caches, None);
    let close = mlxcel_core::allclose(&full_logits, &tp_logits, 1e-4, 1e-4);
    assert!(mlxcel_core::item_bool(&close));
}

#[test]
fn local_llama_args_preserves_computed_head_dim_when_config_omits_it() {
    let args = LlamaModelArgs {
        model_type: "llama".to_string(),
        max_position_embeddings: None,
        hidden_size: 896,
        num_hidden_layers: 1,
        intermediate_size: 4864,
        num_attention_heads: 14,
        rms_norm_eps: 1e-5,
        vocab_size: 1024,
        head_dim: None,
        num_key_value_heads: Some(2),
        attention_bias: false,
        mlp_bias: false,
        rope_theta: 1_000_000.0,
        rope_scaling: None,
        quantization: None,
        quantization_config: None,
        tie_word_embeddings: true,
        rope_traditional: false,
        eos_token_id: None,
        checkpoint_label: None,
    };
    let plan = generate_shard_plan("llama", 1, &ShardConfig::with_tp_size(2)).unwrap();

    let local = local_llama_args(&args, &plan).unwrap();

    assert_eq!(local.head_dim, Some(64));
    assert_eq!(local.num_attention_heads, 7);
}

#[test]
fn tensor_parallel_llama_propagates_rope_scaling_to_every_rank() {
    // Same argument as the rotation convention below, for the frequency table
    // (#1355). `from_model_dir` parses `config.json` straight into the shared
    // args and `local_llama_args` clones them per rank, so the table travels by
    // construction; asserting it is what stops that from ceasing to be true in
    // silence. A rank that rotated at the unscaled base while its peers used
    // the banded table would still produce correctly shaped activations and a
    // fluent result.
    let config_str = crate::models::sanitize_config_json(
        r#"{
            "model_type": "llama",
            "hidden_size": 4,
            "num_hidden_layers": 1,
            "intermediate_size": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 2,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "vocab_size": 8,
            "rope_scaling": {
                "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192, "rope_type": "llama3"
            }
        }"#,
    );
    let args: LlamaModelArgs = serde_json::from_str(&config_str).unwrap();
    assert!(
        args.rope_scaling_kind().freqs().is_some(),
        "the runtime parses config.json with no conversion step, so the block must survive \
         the parse and resolve to a table"
    );

    let plan = generate_shard_plan(
        "llama",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    assert!(
        local_llama_args(&args, &plan)
            .unwrap()
            .rope_scaling_kind()
            .freqs()
            .is_some(),
        "the rank-local config must keep the frequency table while it edits the sharded \
         dimensions"
    );
}

#[test]
fn tensor_parallel_llama_propagates_rope_traditional_to_every_rank() {
    // #931 made `rope_traditional` deserializable, which puts the flag on the
    // tensor-parallel path for the first time: `from_model_dir` parses
    // `config.json` straight into the shared args and `local_llama_args` clones
    // them per rank. That the clone carries the flag is obvious from reading the
    // code and is exactly the kind of thing that stops being true silently, so
    // it is asserted rather than inferred.
    //
    // The failure this guards against is invisible from the output: a rank that
    // rotated split-half while its peers rotated interleaved would still produce
    // correctly shaped activations and a fluent result, since the two
    // conventions differ only in values.
    let config_str = crate::models::sanitize_config_json(
        r#"{
            "model_type": "llama",
            "hidden_size": 4,
            "num_hidden_layers": 1,
            "intermediate_size": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 2,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "vocab_size": 8,
            "rope_traditional": true
        }"#,
    );
    let args: LlamaModelArgs = serde_json::from_str(&config_str).unwrap();
    assert!(
        args.rope_traditional,
        "the runtime parses config.json with no conversion step, so the key must survive the parse"
    );

    let plan = generate_shard_plan(
        "llama",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    assert!(
        local_llama_args(&args, &plan).unwrap().rope_traditional,
        "the rank-local config must keep the convention while it edits the sharded dimensions"
    );

    let weights = make_test_weight_map();
    let tp = TensorParallelLlamaModel::from_full_weights(&args, &weights, &plan).unwrap();
    assert_eq!(tp.ranks.len(), plan.tp_size);
    for (rank, model) in tp.ranks.iter().enumerate() {
        assert_eq!(model.layers.len(), args.num_hidden_layers);
        for (layer, block) in model.layers.iter().enumerate() {
            assert!(
                block.self_attn.rope_traditional,
                "rank {rank} layer {layer} would rotate split-half against its peers"
            );
        }
    }

    // The default direction, on the same plan: nothing invents the flag.
    let mut split_half = args.clone();
    split_half.rope_traditional = false;
    let split_half_tp =
        TensorParallelLlamaModel::from_full_weights(&split_half, &weights, &plan).unwrap();
    assert!(
        split_half_tp
            .ranks
            .iter()
            .flat_map(|model| model.layers.iter())
            .all(|block| !block.self_attn.rope_traditional)
    );
}

#[test]
fn tensor_parallel_qwen3_propagates_rope_scaling_to_every_rank() {
    // Qwen3's tensor-parallel runtime parses `config.json` straight into the
    // model args and then clones those args per rank before editing head counts.
    // A rank that reset `rope_scaling` to the plain table would still produce
    // correctly shaped activations, so the scale is asserted on the local args
    // and on the built rank models.
    let config_str = crate::models::sanitize_config_json(
        r#"{
            "model_type": "qwen3",
            "hidden_size": 4,
            "num_hidden_layers": 1,
            "intermediate_size": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 2,
            "rms_norm_eps": 1e-5,
            "vocab_size": 8,
            "tie_word_embeddings": false,
            "rope_scaling": {"rope_type": "linear", "factor": 8.0}
        }"#,
    );
    let mut args: Qwen3ModelArgs = serde_json::from_str(&config_str).unwrap();
    args.set_checkpoint_label(std::path::Path::new("models/qwen3-tp-scaled-test"));
    assert_eq!(args.rope_scaling_kind().scale(), 0.125);

    let plan = generate_shard_plan(
        "qwen3",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    let local_args = local_qwen3_args(&args, &plan).unwrap();
    assert_eq!(
        local_args.rope_scaling_kind().scale(),
        0.125,
        "the rank-local config must keep linear rope_scaling while it edits sharded dimensions"
    );
    assert_eq!(local_args.model_label(), "qwen3-tp-scaled-test");

    let weights = make_test_qwen3_weight_map();
    let tp = TensorParallelQwen3Model::from_full_weights(&args, &weights, &plan).unwrap();
    assert_eq!(tp.ranks.len(), plan.tp_size);
    for (rank, model) in tp.ranks.iter().enumerate() {
        for (layer, block) in model.layers.iter().enumerate() {
            assert_eq!(
                block.self_attn.rope_scale, 0.125,
                "rank {rank} layer {layer} would rotate at an unscaled Qwen3 position"
            );
            assert!(block.self_attn.rope_freqs.is_none());
        }
    }
}

#[test]
fn tensor_parallel_qwen2_matches_full_model_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_model_args();
    let weights = make_test_weight_map();
    let full = Qwen2Model::from_weights(&weights, &args).unwrap();
    let plan = generate_shard_plan(
        "qwen2",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    let tp = TensorParallelLlamaModel::from_full_weights(&args, &weights, &plan).unwrap();

    let input_ids = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let mut full_caches = full.make_caches();
    let mut tp_caches = tp.make_caches();
    let full_logits = full.forward(&input_ids, &mut full_caches, None);
    let tp_logits = tp.forward(&input_ids, &mut tp_caches, None);
    let close = mlxcel_core::allclose(&full_logits, &tp_logits, 1e-4, 1e-4);
    assert!(mlxcel_core::item_bool(&close));
}

#[test]
fn tensor_parallel_qwen3_matches_full_model_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_qwen3_args();
    let weights = make_test_qwen3_weight_map();
    let full = Qwen3Model::from_weights(&weights, &args).unwrap();
    let plan = generate_shard_plan(
        "qwen3",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    let tp = TensorParallelQwen3Model::from_full_weights(&args, &weights, &plan).unwrap();

    let input_ids = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let mut full_caches = full.make_caches();
    let mut tp_caches = tp.make_caches();
    let full_logits = full.forward(&input_ids, &mut full_caches, None);
    let tp_logits = tp.forward(&input_ids, &mut tp_caches, None);
    let close = mlxcel_core::allclose(&full_logits, &tp_logits, 1e-4, 1e-4);
    assert!(mlxcel_core::item_bool(&close));
}

#[test]
fn tensor_parallel_qwen35_matches_full_model_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_qwen35_args();
    let weights = make_test_qwen35_weight_map();
    let full = Qwen35Model::from_weights(&weights, &args).unwrap();
    let plan = generate_shard_plan(
        "qwen3_5",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    let tp = TensorParallelQwen35Model::from_full_weights(&args, &weights, &plan, None).unwrap();

    let input_ids = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let mut full_caches = full.make_caches();
    let mut tp_caches = tp.make_caches();
    let full_logits = full.forward(&input_ids, &mut full_caches, None);
    let tp_logits = tp.forward(&input_ids, &mut tp_caches, None);
    let close = mlxcel_core::allclose(&full_logits, &tp_logits, 1e-4, 1e-4);
    assert!(mlxcel_core::item_bool(&close));
}

#[test]
#[ignore = "requires local qwen3.5 large weights and CUDA runtime"]
fn tensor_parallel_qwen35_text_only_9b_debug_linear_attn_stages() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("qwen3.5-9b-4bit");
    if !model_dir.exists() {
        eprintln!(
            "Skipping test: model directory not found at {}",
            model_dir.display()
        );
        return;
    }

    let config_path = model_dir.join("config.json");
    let config_str = fs::read_to_string(&config_path).unwrap();
    let config_str = crate::models::sanitize_config_json(&config_str);
    let config_json: serde_json::Value = serde_json::from_str(&config_str).unwrap();
    let mut text_config = config_json
        .get("text_config")
        .cloned()
        .unwrap_or_else(|| config_json.clone());
    if text_config.get("quantization").is_none()
        && let Some(quantization) = config_json.get("quantization")
    {
        text_config
            .as_object_mut()
            .unwrap()
            .insert("quantization".to_string(), quantization.clone());
    }
    let args: Qwen35Config = serde_json::from_value(text_config).unwrap();
    let mut weights = super::load_qwen35_tp_text_weights(&model_dir, &config_json, &args).unwrap();
    super::ensure_qwen35_lm_head_weights(&mut weights);

    let full = Qwen35Model::from_weights(&weights, &args).unwrap();
    let plan = generate_shard_plan(
        "qwen3_5",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    let tp = TensorParallelQwen35Model::from_full_weights(&args, &weights, &plan, None).unwrap();

    let input_ids = mlxcel_core::from_slice_i32(&[11, 22, 33, 44], &[1, 4]);
    let hidden = full.embed_tokens.forward(&input_ids);
    let attn_norm = full.layers[0].input_layernorm.forward(&hidden);
    let mask = mlxcel_core::astype(
        &mlxcel_core::from_slice_i32(&[1, 1, 1, 1], &[1, 4]),
        mlxcel_core::dtype::BOOL,
    );

    let full_attn = match &full.layers[0].attention {
        crate::models::qwen3_5::Qwen35AttentionVariant::Linear(attn) => attn,
        _ => panic!("expected linear attention in layer 0"),
    };
    let full_dbg = full_attn.debug_prefill_no_cache(&attn_norm, Some(&mask));
    let full_runtime_attn = full_attn.forward(&attn_norm, None, None);

    let local_k_dim =
        ((args.linear_num_key_heads * args.linear_key_head_dim) / plan.tp_size) as i32;
    let local_v_dim =
        ((args.linear_num_value_heads * args.linear_value_head_dim) / plan.tp_size) as i32;

    let mut qkv_q_parts = Vec::new();
    let mut qkv_k_parts = Vec::new();
    let mut qkv_v_parts = Vec::new();
    let mut z_parts = Vec::new();
    let mut b_parts = Vec::new();
    let mut a_parts = Vec::new();
    let mut conv_q_parts = Vec::new();
    let mut conv_k_parts = Vec::new();
    let mut conv_v_parts = Vec::new();
    let mut q_parts = Vec::new();
    let mut k_parts = Vec::new();
    let mut v_parts = Vec::new();
    let mut beta_parts = Vec::new();
    let mut g_parts = Vec::new();
    let mut gated_parts = Vec::new();
    let mut normed_parts = Vec::new();
    let mut projected_parts = Vec::new();

    for rank in &tp.ranks {
        let rank_attn = match &rank.layers[0].attention {
            crate::models::qwen3_5::Qwen35AttentionVariant::Linear(attn) => attn,
            _ => panic!("expected linear attention in rank layer 0"),
        };
        let dbg = rank_attn.debug_prefill_no_cache(&attn_norm, Some(&mask));
        qkv_q_parts.push(slice_last_dim(&dbg.qkv, 0, local_k_dim));
        qkv_k_parts.push(slice_last_dim(&dbg.qkv, local_k_dim, local_k_dim * 2));
        qkv_v_parts.push(slice_last_dim(
            &dbg.qkv,
            local_k_dim * 2,
            local_k_dim * 2 + local_v_dim,
        ));
        z_parts.push(mlxcel_core::reshape(&dbg.z, &[1, 4, -1]));
        b_parts.push(dbg.b_proj);
        a_parts.push(dbg.a);
        conv_q_parts.push(slice_last_dim(&dbg.conv_out, 0, local_k_dim));
        conv_k_parts.push(slice_last_dim(&dbg.conv_out, local_k_dim, local_k_dim * 2));
        conv_v_parts.push(slice_last_dim(
            &dbg.conv_out,
            local_k_dim * 2,
            local_k_dim * 2 + local_v_dim,
        ));
        q_parts.push(mlxcel_core::reshape(&dbg.q, &[1, 4, -1]));
        k_parts.push(mlxcel_core::reshape(&dbg.k, &[1, 4, -1]));
        v_parts.push(mlxcel_core::reshape(&dbg.v, &[1, 4, -1]));
        beta_parts.push(dbg.beta);
        g_parts.push(dbg.g);
        gated_parts.push(mlxcel_core::reshape(&dbg.gated_out, &[1, 4, -1]));
        normed_parts.push(dbg.normed_out);
        projected_parts.push(dbg.projected);
    }

    let recon_qkv = {
        let q = concat_axis(qkv_q_parts, -1);
        let k = concat_axis(qkv_k_parts, -1);
        let qk = mlxcel_core::concatenate(&q, &k, -1);
        let v = concat_axis(qkv_v_parts, -1);
        mlxcel_core::concatenate(&qk, &v, -1)
    };
    let recon_z = concat_axis(z_parts, -1);
    let recon_b = concat_axis(b_parts, -1);
    let recon_a = concat_axis(a_parts, -1);
    let recon_conv = {
        let q = concat_axis(conv_q_parts, -1);
        let k = concat_axis(conv_k_parts, -1);
        let qk = mlxcel_core::concatenate(&q, &k, -1);
        let v = concat_axis(conv_v_parts, -1);
        mlxcel_core::concatenate(&qk, &v, -1)
    };
    let recon_q = concat_axis(q_parts, -1);
    let recon_k = concat_axis(k_parts, -1);
    let recon_v = concat_axis(v_parts, -1);
    let recon_beta = concat_axis(beta_parts, -1);
    let recon_g = concat_axis(g_parts, -1);
    let recon_gated = concat_axis(gated_parts, -1);
    let recon_normed = concat_axis(normed_parts, -1);
    let recon_projected = super::reduce_sum_f32(projected_parts);
    let tp_runtime_hidden_parts: Vec<_> = tp
        .ranks
        .iter()
        .map(|rank| match &rank.layers[0].attention {
            crate::models::qwen3_5::Qwen35AttentionVariant::Linear(attn) => {
                attn.forward_hidden_tp(&attn_norm, None, None)
            }
            _ => panic!("expected linear attention in rank layer 0"),
        })
        .collect();
    let tp_runtime_attn = tp.full_linear_out_projs[0]
        .as_ref()
        .unwrap()
        .forward(&super::concat_last_dim(tp_runtime_hidden_parts));

    let full_z = mlxcel_core::reshape(&full_dbg.z, &[1, 4, -1]);
    let full_q = mlxcel_core::reshape(&full_dbg.q, &[1, 4, -1]);
    let full_k = mlxcel_core::reshape(&full_dbg.k, &[1, 4, -1]);
    let full_v = mlxcel_core::reshape(&full_dbg.v, &[1, 4, -1]);
    let full_gated = mlxcel_core::reshape(&full_dbg.gated_out, &[1, 4, -1]);

    for (stage, lhs, rhs) in [
        ("qkv", &full_dbg.qkv, &recon_qkv),
        ("z", &full_z, &recon_z),
        ("b", &full_dbg.b_proj, &recon_b),
        ("a", &full_dbg.a, &recon_a),
        ("conv", &full_dbg.conv_out, &recon_conv),
        ("q", &full_q, &recon_q),
        ("k", &full_k, &recon_k),
        ("v", &full_v, &recon_v),
        ("beta", &full_dbg.beta, &recon_beta),
        ("g", &full_dbg.g, &recon_g),
        ("gated", &full_gated, &recon_gated),
        ("normed", &full_dbg.normed_out, &recon_normed),
        ("projected", &full_dbg.projected, &recon_projected),
    ] {
        let close = mlxcel_core::allclose(lhs, rhs, 1e-4, 1e-4);
        eprintln!("{stage}_close={}", mlxcel_core::item_bool(&close));
    }

    let runtime_attn_close =
        mlxcel_core::allclose(&full_runtime_attn, &tp_runtime_attn, 1e-4, 1e-4);
    eprintln!(
        "runtime_attn_close={}",
        mlxcel_core::item_bool(&runtime_attn_close)
    );

    let projected_close = mlxcel_core::allclose(&full_dbg.projected, &recon_projected, 1e-4, 1e-4);
    assert!(mlxcel_core::item_bool(&projected_close));
}

#[test]
#[ignore = "requires local qwen3.5 large weights and CUDA runtime"]
fn tensor_parallel_qwen35_text_only_9b_prefill_logits_match_full_model() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("qwen3.5-9b-4bit");
    if !model_dir.exists() {
        eprintln!(
            "Skipping test: model directory not found at {}",
            model_dir.display()
        );
        return;
    }

    let config_path = model_dir.join("config.json");
    let config_str = fs::read_to_string(&config_path).unwrap();
    let config_str = crate::models::sanitize_config_json(&config_str);
    let config_json: serde_json::Value = serde_json::from_str(&config_str).unwrap();
    let mut text_config = config_json
        .get("text_config")
        .cloned()
        .unwrap_or_else(|| config_json.clone());
    if text_config.get("quantization").is_none()
        && let Some(quantization) = config_json.get("quantization")
    {
        text_config
            .as_object_mut()
            .unwrap()
            .insert("quantization".to_string(), quantization.clone());
    }
    let args: Qwen35Config = serde_json::from_value(text_config).unwrap();
    let mut weights = super::load_qwen35_tp_text_weights(&model_dir, &config_json, &args).unwrap();
    super::ensure_qwen35_lm_head_weights(&mut weights);
    let mrope = super::qwen35_mrope_params(&args);

    let mut full = Qwen35Model::from_weights(&weights, &args).unwrap();
    if let Some((mrope_section, rope_theta, rope_dims)) = mrope.clone() {
        full.set_mrope(mrope_section, rope_theta, rope_dims);
    }
    let plan = generate_shard_plan(
        "qwen3_5",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    let tp = TensorParallelQwen35Model::from_full_weights(&args, &weights, &plan, mrope).unwrap();

    let input_ids = mlxcel_core::from_slice_i32(&[11, 22, 33, 44], &[1, 4]);
    let mut full_caches = full.make_caches();
    let mut tp_caches = tp.make_caches();
    let full_logits = full.forward(&input_ids, &mut full_caches, None);
    let tp_logits = tp.forward(&input_ids, &mut tp_caches, None);
    let close = mlxcel_core::allclose(&full_logits, &tp_logits, 1e-4, 1e-4);
    assert!(mlxcel_core::item_bool(&close));
}

#[test]
#[ignore = "requires local qwen3.5 large weights and CUDA runtime"]
fn tensor_parallel_qwen35_text_only_9b_debug_layerwise_runtime_divergence() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    run_qwen35_text_only_layerwise_runtime_divergence("qwen3.5-9b-4bit", 2);
}

#[test]
#[ignore = "requires local qwen3.5 large weights and CUDA runtime"]
fn tensor_parallel_qwen35_text_only_27b_debug_layerwise_runtime_divergence() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    run_qwen35_text_only_layerwise_runtime_divergence("qwen3.5-27b-4bit", 4);
}

fn run_qwen35_text_only_layerwise_runtime_divergence(model_name: &str, tp_size: usize) {
    let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join(model_name);
    if !model_dir.exists() {
        eprintln!(
            "Skipping test: model directory not found at {}",
            model_dir.display()
        );
        return;
    }

    let config_path = model_dir.join("config.json");
    let config_str = fs::read_to_string(&config_path).unwrap();
    let config_str = crate::models::sanitize_config_json(&config_str);
    let config_json: serde_json::Value = serde_json::from_str(&config_str).unwrap();
    let mut text_config = config_json
        .get("text_config")
        .cloned()
        .unwrap_or_else(|| config_json.clone());
    if text_config.get("quantization").is_none()
        && let Some(quantization) = config_json.get("quantization")
    {
        text_config
            .as_object_mut()
            .unwrap()
            .insert("quantization".to_string(), quantization.clone());
    }
    let args: Qwen35Config = serde_json::from_value(text_config).unwrap();
    let mut weights = super::load_qwen35_tp_text_weights(&model_dir, &config_json, &args).unwrap();
    super::ensure_qwen35_lm_head_weights(&mut weights);
    let mrope = super::qwen35_mrope_params(&args);

    let mut full = Qwen35Model::from_weights(&weights, &args).unwrap();
    if let Some((mrope_section, rope_theta, rope_dims)) = mrope.clone() {
        full.set_mrope(mrope_section, rope_theta, rope_dims);
    }
    let plan = generate_shard_plan(
        "qwen3_5",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(tp_size),
    )
    .unwrap();
    let tp = TensorParallelQwen35Model::from_full_weights(&args, &weights, &plan, mrope).unwrap();

    let input_ids = mlxcel_core::from_slice_i32(&[11, 22, 33, 44], &[1, 4]);
    let mut full_h = full.embed_tokens.forward(&input_ids);
    let mut tp_h = tp.ranks[0].embed_tokens.forward(&input_ids);
    let mut full_caches: Vec<crate::models::qwen3_next::Qwen3NextCache> = full
        .layers
        .iter()
        .map(|layer| {
            if layer.is_linear {
                crate::models::qwen3_next::Qwen3NextCache::Linear(
                    crate::models::gated_delta::GatedDeltaCache::new(),
                )
            } else {
                crate::models::qwen3_next::Qwen3NextCache::Attention(
                    mlxcel_core::layers::KVCache::new(),
                )
            }
        })
        .collect();
    let mut tp_caches = tp.fresh_rank_caches();
    let seq_len = 4;
    let fa_mask = Some(mlxcel_core::utils::create_causal_mask(seq_len, 0));

    for layer_idx in 0..args.num_hidden_layers {
        let full_attn_norm = full.layers[layer_idx].input_layernorm.forward(&full_h);
        let full_attn_out = match (
            &full.layers[layer_idx].attention,
            &mut full_caches[layer_idx],
        ) {
            (
                crate::models::qwen3_5::Qwen35AttentionVariant::Linear(attn),
                crate::models::qwen3_next::Qwen3NextCache::Linear(cache),
            ) => attn.forward(&full_attn_norm, None, Some(&mut *cache)),
            (
                crate::models::qwen3_5::Qwen35AttentionVariant::FullAttention(attn),
                crate::models::qwen3_next::Qwen3NextCache::Attention(cache),
            ) => attn.forward_with_position_ids(
                &full_attn_norm,
                &mut *cache,
                fa_mask.as_deref(),
                None,
            ),
            _ => unreachable!(),
        };
        full_h = mlxcel_core::add(&full_h, &full_attn_out);

        let tp_attn_norm = tp.ranks[0].layers[layer_idx].input_layernorm.forward(&tp_h);
        let tp_attn_parts: Vec<_> = tp
            .ranks
            .iter()
            .zip(tp_caches.iter_mut())
            .map(|(rank, caches)| {
                match (&rank.layers[layer_idx].attention, &mut caches[layer_idx]) {
                    (
                        crate::models::qwen3_5::Qwen35AttentionVariant::Linear(attn),
                        crate::models::qwen3_next::Qwen3NextCache::Linear(cache),
                    ) => attn.forward_hidden_tp(&tp_attn_norm, None, Some(cache)),
                    (
                        crate::models::qwen3_5::Qwen35AttentionVariant::FullAttention(attn),
                        crate::models::qwen3_next::Qwen3NextCache::Attention(cache),
                    ) => attn.forward_hidden_with_position_ids(
                        &tp_attn_norm,
                        cache,
                        fa_mask.as_deref(),
                        None,
                    ),
                    _ => unreachable!(),
                }
            })
            .collect();
        let tp_attn_out = if tp.ranks[0].layers[layer_idx].is_linear {
            tp.full_linear_out_projs[layer_idx]
                .as_ref()
                .unwrap()
                .forward(&super::concat_last_dim(tp_attn_parts))
        } else {
            tp.full_attention_out_projs[layer_idx]
                .as_ref()
                .unwrap()
                .forward(&super::concat_last_dim(tp_attn_parts))
        };
        tp_h = mlxcel_core::add(&tp_h, &tp_attn_out);

        let attn_close = mlxcel_core::allclose(&full_h, &tp_h, 1e-4, 1e-4);
        eprintln!(
            "layer={layer_idx} after_attn={}",
            mlxcel_core::item_bool(&attn_close)
        );
        if !mlxcel_core::item_bool(&attn_close) {
            panic!("diverged after attention at layer {layer_idx}");
        }

        let full_ffn_norm = full.layers[layer_idx]
            .post_attention_layernorm
            .forward(&full_h);
        let full_ffn = match &full.layers[layer_idx].mlp {
            crate::models::qwen3_5::Qwen35MLPVariant::Dense(mlp) => mlp.forward(&full_ffn_norm),
            crate::models::qwen3_5::Qwen35MLPVariant::MoE(_) => unreachable!(),
        };
        let full_ff_hidden = match &full.layers[layer_idx].mlp {
            crate::models::qwen3_5::Qwen35MLPVariant::Dense(mlp) => {
                mlp.forward_hidden(&full_ffn_norm)
            }
            crate::models::qwen3_5::Qwen35MLPVariant::MoE(_) => unreachable!(),
        };
        full_h = mlxcel_core::add(&full_h, &full_ffn);

        let tp_ffn_norm = tp.ranks[0].layers[layer_idx]
            .post_attention_layernorm
            .forward(&tp_h);
        let tp_ffn_parts: Vec<_> = tp
            .ranks
            .iter()
            .map(|rank| match &rank.layers[layer_idx].mlp {
                crate::models::qwen3_5::Qwen35MLPVariant::Dense(mlp) => {
                    mlp.forward_hidden(&tp_ffn_norm)
                }
                crate::models::qwen3_5::Qwen35MLPVariant::MoE(_) => unreachable!(),
            })
            .collect();
        let tp_ff_hidden = super::concat_last_dim(tp_ffn_parts);
        let hidden_close = mlxcel_core::allclose(&full_ff_hidden, &tp_ff_hidden, 1e-4, 1e-4);
        eprintln!(
            "layer={layer_idx} ffn_hidden={}",
            mlxcel_core::item_bool(&hidden_close)
        );
        let tp_ffn = tp.full_mlp_down_projs[layer_idx].forward(&tp_ff_hidden);
        let ffn_close = mlxcel_core::allclose(&full_ffn, &tp_ffn, 1e-4, 1e-4);
        eprintln!(
            "layer={layer_idx} ffn_out={}",
            mlxcel_core::item_bool(&ffn_close)
        );
        tp_h = mlxcel_core::add(&tp_h, &tp_ffn);

        let layer_close = mlxcel_core::allclose(&full_h, &tp_h, 1e-4, 1e-4);
        eprintln!(
            "layer={layer_idx} after_ffn={}",
            mlxcel_core::item_bool(&layer_close)
        );
        if !mlxcel_core::item_bool(&layer_close) {
            panic!("diverged after ffn at layer {layer_idx}");
        }
    }

    let full_norm = full.norm.forward(&full_h);
    let tp_norm = tp.ranks[0].norm.forward(&tp_h);
    let norm_close = mlxcel_core::allclose(&full_norm, &tp_norm, 1e-4, 1e-4);
    eprintln!("final_norm={}", mlxcel_core::item_bool(&norm_close));

    let full_logits = if let Some(ref lm_head) = full.lm_head {
        lm_head.forward(&full_norm)
    } else {
        full.embed_tokens.as_linear(&full_norm)
    };
    let tp_logits = tp.final_logits(&tp_norm);
    let logits_close = mlxcel_core::allclose(&full_logits, &tp_logits, 1e-4, 1e-4);
    eprintln!("final_logits={}", mlxcel_core::item_bool(&logits_close));
    if !mlxcel_core::item_bool(&logits_close) {
        let diff = mlxcel_core::subtract(&full_logits, &tp_logits);
        let abs_diff = mlxcel_core::abs(&diff);
        let max_diff = mlxcel_core::max_all(&abs_diff);
        mlxcel_core::eval(&max_diff);
        eprintln!("final_logits_max_abs={}", mlxcel_core::item_f32(&max_diff));
        panic!("diverged at final logits");
    }
}

#[test]
fn tensor_parallel_ernie45_matches_full_model_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_ernie45_args();
    let weights = make_test_weight_map();
    let full = Ernie45Model::from_weights(&weights, &args).unwrap();
    let plan = generate_shard_plan(
        "ernie4_5",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    let tp = TensorParallelErnie45Model::from_full_weights(&args, &weights, &plan).unwrap();

    let input_ids = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let mut full_caches = full.make_caches();
    let mut tp_caches = tp.make_caches();
    let full_logits = full.forward(&input_ids, &mut full_caches, None);
    let tp_logits = tp.forward(&input_ids, &mut tp_caches, None);
    let close = mlxcel_core::allclose(&full_logits, &tp_logits, 1e-4, 1e-4);
    assert!(mlxcel_core::item_bool(&close));
}

#[test]
fn tensor_parallel_hunyuan_v1_dense_matches_full_model_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_hunyuan_v1_dense_args();
    let weights = make_test_hunyuan_v1_dense_weight_map();
    let full = HunyuanV1DenseModel::from_weights(&weights, &args).unwrap();
    let plan = generate_shard_plan(
        "hunyuan_v1_dense",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    let tp = TensorParallelHunyuanV1DenseModel::from_full_weights(&args, &weights, &plan).unwrap();

    let input_ids = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let mut full_caches = full.make_caches();
    let mut tp_caches = tp.make_caches();
    let full_logits = full.forward(&input_ids, &mut full_caches, None);
    let tp_logits = tp.forward(&input_ids, &mut tp_caches, None);
    let close = mlxcel_core::allclose(&full_logits, &tp_logits, 1e-4, 1e-4);
    assert!(mlxcel_core::item_bool(&close));
}

#[test]
fn tensor_parallel_gemma3_matches_full_model_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_gemma3_args();
    let weights = make_test_gemma3_weight_map();
    let full =
        Gemma3Wrapper::new(crate::models::Gemma3Model::from_weights(&weights, &args).unwrap());
    let plan = generate_shard_plan(
        "gemma3_text",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    let tp = TensorParallelGemma3Model::from_full_weights(&args, &weights, &plan).unwrap();

    let input_ids = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let mut full_caches = full.make_caches();
    let mut tp_caches = tp.make_caches();
    let full_logits = full.forward(&input_ids, &mut full_caches, None);
    let tp_logits = tp.forward(&input_ids, &mut tp_caches, None);
    let close = mlxcel_core::allclose(&full_logits, &tp_logits, 1e-4, 1e-4);
    assert!(mlxcel_core::item_bool(&close));
}

#[test]
fn tensor_parallel_gemma4_matches_full_model_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_gemma4_args();
    let weights = make_test_gemma4_weight_map();
    let full =
        Gemma4Wrapper::new(crate::models::Gemma4Model::from_weights(&weights, &args).unwrap());
    let plan = generate_shard_plan(
        "gemma4",
        args.text_args().num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    let tp = TensorParallelGemma4Model::from_full_weights(&args, &weights, &plan).unwrap();

    let input_ids = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let mut full_caches = full.make_caches();
    let mut tp_caches = tp.make_caches();
    let full_logits = full.forward(&input_ids, &mut full_caches, None);
    let tp_logits = tp.forward(&input_ids, &mut tp_caches, None);

    let close = mlxcel_core::allclose(&full_logits, &tp_logits, 1e-5, 1e-5);
    assert!(mlxcel_core::item_bool(&close));
}

/// Regression test for TP Gemma4 must not double-apply embed_scale
/// when `input_embeddings` is supplied.
///
/// The non-TP path was fixed. This test verifies that
/// `TensorParallelGemma4Model::forward_impl` applies the same conditional:
/// `sqrt(hidden_size)` scale only for the `input_ids` path, not for the
/// pre-merged `input_embeddings` path.
///
/// Strategy: run both non-TP (already fixed) and TP with identical synthetic
/// embeddings. If TP still double-scales, the two outputs diverge.
/// Additionally, verify the text-only (input_ids) path still scales correctly
/// by comparing it to the full model.
#[test]
fn tensor_parallel_gemma4_embed_scale_not_doubled_for_input_embeddings() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_gemma4_args();
    let weights = make_test_gemma4_weight_map();
    // hidden_size = 4, so sqrt(hidden_size) = 2.0
    let hidden_size = args.text_args().hidden_size;
    assert_eq!(hidden_size, 4, "test relies on hidden_size == 4");

    let full =
        Gemma4Wrapper::new(crate::models::Gemma4Model::from_weights(&weights, &args).unwrap());
    let plan = generate_shard_plan(
        "gemma4",
        args.text_args().num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    let tp = TensorParallelGemma4Model::from_full_weights(&args, &weights, &plan).unwrap();

    let input_ids = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);

    // Build synthetic embeddings: shape [1, 2, 4], all elements 1.0.
    // With hidden_size=4, sqrt(4)=2.0.  A double-scale would yield 2.0; a
    // correct single-skip yields the original 1.0 feeding through the layers.
    let embeddings = mlxcel_core::from_slice_f32(&[1.0_f32; 8], &[1, 2, 4]);

    // --- input_embeddings path: TP must match non-TP (no double-scale) ---
    let mut full_caches_emb = full.make_caches();
    let mut tp_caches_emb = tp.make_caches();
    let full_logits_emb = LanguageModel::forward_with_embeddings(
        &full,
        &input_ids,
        Some(&embeddings),
        &mut full_caches_emb,
        None,
    );
    let tp_logits_emb = LanguageModel::forward_with_embeddings(
        &tp,
        &input_ids,
        Some(&embeddings),
        &mut tp_caches_emb,
        None,
    );
    let close_emb = mlxcel_core::allclose(&full_logits_emb, &tp_logits_emb, 1e-5, 1e-5);
    assert!(
        mlxcel_core::item_bool(&close_emb),
        "TP Gemma4 logits with input_embeddings must match non-TP (embed_scale must not be applied twice)"
    );

    // --- input_ids path: TP must still match non-TP (text-only scale intact) ---
    let mut full_caches_ids = full.make_caches();
    let mut tp_caches_ids = tp.make_caches();
    let full_logits_ids = full.forward(&input_ids, &mut full_caches_ids, None);
    let tp_logits_ids = tp.forward(&input_ids, &mut tp_caches_ids, None);
    let close_ids = mlxcel_core::allclose(&full_logits_ids, &tp_logits_ids, 1e-5, 1e-5);
    assert!(
        mlxcel_core::item_bool(&close_ids),
        "TP Gemma4 logits with input_ids must match non-TP (text-only embed_scale must still be applied)"
    );
}

/// #3074: every prefill entry point of a TP runtime returns exactly the
/// requested row of the full forward, as `[batch, 1, vocab]`. Checked at the
/// last position and an interior one, through the plain, sequence-id,
/// fallible and (when `with_embeddings`) embedding-prefill hooks.
fn assert_last_row_matches_full_row<M: LanguageModel>(model: &M, with_embeddings: bool) {
    let input_ids = mlxcel_core::from_slice_i32(&[1, 2, 1], &[1, 3]);
    let embeddings = with_embeddings.then(|| model.embed_tokens(&input_ids).unwrap());

    let run_full = |embeddings: Option<&mlxcel_core::MlxArray>| {
        let mut caches = model.make_caches();
        let logits = match embeddings {
            Some(e) => model.forward_with_embeddings(&input_ids, Some(e), &mut caches, None),
            None => model.forward(&input_ids, &mut caches, None),
        };
        model.release_sequence_state(&mut caches);
        logits
    };
    let full = run_full(None);
    let full_shape = mlxcel_core::array_shape(&full);
    assert_eq!(full_shape[1], 3, "the full forward keeps every position");
    let assert_row = |got: &mlxcel_core::MlxArray, want: &mlxcel_core::MlxArray, what: &str| {
        assert_eq!(
            mlxcel_core::array_shape(got),
            vec![full_shape[0], 1, full_shape[2]],
            "{what}: shape"
        );
        let close = mlxcel_core::allclose(got, want, 1e-4, 1e-4);
        assert!(mlxcel_core::item_bool(&close), "{what}: row differs");
    };

    for last_pos in [2usize, 1] {
        let want = mlxcel_core::generate::logits_at_position(&full, last_pos);
        let seq_id = Some(SequenceId::from_raw(9));

        let mut caches = model.make_caches();
        let got = model.forward_last_logits(&input_ids, &mut caches, None, last_pos);
        model.release_sequence_state(&mut caches);
        assert_row(&got, &want, "forward_last_logits");

        let mut caches = model.make_caches();
        let got = model.forward_last_logits_with_sequence_id(
            &input_ids,
            seq_id,
            &mut caches,
            None,
            last_pos,
        );
        model.release_sequence_state(&mut caches);
        assert_row(&got, &want, "forward_last_logits_with_sequence_id");

        let mut caches = model.make_caches();
        let got = model
            .try_forward_last_logits_with_sequence_id(
                &input_ids,
                seq_id,
                &mut caches,
                None,
                last_pos,
            )
            .unwrap();
        model.release_sequence_state(&mut caches);
        assert_row(&got, &want, "try_forward_last_logits_with_sequence_id");

        if let Some(embeddings) = embeddings.as_ref() {
            let want_emb =
                mlxcel_core::generate::logits_at_position(&run_full(Some(embeddings)), last_pos);
            let mut caches = model.make_caches();
            let got = model.forward_last_logits_with_embeddings_and_sequence_id(
                &input_ids,
                Some(embeddings),
                seq_id,
                &mut caches,
                None,
                last_pos,
            );
            model.release_sequence_state(&mut caches);
            assert_row(
                &got,
                &want_emb,
                "forward_last_logits_with_embeddings_and_sequence_id",
            );
        }
    }
}

#[test]
fn tensor_parallel_llama_last_row_matches_full_forward_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for tp_size in [1, 2] {
        assert_last_row_matches_full_row(&make_tp_llama_model(tp_size), true);
    }
}

#[test]
fn tensor_parallel_qwen3_last_row_matches_full_forward_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for tp_size in [1, 2] {
        assert_last_row_matches_full_row(&make_tp_qwen3_model(tp_size), true);
    }
}

#[test]
fn tensor_parallel_qwen35_last_row_matches_full_forward_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for tp_size in [1, 2] {
        assert_last_row_matches_full_row(&make_tp_qwen35_model(tp_size), true);
    }
}

#[test]
fn tensor_parallel_ernie45_last_row_matches_full_forward_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for tp_size in [1, 2] {
        assert_last_row_matches_full_row(&make_tp_ernie45_model(tp_size), false);
    }
}

#[test]
fn tensor_parallel_hunyuan_v1_dense_last_row_matches_full_forward_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for tp_size in [1, 2] {
        assert_last_row_matches_full_row(&make_tp_hunyuan_v1_dense_model(tp_size), false);
    }
}

#[test]
fn tensor_parallel_gemma3_last_row_matches_full_forward_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for tp_size in [1, 2] {
        assert_last_row_matches_full_row(&make_tp_gemma3_model(tp_size), true);
    }
}

#[test]
fn tensor_parallel_gemma4_last_row_matches_full_forward_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_gemma4_args();
    let weights = make_test_gemma4_weight_map();
    for tp_size in [1, 2] {
        let plan = generate_shard_plan(
            "gemma4",
            args.text_args().num_hidden_layers,
            &ShardConfig::with_tp_size(tp_size),
        )
        .unwrap();
        let tp = TensorParallelGemma4Model::from_full_weights(&args, &weights, &plan).unwrap();
        assert_last_row_matches_full_row(&tp, true);
    }
}

/// Two layers, sliding then full, four query heads and four sliding KV
/// heads, with the full layer's shape given by a Gemma 4 `per_layer_config`
/// (#3215) and `attention_k_eq_v` off.
fn make_test_gemma4_per_layer_args(full_kv_heads: usize) -> Gemma4ModelArgs {
    let mut args = make_test_gemma4_args();
    let text = args.text_config.as_object_mut().unwrap();
    for (key, value) in [
        ("num_hidden_layers", serde_json::json!(2)),
        ("num_attention_heads", serde_json::json!(4)),
        ("num_key_value_heads", serde_json::json!(4)),
        (
            "layer_types",
            serde_json::json!(["sliding_attention", "full_attention"]),
        ),
        (
            "per_layer_config",
            serde_json::json!({"1": {"head_dim": 4, "num_key_value_heads": full_kv_heads}}),
        ),
    ] {
        text.insert(key.to_string(), value);
    }
    args
}

/// A `per_layer_config` selects the global KV-head count on full-attention
/// layers without `attention_k_eq_v`, so the per-rank config has to divide
/// it, and has to still resolve to the divided count when the rank parses
/// that config again.
#[test]
fn local_gemma4_args_shard_the_per_layer_config_kv_heads() {
    let args = make_test_gemma4_per_layer_args(4);
    let full = args.text_args();
    assert_eq!(
        (full.global_head_dim, full.num_global_key_value_heads),
        (Some(4), Some(4))
    );
    let plan = generate_shard_plan("gemma4", 2, &ShardConfig::with_tp_size(2)).unwrap();

    let local = super::local_gemma4_args(&args, &plan).unwrap().text_args();

    assert_eq!(local.num_attention_heads, 2);
    assert_eq!(local.num_key_value_heads, 2);
    assert_eq!(
        (local.global_head_dim, local.num_global_key_value_heads),
        (Some(4), Some(2))
    );
}

/// The K/V shard spec reads the same rule: one global KV head is replicated
/// across two ranks on the full layer, while the sliding layer's four, and a
/// full layer left on the base count, go to the generic split.
#[test]
fn gemma4_kv_shard_spec_follows_per_layer_config() {
    let plan = generate_shard_plan("gemma4", 2, &ShardConfig::with_tp_size(2)).unwrap();
    let full_layer = "language_model.model.layers.1.self_attn.k_proj.weight";
    let sliding_layer = "language_model.model.layers.0.self_attn.k_proj.weight";

    let per_layer = make_test_gemma4_per_layer_args(1).text_args();
    assert!(super::gemma4_kv_shard_spec(full_layer, &[4, 4], &plan, 0, &per_layer).is_some());
    assert!(super::gemma4_kv_shard_spec(sliding_layer, &[8, 4], &plan, 0, &per_layer).is_none());

    let mut legacy = make_test_gemma4_per_layer_args(1);
    let text = legacy.text_config.as_object_mut().unwrap();
    text.remove("per_layer_config");
    text.insert(
        "num_global_key_value_heads".to_string(),
        serde_json::json!(1),
    );
    let legacy = legacy.text_args();
    assert!(super::gemma4_kv_shard_spec(full_layer, &[8, 4], &plan, 0, &legacy).is_none());
}

// ---------------------------------------------------------------------------
// Qwen3 MoE (#2405)
// ---------------------------------------------------------------------------

/// Three layers: 0 and 2 sparse (8 experts, top-2), 1 dense through
/// `mlp_only_layers`. `moe_intermediate_size` and `intermediate_size` split
/// over 1, 2 and 4 ranks, and four KV heads give every rank one at tp 4.
fn make_test_qwen3_moe_args() -> Qwen3MoeModelArgs {
    Qwen3MoeModelArgs {
        model_type: "qwen3_moe".to_string(),
        vocab_size: 32,
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_experts: 8,
        num_experts_per_tok: 2,
        decoder_sparse_step: 1,
        moe_intermediate_size: 16,
        rms_norm_eps: 1e-6,
        num_key_value_heads: 4,
        head_dim: 4,
        rope_theta: 10_000.0,
        max_position_embeddings: None,
        rope_scaling: None,
        checkpoint_label: None,
        tie_word_embeddings: false,
        norm_topk_prob: true,
        mlp_only_layers: vec![1],
        quantization: None,
        quantization_config: None,
    }
}

/// Deterministic values uniform in `[-scale, scale)` (64-bit LCG).
fn lcg_values(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

fn insert_random(weights: &mut WeightMap, name: &str, shape: &[i32], seed: &mut u64, scale: f32) {
    *seed += 1;
    let len = shape.iter().product::<i32>() as usize;
    insert_tensor(weights, name, &lcg_values(len, *seed, scale), shape);
}

fn insert_norm(weights: &mut WeightMap, name: &str, len: i32, seed: &mut u64) {
    *seed += 1;
    let values: Vec<f32> = lcg_values(len as usize, *seed, 0.1)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    insert_tensor(weights, name, &values, &[len]);
}

/// Random f32 weights in the stacked `switch_mlp` layout mlx-lm exports.
fn make_test_qwen3_moe_weight_map(args: &Qwen3MoeModelArgs) -> WeightMap {
    let mut weights = HashMap::new();
    let mut seed = 2405u64;
    let h = args.hidden_size as i32;
    let q_out = (args.num_attention_heads * args.head_dim) as i32;
    let kv_out = (args.num_key_value_heads * args.head_dim) as i32;
    let head_dim = args.head_dim as i32;
    let experts = args.num_experts as i32;
    let moe_i = args.moe_intermediate_size as i32;
    let dense_i = args.intermediate_size as i32;
    let vocab = args.vocab_size as i32;
    let w = |fan_in: i32| 1.0 / (fan_in as f32).sqrt();

    insert_random(
        &mut weights,
        "model.embed_tokens.weight",
        &[vocab, h],
        &mut seed,
        1.0,
    );
    for layer in 0..args.num_hidden_layers {
        let p = format!("model.layers.{layer}");
        insert_random(
            &mut weights,
            &format!("{p}.self_attn.q_proj.weight"),
            &[q_out, h],
            &mut seed,
            w(h),
        );
        insert_random(
            &mut weights,
            &format!("{p}.self_attn.k_proj.weight"),
            &[kv_out, h],
            &mut seed,
            w(h),
        );
        insert_random(
            &mut weights,
            &format!("{p}.self_attn.v_proj.weight"),
            &[kv_out, h],
            &mut seed,
            w(h),
        );
        insert_random(
            &mut weights,
            &format!("{p}.self_attn.o_proj.weight"),
            &[h, q_out],
            &mut seed,
            w(q_out),
        );
        insert_norm(
            &mut weights,
            &format!("{p}.self_attn.q_norm.weight"),
            head_dim,
            &mut seed,
        );
        insert_norm(
            &mut weights,
            &format!("{p}.self_attn.k_norm.weight"),
            head_dim,
            &mut seed,
        );
        insert_norm(
            &mut weights,
            &format!("{p}.input_layernorm.weight"),
            h,
            &mut seed,
        );
        insert_norm(
            &mut weights,
            &format!("{p}.post_attention_layernorm.weight"),
            h,
            &mut seed,
        );
        if args.is_moe_layer(layer) {
            // A wide router spread so different tokens pick different experts.
            insert_random(
                &mut weights,
                &format!("{p}.mlp.gate.weight"),
                &[experts, h],
                &mut seed,
                1.0,
            );
            for proj in ["gate_proj", "up_proj"] {
                insert_random(
                    &mut weights,
                    &format!("{p}.mlp.switch_mlp.{proj}.weight"),
                    &[experts, moe_i, h],
                    &mut seed,
                    w(h),
                );
            }
            insert_random(
                &mut weights,
                &format!("{p}.mlp.switch_mlp.down_proj.weight"),
                &[experts, h, moe_i],
                &mut seed,
                w(moe_i),
            );
        } else {
            insert_random(
                &mut weights,
                &format!("{p}.mlp.gate_proj.weight"),
                &[dense_i, h],
                &mut seed,
                w(h),
            );
            insert_random(
                &mut weights,
                &format!("{p}.mlp.up_proj.weight"),
                &[dense_i, h],
                &mut seed,
                w(h),
            );
            insert_random(
                &mut weights,
                &format!("{p}.mlp.down_proj.weight"),
                &[h, dense_i],
                &mut seed,
                w(dense_i),
            );
        }
    }
    insert_norm(&mut weights, "model.norm.weight", h, &mut seed);
    // Small head so f16 logits stay well below 1, where an f16 ulp is < 1e-3.
    insert_random(&mut weights, "lm_head.weight", &[vocab, h], &mut seed, 0.05);
    weights
}

fn cast_weight_map(weights: &WeightMap, dtype: i32) -> WeightMap {
    weights
        .iter()
        .map(|(name, tensor)| (name.clone(), mlxcel_core::astype(tensor, dtype)))
        .collect()
}

/// The same tensors in the unstacked per-expert layout
/// (`mlp.experts.{e}.{proj}.weight`) that `SwitchGLU` stacks at load.
fn unstack_qwen3_moe_experts(weights: &WeightMap) -> WeightMap {
    let mut out = WeightMap::new();
    for (name, tensor) in weights {
        let Some((prefix, rest)) = name.split_once(".mlp.switch_mlp.") else {
            out.insert(name.clone(), mlxcel_core::copy(tensor));
            continue;
        };
        let shape = mlxcel_core::array_shape(tensor);
        for expert in 0..shape[0] {
            let mut starts = vec![0; shape.len()];
            let mut stops = shape.clone();
            starts[0] = expert;
            stops[0] = expert + 1;
            let one = mlxcel_core::slice(tensor, &starts, &stops);
            out.insert(
                format!("{prefix}.mlp.experts.{expert}.{rest}"),
                mlxcel_core::squeeze_axis(&one, 0),
            );
        }
    }
    out
}

fn make_tp_qwen3_moe_model_from(
    args: &Qwen3MoeModelArgs,
    weights: &WeightMap,
    tp_size: usize,
) -> TensorParallelQwen3MoeModel {
    let plan = generate_shard_plan(
        "qwen3_moe",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(tp_size),
    )
    .unwrap();
    TensorParallelQwen3MoeModel::from_full_weights(args, weights, &plan).unwrap()
}

fn make_tp_qwen3_moe_model(tp_size: usize) -> TensorParallelQwen3MoeModel {
    let args = make_test_qwen3_moe_args();
    let weights = make_test_qwen3_moe_weight_map(&args);
    make_tp_qwen3_moe_model_from(&args, &weights, tp_size)
}

fn max_abs_diff(a: &mlxcel_core::MlxArray, b: &mlxcel_core::MlxArray) -> f32 {
    assert_eq!(mlxcel_core::array_shape(a), mlxcel_core::array_shape(b));
    let a = mlxcel_core::astype(a, mlxcel_core::dtype::FLOAT32);
    let b = mlxcel_core::astype(b, mlxcel_core::dtype::FLOAT32);
    let diff = mlxcel_core::abs(&mlxcel_core::subtract(&a, &b));
    mlxcel_core::item_f32(&mlxcel_core::max_all(&diff))
}

/// The distinct experts the full model's first layer (sparse) routes the
/// prompt to.
fn qwen3_moe_first_layer_experts(
    full: &Qwen3MoeModel,
    input_ids: &mlxcel_core::MlxArray,
) -> std::collections::BTreeSet<i32> {
    let layer = &full.layers[0];
    let Qwen3MoeMlp::MoE(moe) = &layer.mlp else {
        panic!("layer 0 of the test config is sparse");
    };
    let h = full.embed_tokens.forward(input_ids);
    let mut cache = KVCache::new();
    let attn = layer
        .self_attn
        .forward(&layer.input_layernorm.forward(&h), &mut cache, None);
    let h = mlxcel_core::add(&h, &attn);
    let logits = moe
        .router
        .forward(&layer.post_attention_layernorm.forward(&h));
    let shape = mlxcel_core::array_shape(&logits);
    let experts = shape[shape.len() - 1];
    let kth = experts - moe.num_experts_per_tok as i32;
    let order = mlxcel_core::argpartition(&logits, kth, -1);
    let mut starts = vec![0; shape.len()];
    starts[shape.len() - 1] = kth;
    let top_k = mlxcel_core::slice(&order, &starts, &shape);
    mlxcel_core::utils::array_to_vec_f32(&mlxcel_core::astype(&top_k, mlxcel_core::dtype::FLOAT32))
        .into_iter()
        .map(|idx| idx as i32)
        .collect()
}

#[test]
fn runtime_kind_for_maps_qwen3_moe_to_its_runtime() {
    let dir = std::env::temp_dir().join(format!("mlxcel-tp-qwen3-moe-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "qwen3_moe",
            "num_hidden_layers": 48
        }"#,
    )
    .unwrap();

    for tp_size in [1, 2, 4] {
        let support =
            validate_supported_runtime(&dir, ShardConfig::with_tp_size(tp_size), None).unwrap();
        assert_eq!(support.kind, TensorParallelRuntimeKind::Qwen3Moe);
        assert_eq!(support.summary.architecture, "qwen3_moe");
        assert!(!support.force_no_batch, "tp {tp_size}");
    }

    fs::remove_dir_all(dir).unwrap();
}

/// #2405 acceptance: an f16 Qwen3 MoE (8 experts, a dense layer between two
/// sparse ones) gives the single-rank logits at tp 2 and 4 within 1e-3, on a
/// prompt whose tokens route to more experts than any one token picks.
///
/// The unquantized MoE plane reaches MLX through `gather_mm`, whose CPU
/// backend implements float32 only, so an f16 stack is a GPU-backend property
/// and this returns early on the CPU. `SwitchLinear::from_stacked_parts`
/// refuses the load there rather than aborting the first routed pass.
#[test]
fn tensor_parallel_qwen3_moe_f16_matches_single_rank_logits() {
    if !mlxcel_core::default_device_is_gpu() {
        return;
    }
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_qwen3_moe_args();
    let weights = cast_weight_map(
        &make_test_qwen3_moe_weight_map(&args),
        mlxcel_core::dtype::FLOAT16,
    );
    let full = Qwen3MoeModel::from_weights(&weights, &args).unwrap();
    let input_ids = mlxcel_core::from_slice_i32(&[3, 17, 9, 28, 1, 22], &[1, 6]);

    let routed = qwen3_moe_first_layer_experts(&full, &input_ids);
    assert!(
        routed.len() > args.num_experts_per_tok,
        "the prompt must route to more than one top-{} set, got {routed:?}",
        args.num_experts_per_tok
    );

    let mut full_caches = full.make_caches();
    let want = full.forward(&input_ids, &mut full_caches, None);
    assert_eq!(mlxcel_core::array_dtype(&want), mlxcel_core::dtype::FLOAT16);
    for tp_size in [1, 2, 4] {
        let tp = make_tp_qwen3_moe_model_from(&args, &weights, tp_size);
        let mut caches = tp.make_caches();
        let got = tp.forward(&input_ids, &mut caches, None);
        assert_eq!(mlxcel_core::array_dtype(&got), mlxcel_core::dtype::FLOAT16);
        let diff = max_abs_diff(&want, &got);
        eprintln!("qwen3_moe f16 tp {tp_size}: max_abs_diff {diff:e}, experts routed {routed:?}");
        assert!(diff < 1e-3, "tp {tp_size}: max_abs_diff {diff}");
    }
}

/// The per-expert checkpoint layout shards to the same model as the stacked
/// one.
#[test]
fn tensor_parallel_qwen3_moe_per_expert_layout_matches_stacked() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_qwen3_moe_args();
    let stacked = make_test_qwen3_moe_weight_map(&args);
    let unstacked = unstack_qwen3_moe_experts(&stacked);
    assert!(unstacked.contains_key("model.layers.0.mlp.experts.7.down_proj.weight"));
    let full = Qwen3MoeModel::from_weights(&stacked, &args).unwrap();
    let input_ids = mlxcel_core::from_slice_i32(&[3, 17, 9, 28], &[1, 4]);
    let mut full_caches = full.make_caches();
    let want = full.forward(&input_ids, &mut full_caches, None);
    for tp_size in [2, 4] {
        let tp = make_tp_qwen3_moe_model_from(&args, &unstacked, tp_size);
        let mut caches = tp.make_caches();
        let got = tp.forward(&input_ids, &mut caches, None);
        let diff = max_abs_diff(&want, &got);
        assert!(diff < 1e-4, "tp {tp_size}: max_abs_diff {diff}");
    }
}

/// A ModelOpt NVFP4 Qwen3 MoE checkpoint carries 0-d `k_scale`/`v_scale`
/// scalars on every attention layer. The shard plan refuses an empty shape,
/// so before the fix `--tp-size 2` on `qwen3-30b-a3b-nvfp4` failed with
/// "weight '...v_proj.v_scale' has empty shape". Every rank must get the
/// scalar unchanged, and the logits must still match the single-rank model.
#[test]
fn tensor_parallel_qwen3_moe_replicates_scalar_weights() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_qwen3_moe_args();
    let mut weights = make_test_qwen3_moe_weight_map(&args);
    let k_scale = "model.layers.0.self_attn.k_proj.k_scale";
    let v_scale = "model.layers.0.self_attn.v_proj.v_scale";
    weights.insert(
        k_scale.to_string(),
        mlxcel_core::from_slice_f32(&[0.5], &[]),
    );
    weights.insert(
        v_scale.to_string(),
        mlxcel_core::from_slice_f32(&[0.25], &[]),
    );

    let plan = generate_shard_plan(
        "qwen3_moe",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    for rank in 0..2 {
        let sharded = shard_qwen3_moe_weight_map(&weights, &plan, rank, &args).unwrap();
        let k = sharded.get(k_scale).expect("k_scale kept");
        assert!(mlxcel_core::array_shape(k).is_empty());
        assert_eq!(mlxcel_core::item_f32(k), 0.5);
        assert_eq!(mlxcel_core::item_f32(sharded.get(v_scale).unwrap()), 0.25);
    }

    let full = Qwen3MoeModel::from_weights(&weights, &args).unwrap();
    let input_ids = mlxcel_core::from_slice_i32(&[3, 17, 9, 28], &[1, 4]);
    let mut full_caches = full.make_caches();
    let want = full.forward(&input_ids, &mut full_caches, None);
    let tp = make_tp_qwen3_moe_model_from(&args, &weights, 2);
    let mut caches = tp.make_caches();
    let got = tp.forward(&input_ids, &mut caches, None);
    let diff = max_abs_diff(&want, &got);
    assert!(diff < 1e-4, "tp 2: max_abs_diff {diff}");
}

fn quantize_into(weights: &mut WeightMap, name: &str, group_size: i32, bits: i32) {
    let dense = weights.remove(&format!("{name}.weight")).unwrap();
    let q = mlxcel_core::quantize_weights(&dense, group_size, bits);
    weights.insert(
        format!("{name}.weight"),
        mlxcel_core::quantized_weights_w(&q),
    );
    weights.insert(
        format!("{name}.scales"),
        mlxcel_core::quantized_weights_scales(&q),
    );
    weights.insert(
        format!("{name}.biases"),
        mlxcel_core::quantized_weights_biases(&q),
    );
}

/// One sparse layer whose 4-bit experts split into exactly one quantization
/// group per rank at tp 2 (the narrowest legal split).
fn make_test_qwen3_moe_quantized_args() -> Qwen3MoeModelArgs {
    let mut args = make_test_qwen3_moe_args();
    args.hidden_size = 64;
    args.num_hidden_layers = 1;
    args.mlp_only_layers = Vec::new();
    args.head_dim = 16;
    args.moe_intermediate_size = 128;
    args.quantization = Some(Qwen3MoeQuantization {
        group_size: 64,
        bits: 4,
    });
    args
}

/// Quantized experts: the `.scales`/`.biases` of the row-parallel
/// `down_proj` split on group boundaries, so tp 2 reproduces the single-rank
/// logits of the same quantized checkpoint.
#[test]
fn tensor_parallel_qwen3_moe_quantized_experts_match_single_rank() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_qwen3_moe_quantized_args();
    let mut weights = make_test_qwen3_moe_weight_map(&args);
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        quantize_into(
            &mut weights,
            &format!("model.layers.0.mlp.switch_mlp.{proj}"),
            64,
            4,
        );
    }
    assert_eq!(
        mlxcel_core::array_shape(&weights["model.layers.0.mlp.switch_mlp.down_proj.scales"]),
        vec![8, 64, 2]
    );
    let full = Qwen3MoeModel::from_weights(&weights, &args).unwrap();
    let input_ids = mlxcel_core::from_slice_i32(&[3, 17, 9, 28, 1], &[1, 5]);
    let mut full_caches = full.make_caches();
    let want = full.forward(&input_ids, &mut full_caches, None);

    let tp = make_tp_qwen3_moe_model_from(&args, &weights, 2);
    let rank_scales = match &tp.ranks[1].layers[0].mlp {
        Qwen3MoeMlp::MoE(moe) => moe.experts.projections()[2]
            .quantized_parts()
            .map(|parts| mlxcel_core::array_shape(parts.scales)),
        Qwen3MoeMlp::Dense(_) => None,
    };
    assert_eq!(rank_scales, Some(vec![8, 64, 1]));
    let mut caches = tp.make_caches();
    let got = tp.forward(&input_ids, &mut caches, None);
    let diff = max_abs_diff(&want, &got);
    assert!(diff < 1e-4, "max_abs_diff {diff}");
}

/// #2405: a quantized config whose per-rank expert width is not a whole
/// number of quantization groups is refused, naming both numbers, from
/// `config.json` alone, before any weight is read.
#[test]
fn tensor_parallel_qwen3_moe_refuses_split_inside_a_quantization_group() {
    let args = make_test_qwen3_moe_quantized_args();
    for tp_size in [1, 2] {
        let plan =
            generate_shard_plan("qwen3_moe", 1, &ShardConfig::with_tp_size(tp_size)).unwrap();
        let local = local_qwen3_moe_args(&args, &plan).unwrap();
        assert_eq!(local.moe_intermediate_size, 128 / tp_size);
        assert_eq!(local.num_key_value_heads, 4 / tp_size);
    }

    let plan = generate_shard_plan("qwen3_moe", 1, &ShardConfig::with_tp_size(4)).unwrap();
    let message = local_qwen3_moe_args(&args, &plan).unwrap_err().to_string();
    for needle in [
        "moe_intermediate_size (128)",
        "32 columns per rank",
        "tp_size 4",
        "group_size (64)",
    ] {
        assert!(
            message.contains(needle),
            "{needle:?} missing from {message:?}"
        );
    }

    let dir = std::env::temp_dir().join(format!("mlxcel-tp-qwen3-moe-q-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "qwen3_moe",
            "vocab_size": 32,
            "hidden_size": 64,
            "intermediate_size": 96,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 16,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "decoder_sparse_step": 1,
            "moe_intermediate_size": 128,
            "rms_norm_eps": 1e-6,
            "quantization": {"group_size": 64, "bits": 4}
        }"#,
    )
    .unwrap();
    // No safetensors in the directory: the refusal has to come first.
    let error =
        match TensorParallelQwen3MoeModel::from_model_dir(&dir, ShardConfig::with_tp_size(4)) {
            Ok(_) => panic!("tp 4 must be refused"),
            Err(error) => format!("{error:#}"),
        };
    assert!(
        error.contains("moe_intermediate_size (128)") && error.contains("group_size (64)"),
        "{error}"
    );
    fs::remove_dir_all(dir).unwrap();
}

/// Boundaries of the per-rank geometry check.
#[test]
fn local_qwen3_moe_args_boundaries() {
    let plan =
        |tp: usize| generate_shard_plan("qwen3_moe", 3, &ShardConfig::with_tp_size(tp)).unwrap();

    // Unquantized: any even split is fine, down to one column per rank.
    let mut args = make_test_qwen3_moe_args();
    args.moe_intermediate_size = 4;
    let local = local_qwen3_moe_args(&args, &plan(4)).unwrap();
    assert_eq!(local.moe_intermediate_size, 1);
    assert_eq!(local.intermediate_size, 8);
    assert_eq!(local.num_attention_heads, 1);

    // An uneven split is refused even without quantization.
    args.moe_intermediate_size = 18;
    let message = local_qwen3_moe_args(&args, &plan(4))
        .unwrap_err()
        .to_string();
    assert!(message.contains("moe_intermediate_size (18)"), "{message}");

    // `intermediate_size` is checked only when a dense layer reads it.
    let mut args = make_test_qwen3_moe_args();
    args.intermediate_size = 6;
    assert!(local_qwen3_moe_args(&args, &plan(4)).is_err());
    args.mlp_only_layers = Vec::new();
    let local = local_qwen3_moe_args(&args, &plan(4)).unwrap();
    assert_eq!(local.intermediate_size, 6);

    // Fewer KV heads than ranks is refused, as in the dense Qwen3 kind.
    let mut args = make_test_qwen3_moe_args();
    args.num_key_value_heads = 2;
    assert!(local_qwen3_moe_args(&args, &plan(4)).is_err());
    assert!(local_qwen3_moe_args(&args, &plan(2)).is_ok());
}

tp_batched_decode_test!(
    tensor_parallel_qwen3_moe_tp2_native_batched_decode,
    make_tp_qwen3_moe_model,
    2
);
tp_batched_decode_test!(
    tensor_parallel_qwen3_moe_tp1_native_batched_decode,
    make_tp_qwen3_moe_model,
    1
);

#[test]
fn tensor_parallel_qwen3_moe_last_row_matches_full_forward_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for tp_size in [1, 2, 4] {
        assert_last_row_matches_full_row(&make_tp_qwen3_moe_model(tp_size), true);
    }
}

/// Issue #3239 change 7: a two-rank plan must shard the mxfp8 `{p}.scales`
/// plane with `{p}.weight` and replicate the `[1]` `{p}.global_scale` sidecar.
///
/// The plan names weights only; `logical_weight_name` is what routes a
/// companion key to its weight's shard spec, so the two halves of the check
/// are "the weight is column/row parallel as expected" and "the companion key
/// resolves to that same weight name". A replica of a `[1]` scalar is what
/// makes the per-tensor residual correct on every rank.
#[test]
fn ministral3_fp8_plan_shards_scales_with_the_weight_and_replicates_global_scale() {
    let config = ShardConfig {
        tp_size: 2,
        ..ShardConfig::default()
    };
    // The architecture strings this checkpoint reports: the wrapper's
    // `mistral3` and the text tower's `ministral3`.
    for architecture in ["ministral3", "mistral3"] {
        let plan = generate_shard_plan(architecture, 1, &config)
            .unwrap_or_else(|e| panic!("a two-rank {architecture} plan: {e}"));
        assert_fp8_companions_follow_their_weight(&plan);
    }
}

fn assert_fp8_companions_follow_their_weight(
    plan: &crate::distributed::tensor_parallel::ModelShardPlan,
) {
    let q = "model.layers.0.self_attn.q_proj";
    let o = "model.layers.0.self_attn.o_proj";
    let down = "model.layers.0.mlp.down_proj";

    // q_proj is column parallel on axis 0, o_proj and down_proj row parallel on
    // axis 1: the scale plane `[out, in / 32]` shares the weight's axis, so a
    // row shard of the weight always pairs with the same rows of scales.
    for (prefix, axis) in [(q, 0usize), (o, 1), (down, 1)] {
        let scales = format!("{prefix}.scales");
        assert_eq!(
            logical_weight_name(&scales),
            format!("{prefix}.weight"),
            "{scales} must route to its weight's shard spec"
        );
        let (_, spec) = plan
            .expand_weight_names()
            .into_iter()
            .find(|(name, _)| *name == format!("{prefix}.weight"))
            .unwrap_or_else(|| panic!("{prefix}.weight is in the plan"));
        assert_eq!(spec.shard_axis, axis, "{prefix} shards on axis {axis}");
    }

    // The global scale is a `[1]` sidecar: it has no `.weight` companion, so
    // nothing shards it and every rank keeps its own copy.
    let global = format!("{q}.global_scale");
    assert_eq!(logical_weight_name(&global), global);
    assert!(
        !plan
            .expand_weight_names()
            .iter()
            .any(|(name, _)| *name == global),
        "a global_scale sidecar must not be listed as a shard target"
    );
}

const SCALAR_K_SCALE: &str = "model.layers.0.self_attn.k_proj.k_scale";
const SCALAR_V_SCALE: &str = "model.layers.0.self_attn.v_proj.v_scale";

/// Adds the 0-d per-layer `k_scale`/`v_scale` a ModelOpt NVFP4 checkpoint
/// carries.
fn with_scalar_scales(mut weights: WeightMap) -> WeightMap {
    weights.insert(
        SCALAR_K_SCALE.to_string(),
        mlxcel_core::from_slice_f32(&[0.5], &[]),
    );
    weights.insert(
        SCALAR_V_SCALE.to_string(),
        mlxcel_core::from_slice_f32(&[0.25], &[]),
    );
    weights
}

/// Every rank of a tp 2 shard receives both scalars unchanged.
fn assert_scalars_replicated(shard: impl Fn(usize) -> anyhow::Result<WeightMap>) {
    for rank in 0..2 {
        let sharded = shard(rank).unwrap();
        let k = sharded.get(SCALAR_K_SCALE).expect("k_scale kept");
        assert!(mlxcel_core::array_shape(k).is_empty());
        assert_eq!(mlxcel_core::item_f32(k), 0.5);
        let v = sharded.get(SCALAR_V_SCALE).expect("v_scale kept");
        assert!(mlxcel_core::array_shape(v).is_empty());
        assert_eq!(mlxcel_core::item_f32(v), 0.25);
    }
}

fn assert_tp_logits_match<F: LanguageModel, T: LanguageModel>(full: &F, tp: &T) {
    let input_ids = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let mut full_caches = full.make_caches();
    let mut tp_caches = tp.make_caches();
    let want = full.forward(&input_ids, &mut full_caches, None);
    let got = tp.forward(&input_ids, &mut tp_caches, None);
    let diff = max_abs_diff(&want, &got);
    assert!(diff < 1e-4, "tp 2: max_abs_diff {diff}");
}

/// #3781: the shared dense shard path (Llama, dense Qwen3, Hunyuan dense)
/// replicates 0-d scales instead of refusing an empty shape.
#[test]
fn tensor_parallel_qwen3_replicates_scalar_weights() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_qwen3_args();
    let weights = with_scalar_scales(make_test_qwen3_weight_map());
    let plan = generate_shard_plan(
        "qwen3",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    assert_scalars_replicated(|rank| shard_weight_map(&weights, &plan, rank));

    let full = Qwen3Model::from_weights(&weights, &args).unwrap();
    let tp = TensorParallelQwen3Model::from_full_weights(&args, &weights, &plan).unwrap();
    assert_tp_logits_match(&full, &tp);
}

#[test]
fn tensor_parallel_gemma3_replicates_scalar_weights() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_gemma3_args();
    let weights = with_scalar_scales(make_test_gemma3_weight_map());
    let plan = generate_shard_plan(
        "gemma3_text",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    assert_scalars_replicated(|rank| shard_gemma3_weight_map(&weights, &plan, rank, &args));

    let full =
        Gemma3Wrapper::new(crate::models::Gemma3Model::from_weights(&weights, &args).unwrap());
    let tp = TensorParallelGemma3Model::from_full_weights(&args, &weights, &plan).unwrap();
    assert_tp_logits_match(&full, &tp);
}

#[test]
fn tensor_parallel_gemma4_replicates_scalar_weights() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_gemma4_args();
    let weights = with_scalar_scales(make_test_gemma4_weight_map());
    let plan = generate_shard_plan(
        "gemma4",
        args.text_args().num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    assert_scalars_replicated(|rank| shard_gemma4_weight_map(&weights, &plan, rank, &args));

    let full =
        Gemma4Wrapper::new(crate::models::Gemma4Model::from_weights(&weights, &args).unwrap());
    let tp = TensorParallelGemma4Model::from_full_weights(&args, &weights, &plan).unwrap();
    assert_tp_logits_match(&full, &tp);
}

#[test]
fn tensor_parallel_qwen35_replicates_scalar_weights() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_qwen35_args();
    let weights = with_scalar_scales(make_test_qwen35_weight_map());
    let plan = generate_shard_plan(
        "qwen3_5",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    assert_scalars_replicated(|rank| shard_qwen35_weight_map(&weights, &plan, rank, &args));

    let full = Qwen35Model::from_weights(&weights, &args).unwrap();
    let tp = TensorParallelQwen35Model::from_full_weights(&args, &weights, &plan, None).unwrap();
    assert_tp_logits_match(&full, &tp);
}

#[test]
fn tensor_parallel_ernie45_replicates_scalar_weights() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = make_test_ernie45_args();
    let weights = with_scalar_scales(make_test_weight_map());
    let plan = generate_shard_plan(
        "ernie4_5",
        args.num_hidden_layers,
        &ShardConfig::with_tp_size(2),
    )
    .unwrap();
    assert_scalars_replicated(|rank| shard_ernie45_weight_map(&weights, &plan, rank, &args));

    let full = Ernie45Model::from_weights(&weights, &args).unwrap();
    let tp = TensorParallelErnie45Model::from_full_weights(&args, &weights, &plan).unwrap();
    assert_tp_logits_match(&full, &tp);
}
