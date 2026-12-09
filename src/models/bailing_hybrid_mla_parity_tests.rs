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

//! Bit-exact parity of `bailing_hybrid`'s MLA against the frozen pre-#3782
//! oracle: a prefill and two cached decode steps, over both query forms, both
//! RoPE pair layouts, and both mask sources (a caller mask and the layer's own
//! causal mode).

use serde_json::json;

use super::{ModelArgs, MultiLatentAttention};
use crate::models::bailing_mla_parity_oracle::{
    OracleConfig, OracleMla, assert_bit_identical, insert_weights, run_steps,
};
use crate::models::mla_rope::MlaRope;
use mlxcel_core::weights::WeightMap;

const PREFIX: &str = "model.layers.1.attention";

fn args(q_lora_rank: Option<usize>, rope_interleave: bool) -> ModelArgs {
    serde_json::from_value(json!({
        "hidden_size": 16,
        "intermediate_size": 16,
        "moe_intermediate_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_shared_experts": 1,
        "n_group": 2,
        "topk_group": 1,
        "first_k_dense_replace": 1,
        "layer_group_size": 2,
        "group_norm_size": 2,
        "vocab_size": 32,
        "routed_scaling_factor": 2.5,
        "head_dim": 4,
        "q_lora_rank": q_lora_rank,
        "kv_lora_rank": 4,
        "qk_rope_head_dim": 4,
        "qk_nope_head_dim": 3,
        "v_head_dim": 5,
        "rope_interleave": rope_interleave,
        "rms_norm_eps": 1e-6,
        "moe_shared_expert_intermediate_size": 8,
    }))
    .expect("config parses")
}

fn oracle_config(args: &ModelArgs) -> OracleConfig {
    OracleConfig {
        hidden: args.hidden_size as i32,
        heads: args.num_attention_heads as i32,
        q_lora_rank: args.q_lora_rank.map(|r| r as i32),
        qk_nope_head_dim: args.qk_nope_head_dim as i32,
        qk_rope_head_dim: args.qk_rope_head_dim as i32,
        v_head_dim: args.v_head_dim as i32,
        kv_lora_rank: args.kv_lora_rank as i32,
        scale: args.attention_scale(),
        eps: args.rms_norm_eps,
        group_size: args.group_size(),
        bits: args.bits(),
        rope_traditional: args.rope_interleave,
        gated: false,
    }
}

fn rope(args: &ModelArgs) -> MlaRope {
    MlaRope::from_block(
        args.rope_scaling.as_ref(),
        args.qk_rope_head_dim,
        args.rope_theta,
        None,
        "bailing_hybrid",
    )
}

/// A `[3, 3]` additive prefill mask that is not plain causal (the last row
/// also drops key 0), so a layer that ignored the caller mask for its own
/// causal mode would change row 2 and fail the parity check.
fn caller_mask_array() -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let n = f32::NEG_INFINITY;
    mlxcel_core::from_slice_f32(&[0.0, n, n, 0.0, 0.0, n, n, 0.0, 0.0], &[3, 3])
}

#[test]
fn mla_is_bit_identical_to_the_pre_refactor_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for q_lora_rank in [None, Some(6)] {
        for rope_interleave in [true, false] {
            for caller_mask in [false, true] {
                let args = args(q_lora_rank, rope_interleave);
                let cfg = oracle_config(&args);
                let mut w = WeightMap::new();
                insert_weights(&mut w, PREFIX, &cfg, 31);
                let mla = MultiLatentAttention::from_weights(&w, &args, PREFIX, rope(&args))
                    .expect("hybrid MLA loads");
                let oracle = OracleMla::from_weights(&w, PREFIX, &cfg, rope(&args));
                let mask = caller_mask.then(caller_mask_array);
                let hidden = cfg.hidden;
                let actual = run_steps(hidden, mask.as_deref(), |x, cache, m| {
                    mla.forward(x, cache, m)
                });
                let expected = run_steps(hidden, mask.as_deref(), |x, cache, m| {
                    oracle.forward(x, cache, m)
                });
                assert_bit_identical(
                    &actual,
                    &expected,
                    &format!(
                        "bailing_hybrid q_lora {q_lora_rank:?} interleave {rope_interleave} caller mask {caller_mask}"
                    ),
                );
            }
        }
    }
}
