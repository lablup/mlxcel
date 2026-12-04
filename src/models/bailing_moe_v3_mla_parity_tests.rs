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

//! Bit-exact parity of `bailing_moe_v3`'s head-gated MLA against the frozen
//! pre-#3782 oracle: a prefill and two cached decode steps over both query
//! forms, with the layer's fixed causal mode and the per-head output gate.

use serde_json::json;

use super::{GatedMlaAttention, ModelArgs};
use crate::models::bailing_mla_parity_oracle::{
    OracleConfig, OracleMla, assert_bit_identical, insert_weights, run_steps,
};
use crate::models::mla_rope::MlaRope;
use mlxcel_core::weights::WeightMap;

const PREFIX: &str = "model.layers.1.attention";

fn args(q_lora_rank: Option<usize>) -> ModelArgs {
    serde_json::from_value(json!({
        "model_type": "bailing_hybrid",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 16,
        "moe_intermediate_size": 8,
        "moe_shared_expert_intermediate_size": 8,
        "num_hidden_layers": 3,
        "num_attention_heads": 2,
        "head_dim": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_shared_experts": 1,
        "first_k_dense_replace": 1,
        "n_group": 2,
        "topk_group": 1,
        "routed_scaling_factor": 2.5,
        "layer_group_size": 2,
        "q_lora_rank": q_lora_rank,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 3,
        "qk_rope_head_dim": 4,
        "v_head_dim": 5,
        "rope_interleave": true,
        "rms_norm_eps": 1e-6,
        "short_conv_kernel_size": 3,
        "rope_theta": 10000.0,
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
        rope_traditional: true,
        gated: true,
    }
}

fn rope(args: &ModelArgs) -> MlaRope {
    MlaRope::from_block(
        args.rope_scaling.as_ref(),
        args.qk_rope_head_dim,
        args.rope_theta,
        None,
        "bailing_moe_v3",
    )
}

#[test]
fn gated_mla_is_bit_identical_to_the_pre_refactor_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for q_lora_rank in [None, Some(6)] {
        let args = args(q_lora_rank);
        let cfg = oracle_config(&args);
        let mut w = WeightMap::new();
        insert_weights(&mut w, PREFIX, &cfg, 47);
        let mla =
            GatedMlaAttention::from_weights(&w, &args, PREFIX, rope(&args)).expect("v3 MLA loads");
        let oracle = OracleMla::from_weights(&w, PREFIX, &cfg, rope(&args));
        let hidden = cfg.hidden;
        let actual = run_steps(hidden, None, |x, cache, _| mla.forward(x, cache));
        let expected = run_steps(hidden, None, |x, cache, m| oracle.forward(x, cache, m));
        assert_bit_identical(
            &actual,
            &expected,
            &format!("bailing_moe_v3 q_lora {q_lora_rank:?}"),
        );
    }
}
