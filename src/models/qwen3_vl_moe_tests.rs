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

//! Qwen3-VL-MoE expert tests: the loader's bound on declared quantization
//! params (issue #958) and the fused-kernel `dff` decline (issue #1884), both
//! reached through the shared `switch_layers::SwitchGLU` the family now holds.

use super::{Qwen3VLMoeConfig, Qwen3VLMoeModel, SparseMoeBlock};
use crate::models::embedding_test_support::{Rng, mlx_test_guard};
use crate::models::qwen_vl_batched_decode_test_support::RowPositionState;
use crate::models::switch_layers::{
    HONEST_EXPERT_GROUP_SIZE, HOSTILE_QUANT_PARAMS, insert_honest_affine_swiglu_experts,
    insert_stacked_quantized_expert_plane,
};
use mlxcel_core::cache::SequenceId;
use mlxcel_core::weights::WeightMap;

/// Honest 4-bit expert geometry: `packed_in * 32 == bits * num_groups *
/// group_size` (8 * 32 == 4 * 1 * 64), so the positive control below is a plane
/// MLX can actually describe.
const EXPERTS: i32 = 3;
const OUT: i32 = 4;
const PACKED_IN: i32 = 8;
const NUM_GROUPS: i32 = 1;
const GROUP_SIZE: i32 = 64;
const BITS: i32 = 4;

pub(crate) fn tiny_qwen3_vl_moe_model() -> Qwen3VLMoeModel {
    const HIDDEN: i32 = 16;
    const HEAD_DIM: i32 = 8;
    const HEADS: i32 = 2;
    const KV_HEADS: i32 = 1;
    const VOCAB: i32 = 32;
    const EXPERTS: i32 = 2;
    const DFF: i32 = 12;
    let config: Qwen3VLMoeConfig = serde_json::from_value(serde_json::json!({
        "hidden_size": HIDDEN,
        "num_hidden_layers": 1,
        "intermediate_size": 24,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "vocab_size": VOCAB,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_scaling": {"mrope_section": [2, 1, 1], "type": "default"},
        "tie_word_embeddings": true,
        "num_experts": EXPERTS,
        "num_experts_per_tok": 1,
        "decoder_sparse_step": 1,
        "moe_intermediate_size": DFF,
        "norm_topk_prob": true
    }))
    .expect("tiny Qwen3-VL-MoE config parses");
    let mut rng = Rng::new(0x2562_3003);
    let mut weights = WeightMap::new();
    rng.insert(
        &mut weights,
        "model.embed_tokens.weight",
        &[VOCAB, HIDDEN],
        0.4,
    );
    let p = "model.layers.0";
    for (name, shape) in [
        ("self_attn.q_proj.weight", vec![HEADS * HEAD_DIM, HIDDEN]),
        ("self_attn.k_proj.weight", vec![KV_HEADS * HEAD_DIM, HIDDEN]),
        ("self_attn.v_proj.weight", vec![KV_HEADS * HEAD_DIM, HIDDEN]),
        ("self_attn.o_proj.weight", vec![HIDDEN, HEADS * HEAD_DIM]),
        ("self_attn.q_norm.weight", vec![HEAD_DIM]),
        ("self_attn.k_norm.weight", vec![HEAD_DIM]),
        ("input_layernorm.weight", vec![HIDDEN]),
        ("post_attention_layernorm.weight", vec![HIDDEN]),
        ("mlp.gate.weight", vec![EXPERTS, HIDDEN]),
        (
            "mlp.switch_mlp.gate_proj.weight",
            vec![EXPERTS, DFF, HIDDEN],
        ),
        ("mlp.switch_mlp.up_proj.weight", vec![EXPERTS, DFF, HIDDEN]),
        (
            "mlp.switch_mlp.down_proj.weight",
            vec![EXPERTS, HIDDEN, DFF],
        ),
    ] {
        rng.insert(&mut weights, &format!("{p}.{name}"), &shape, 0.2);
    }
    rng.insert(&mut weights, "model.norm.weight", &[HIDDEN], 0.2);
    Qwen3VLMoeModel::from_weights(&weights, &config).expect("tiny Qwen3-VL-MoE loads")
}

pub(crate) fn set_qwen3_moe_state(
    model: &Qwen3VLMoeModel,
    seq_id: SequenceId,
    state: RowPositionState,
    prompt_len: usize,
) {
    match state {
        RowPositionState::Text => {
            model.clear_mrope_state();
            model.bind_mrope_state_to_sequence(seq_id);
        }
        RowPositionState::Delta(delta) => model.set_mrope_state_for_sequence(
            seq_id,
            mlxcel_core::from_slice_i32(&[0, 0, 0], &[3, 1, 1]),
            delta,
        ),
        RowPositionState::Stored { delta } => {
            let len = prompt_len + 1;
            let mut values = Vec::with_capacity(3 * len);
            for axis in 0..3 {
                values.extend((0..len).map(|position| position as i32 + axis * 23));
            }
            model.set_mrope_state_for_sequence(
                seq_id,
                mlxcel_core::from_slice_i32(&values, &[3, 1, len as i32]),
                delta,
            );
        }
    }
}

#[test]
fn qwen3_vl_moe_native_batched_decode_covers_plain_mrope_scatter_and_fallbacks() {
    let _guard = mlx_test_guard();
    let model = tiny_qwen3_vl_moe_model();
    crate::models::qwen_vl_batched_decode_test_support::assert_native_qwen_vl_contract(
        &model,
        |id, state, prompt_len| set_qwen3_moe_state(&model, id, state, prompt_len),
    );
}

/// Fallback-slot DeepStack state (CLI, unbound rows) must not change decode
/// numerics: injection happens at offset 0 only.
#[test]
fn qwen3_vl_moe_fallback_deepstack_state_keeps_exact_per_row_decode() {
    let _guard = mlx_test_guard();
    let model = tiny_qwen3_vl_moe_model();
    crate::models::qwen_vl_batched_decode_test_support::assert_decode_matches_rows_with_global_state(
        &model,
        || {
            model.set_deepstack_state(
                mlxcel_core::zeros(&[1, 1], mlxcel_core::dtype::BOOL),
                vec![mlxcel_core::zeros(
                    &[1, 1, 16],
                    mlxcel_core::dtype::FLOAT32,
                )],
            );
            assert!(model.deepstack_state.has_fallback());
        },
    );
}

/// Two image requests admitted in one drain tick: each sequence's prefill
/// injects its own DeepStack entry (#2567).
#[test]
fn qwen3_vl_moe_bound_deepstack_entries_stay_with_their_sequences() {
    let _guard = mlx_test_guard();
    let model = tiny_qwen3_vl_moe_model();
    crate::models::deepstack_state_test_support::assert_bound_deepstack_entries_stay_with_their_sequences(
        &model,
        16,
        1,
        crate::models::deepstack_state_test_support::DeepStackHooks {
            set_state: &|masks, embeds| model.set_deepstack_state(masks, embeds),
            bind: &|seq_id| model.bind_mrope_state_to_sequence(seq_id),
            embed: &|ids| model.get_embed_tokens(ids),
        },
    );
}

/// A text-only offset-0 prefill on another sequence must not clear a bound
/// DeepStack entry (#2567).
#[test]
fn qwen3_vl_moe_text_only_forward_keeps_bound_deepstack_entry() {
    let _guard = mlx_test_guard();
    let model = tiny_qwen3_vl_moe_model();
    crate::models::deepstack_state_test_support::assert_text_only_forward_keeps_bound_deepstack_entry(
        &model,
        16,
        1,
        crate::models::deepstack_state_test_support::DeepStackHooks {
            set_state: &|masks, embeds| model.set_deepstack_state(masks, embeds),
            bind: &|seq_id| model.bind_mrope_state_to_sequence(seq_id),
            embed: &|ids| model.get_embed_tokens(ids),
        },
    );
}

/// The decoder layer prefix `SparseMoeBlock::from_weights` is handed, and the
/// first expert plane its shared loader reads under it.
const LAYER_PREFIX: &str = "model.layers.0";
const PREFIX: &str = "model.layers.0.mlp.switch_mlp.gate_proj";

/// Smallest Qwen3-VL-MoE text config that parses. `quantization: None` leaves
/// the declared pair at the config type's `0` / `0` fallback, which is itself a
/// hostile pair and must still load a non-quantized plane.
fn config_with(quantization: Option<(i32, i32)>) -> Qwen3VLMoeConfig {
    let mut config = serde_json::json!({
        "hidden_size": OUT,
        "num_hidden_layers": 1,
        "intermediate_size": 8,
        "num_attention_heads": 1,
        "vocab_size": 8,
        "num_experts": EXPERTS,
        "num_experts_per_tok": 1,
    });
    if let Some((group_size, bits)) = quantization {
        config["quantization"] = serde_json::json!({ "group_size": group_size, "bits": bits });
    }
    serde_json::from_value(config).expect("test qwen3_vl_moe config must parse")
}

fn insert_router(weights: &mut WeightMap) {
    let n = (EXPERTS * OUT) as usize;
    weights.insert(
        format!("{LAYER_PREFIX}.mlp.gate.weight"),
        mlxcel_core::from_slice_f32(&vec![0.1f32; n], &[EXPERTS, OUT]),
    );
}

// Call the borrowed loader directly to exercise the lazy fallback even on CUDA.
#[test]
fn qwen3_vl_moe_rejects_gaps_in_lazy_numbered_experts() {
    let _guard = mlx_test_guard();
    let mut weights = WeightMap::new();
    insert_router(&mut weights);
    let config = config_with(None);
    let leaves = ["gate_proj", "up_proj", "down_proj"];
    for leaf in leaves {
        for i in 0..EXPERTS {
            weights.insert(
                format!("{LAYER_PREFIX}.mlp.experts.{i}.{leaf}.weight"),
                mlxcel_core::from_slice_f32(&[0.1; 16], &[OUT, OUT]),
            );
        }
    }
    SparseMoeBlock::from_weights(&weights, &config, LAYER_PREFIX).expect("complete bank");
    for leaf in leaves {
        let key = format!("{LAYER_PREFIX}.mlp.experts.1.{leaf}.weight");
        let plane = weights.remove(&key).unwrap();
        let err = SparseMoeBlock::from_weights(&weights, &config, LAYER_PREFIX)
            .err()
            .expect("truncated expert bank");
        assert!(err.contains(&format!("{leaf}.weight")), "{err}");
        assert!(err.contains("expected 3 experts, found 1"), "{err}");
        weights.insert(key, plane);
    }
}

/// The pair this loader stores is handed straight to `gather_qmm`, which
/// crosses the cxx bridge as `UniquePtr<MlxArray>` rather than `Result`. A C++
/// throw there is an uncatchable `std::terminate`,
/// so losing the bound turns a rejected load into an uncatchable abort at the
/// first routed forward pass in production. This test asserts on the load
/// result rather than running a forward pass, so a regression fails cleanly
/// here instead of aborting the test binary.
///
/// It drives the family's own block loader rather than the shared
/// `SwitchLinear` directly, so it also pins that `SparseMoeBlock::from_weights`
/// routes the declared pair from `Qwen3VLMoeConfig` into a bounded loader.
#[test]
fn qwen3_vl_moe_switch_linear_rejects_quantization_params_that_would_abort_gather_qmm() {
    let mut weights = WeightMap::new();
    for leaf in ["gate_proj", "up_proj", "down_proj"] {
        insert_stacked_quantized_expert_plane(
            &mut weights,
            &format!("{LAYER_PREFIX}.mlp.switch_mlp.{leaf}"),
            EXPERTS,
            OUT,
            PACKED_IN,
            NUM_GROUPS,
        );
    }
    // A non-quantized router, so the declared pair can only reach the experts.
    insert_router(&mut weights);

    // Positive control first, so a guard that rejected every quantized plane
    // could not pass this test.
    if let Err(e) = SparseMoeBlock::from_weights(
        &weights,
        &config_with(Some((GROUP_SIZE, BITS))),
        LAYER_PREFIX,
    ) {
        panic!("honest 4-bit expert planes must load: {e}");
    }

    for (group_size, bits, field) in HOSTILE_QUANT_PARAMS {
        let err = match SparseMoeBlock::from_weights(
            &weights,
            &config_with(Some((group_size, bits))),
            LAYER_PREFIX,
        ) {
            Ok(_) => panic!(
                "(group_size {group_size}, bits {bits}) must be refused at load, \
                 not stored for gather_qmm"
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

    // A bf16 expert plane carries no packing and no `.scales`, so the declared
    // pair is inert on the `gather_mm` path and must not gate the load, even at
    // the unset `0` / `0` fallback.
    let mut dense = WeightMap::new();
    let n = (EXPERTS * OUT * PACKED_IN) as usize;
    for leaf in ["gate_proj", "up_proj", "down_proj"] {
        dense.insert(
            format!("{LAYER_PREFIX}.mlp.switch_mlp.{leaf}.weight"),
            mlxcel_core::from_slice_f32(&vec![0.0f32; n], &[EXPERTS, OUT, PACKED_IN]),
        );
    }
    insert_router(&mut dense);
    if let Err(e) = SparseMoeBlock::from_weights(&dense, &config_with(None), LAYER_PREFIX) {
        panic!("a non-quantized expert plane must load with an unset pair: {e}");
    }
}

/// Qwen3-VL-MoE built the Qwen3-MoE expert copy by hand before issue #1884, so
/// it inherited that copy's missing `dff` bound. Through the family's own block
/// loader, experts of Dff 14400 (above the 4096 Metal, 8192 CUDA and 14336 ROCm defaults)
/// must now decline the fused kernel, while Dff 64 on the same geometry must
/// still dispatch it. The positive half launches the kernel, which aborts on a
/// backend without a port (issue #1803), so it is gated on
/// `fused_moe_kernels_available()`.
#[test]
fn qwen3_vl_moe_fused_kernel_declines_experts_wider_than_the_dff_bound() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if std::env::var_os("MLXCEL_FUSED_MOE_MAX_DFF").is_some() {
        eprintln!(
            "skipping: MLXCEL_FUSED_MOE_MAX_DFF is set, so the default bound this test pins is \
             not in force"
        );
        return;
    }
    let hidden = HONEST_EXPERT_GROUP_SIZE;
    let block = |dff: i32| {
        let mut weights = WeightMap::new();
        insert_honest_affine_swiglu_experts(
            &mut weights,
            &format!("{LAYER_PREFIX}.mlp.switch_mlp"),
            2,
            hidden,
            dff,
        );
        weights.insert(
            format!("{LAYER_PREFIX}.mlp.gate.weight"),
            mlxcel_core::from_slice_f32(&vec![0.1f32; (2 * hidden) as usize], &[2, hidden]),
        );
        let mut config = config_with(Some((hidden, 4)));
        config.num_experts = 2;
        SparseMoeBlock::from_weights(&weights, &config, LAYER_PREFIX)
            .expect("honest affine 4-bit experts must load")
    };
    let x = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&vec![0.05f32; hidden as usize], &[1, hidden]),
        mlxcel_core::dtype::BFLOAT16,
    );
    let indices = mlxcel_core::from_slice_i32(&[0, 1], &[1, 2]);
    let scores = mlxcel_core::from_slice_f32(&[0.5, 0.5], &[1, 2]);

    assert!(
        block(14400)
            .experts
            .forward_fused_kernel(&x, &indices, &scores)
            .is_none(),
        "Dff 14400 is above every default bound, so the fused kernel must decline"
    );

    if !mlxcel_core::fused_moe_kernels_available() {
        eprintln!(
            "skipping the positive control: this backend has no fused MoE kernel port (#1803)"
        );
        return;
    }
    let dispatched = block(hidden)
        .experts
        .forward_fused_kernel(&x, &indices, &scores)
        .expect("Dff 64 is below both bounds, so the fused kernel must dispatch");
    mlxcel_core::eval(&dispatched);
    assert_eq!(
        mlxcel_core::array_shape(&dispatched)
            .iter()
            .product::<i32>(),
        hidden
    );
}
