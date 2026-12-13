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

//! SenseNova-Loop (#3899): the sanitize step on a 4-bit converted checkpoint,
//! and rows of different prompt lengths sharing a native decode step.

use mlxcel_core::cache::{LayerState, LayerStateForward, SequenceId};
use mlxcel_core::dtype;
use mlxcel_core::weights::WeightMap;

use super::*;

/// The shape `mlx_vlm.convert -q` produces under
/// `SenseNovaLoop.quant_predicate`: every non-router linear quantized (packed
/// `uint32` plus bf16 sidecars), the routers left as bf16. The sanitize step
/// must leave the quantized planes as stored and cast only the routers to
/// float32, value for value.
#[test]
fn quantized_non_router_weights_load_beside_float32_routers() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let quantized = "model.layers.4.mlp.gate_proj";
    let mut weights = WeightMap::new();
    weights.insert(
        format!("{quantized}.weight"),
        mlxcel_core::zeros(&[16, 1], dtype::UINT32),
    );
    for sidecar in ["scales", "biases"] {
        weights.insert(
            format!("{quantized}.{sidecar}"),
            mlxcel_core::astype(&det_array(&[16, 1], 0.2, 0.1, 1.0), dtype::BFLOAT16),
        );
    }
    let routers = [
        "model.layers.4.mhc_attn.weight",
        "model.layers.4.mhc_attn.bias",
        "model.layers.4.mhc_ffn.weight",
        "model.layers.4.mhc_ffn.bias",
    ];
    for (i, router) in routers.iter().enumerate() {
        let shape: &[i32] = if router.ends_with(".bias") {
            &[8]
        } else {
            &[8, 16]
        };
        let stored = mlxcel_core::astype(&det_array(shape, 0.3, i as f64, 0.5), dtype::BFLOAT16);
        weights.insert((*router).to_string(), stored);
    }
    let router_bf16: Vec<Vec<f32>> = routers.iter().map(|r| values(&weights[*r])).collect();

    prepare_text_weights(&mut weights).expect("quantized non-router weights load");

    assert_eq!(
        mlxcel_core::array_dtype(&weights[&format!("{quantized}.weight")]),
        dtype::UINT32
    );
    for sidecar in ["scales", "biases"] {
        assert_eq!(
            mlxcel_core::array_dtype(&weights[&format!("{quantized}.{sidecar}")]),
            dtype::BFLOAT16,
            "{sidecar} is left as stored"
        );
    }
    for (router, expected) in routers.iter().zip(&router_bf16) {
        assert_eq!(
            mlxcel_core::array_dtype(&weights[*router]),
            dtype::FLOAT32,
            "{router} is float32"
        );
        assert_eq!(
            &values(&weights[*router]),
            expected,
            "{router} keeps its bf16 value"
        );
    }
}

/// The server path for this family: `supports_padded_prefill` is false, so
/// prompts of different lengths are prefilled in separate cohorts and then
/// share one native decode step at unequal offsets. Three batched decode steps
/// over rows prefilled alone at lengths 5 and 9 must match each row decoded
/// alone.
#[test]
fn unequal_length_rows_prefilled_alone_decode_together_like_the_solo_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(true, true);
    let ids = [SequenceId::from_raw(83_100), SequenceId::from_raw(83_101)];
    for id in ids {
        model.prepare_sequence_state(id);
    }
    let run = |rows: &mut [&mut [LayerState]], seq_ids: &[SequenceId], tokens: &[i32]| {
        let len = (tokens.len() / rows.len()) as i32;
        let input = mlxcel_core::from_slice_i32(tokens, &[rows.len() as i32, len]);
        let request = LayerStateForward::tokens(&input).with_seq_ids(Some(seq_ids));
        values(&model.forward_layer_state(&request, rows).expect("forward"))
    };
    let prompts: [&[i32]; 2] = [&[3, 7, 1, 12, 5], &[9, 2, 14, 6, 4, 11, 0, 13, 8]];
    let steps = [[8, 11], [2, 6], [15, 1]];

    // Solo reference: each row prefilled and decoded on its own.
    let mut solo = [Vec::new(), Vec::new()];
    for (row, prompt) in prompts.iter().enumerate() {
        let mut state = model.make_layer_state().expect("state");
        let _ = run(&mut [&mut state[..]], &ids[row..=row], prompt);
        for step in &steps {
            solo[row].push(run(&mut [&mut state[..]], &ids[row..=row], &[step[row]]));
        }
    }

    // Separate prefill cohorts, then one shared decode step per token.
    let mut a = model.make_layer_state().expect("state");
    let mut b = model.make_layer_state().expect("state");
    let _ = run(&mut [&mut a[..]], &ids[0..1], prompts[0]);
    let _ = run(&mut [&mut b[..]], &ids[1..2], prompts[1]);
    let row_len = VOCAB as usize;
    for (i, step) in steps.iter().enumerate() {
        let batched = run(&mut [&mut a[..], &mut b[..]], &ids, step);
        assert_eq!(batched.len(), 2 * row_len, "one logit row per sequence");
        for (row, expected) in solo.iter().enumerate() {
            assert_close(
                &batched[row * row_len..(row + 1) * row_len],
                &expected[i],
                1e-5,
                &format!(
                    "decode step {i}, row {row} (prompt length {})",
                    prompts[row].len()
                ),
            );
        }
    }
}
