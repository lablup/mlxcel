// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Each family's constructor refuses a checkpoint with a module of another
//! shape than its config implies, and keeps loading the shapes that are served
//! correctly (issue #4451).

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::json;

use crate::models::embedding_test_support::{Rng, mlx_test_guard};
use crate::models::gemma3::gemma3_stage_tests;
use crate::models::{Gemma3Model, Llama3Model, MixtralModel, Qwen3Model};
use crate::vision::llmjp_vl_test_support as tiny;

struct Family {
    name: &'static str,
    weights: fn() -> WeightMap,
    load: fn(&WeightMap) -> Result<(), String>,
    /// Prefixes of the first layer's gate, up and down projections.
    mlp: [&'static str; 3],
}

const DENSE_MLP: [&str; 3] = [
    "model.layers.0.mlp.gate_proj",
    "model.layers.0.mlp.up_proj",
    "model.layers.0.mlp.down_proj",
];

const FAMILIES: [Family; 4] = [
    // Mistral and Qwen2 build this model too.
    Family {
        name: "llama",
        weights: || tiny::tiny_text_weights(&mut Rng::new(0x4451), false, false),
        load: |w| Llama3Model::from_weights(w, &tiny::tiny_llama_args()).map(|_| ()),
        mlp: DENSE_MLP,
    },
    // This config ties the head to the embedding table.
    Family {
        name: "qwen3",
        weights: || tiny::tiny_text_weights(&mut Rng::new(0x4451), true, true),
        load: |w| Qwen3Model::from_weights(w, &tiny::tiny_qwen3_args()).map(|_| ()),
        mlp: DENSE_MLP,
    },
    Family {
        name: "gemma3",
        weights: gemma3_stage_tests::weights,
        load: |w| Gemma3Model::from_weights(w, &gemma3_stage_tests::args()).map(|_| ()),
        mlp: DENSE_MLP,
    },
    Family {
        name: "mixtral",
        weights: mixtral_weights,
        load: |w| MixtralModel::from_weights(w, &mixtral_args()).map(|_| ()),
        mlp: [
            "model.layers.0.block_sparse_moe.switch_mlp.w1",
            "model.layers.0.block_sparse_moe.switch_mlp.w3",
            "model.layers.0.block_sparse_moe.switch_mlp.w2",
        ],
    },
];

fn mixtral_args() -> crate::models::mixtral::ModelArgs {
    serde_json::from_value(json!({
        "model_type": "mixtral",
        "vocab_size": 12,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_experts_per_tok": 2,
        "num_local_experts": 4,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0
    }))
    .expect("mixtral args")
}

fn mixtral_weights() -> WeightMap {
    let moe = "model.layers.0.block_sparse_moe";
    let attn = "model.layers.0.self_attn";
    let mut weights = WeightMap::new();
    for (name, shape) in [
        ("model.embed_tokens".to_string(), &[12, 8][..]),
        ("lm_head".to_string(), &[12, 8]),
        ("model.norm".to_string(), &[8]),
        ("model.layers.0.input_layernorm".to_string(), &[8]),
        ("model.layers.0.post_attention_layernorm".to_string(), &[8]),
        (format!("{attn}.q_proj"), &[8, 8]),
        (format!("{attn}.k_proj"), &[4, 8]),
        (format!("{attn}.v_proj"), &[4, 8]),
        (format!("{attn}.o_proj"), &[8, 8]),
        (format!("{moe}.gate"), &[4, 8]),
        (format!("{moe}.switch_mlp.w1"), &[4, 16, 8]),
        (format!("{moe}.switch_mlp.w2"), &[4, 8, 16]),
        (format!("{moe}.switch_mlp.w3"), &[4, 16, 8]),
    ] {
        weights.insert(format!("{name}.weight"), zeros(shape));
    }
    weights
}

fn zeros(shape: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::zeros(shape, mlxcel_core::dtype::FLOAT32)
}

fn shape(weights: &WeightMap, module: &str) -> Vec<i32> {
    mlxcel_core::array_shape(&weights[&format!("{module}.weight")])
}

/// Replace a module's weight by one whose `axis`, counted from the end, has
/// `change` applied, and return the new shape.
fn resize(
    weights: &mut WeightMap,
    module: &str,
    axis_from_end: usize,
    change: impl Fn(i32) -> i32,
) -> Vec<i32> {
    let mut shape = shape(weights, module);
    let axis = shape.len() - axis_from_end;
    shape[axis] = change(shape[axis]);
    weights.insert(format!("{module}.weight"), zeros(&shape));
    shape
}

#[track_caller]
fn assert_refused(family: &Family, weights: &WeightMap, parts: &[&str]) {
    let err = (family.load)(weights)
        .err()
        .unwrap_or_else(|| panic!("{}: {parts:?} must be refused", family.name));
    for part in parts {
        assert!(err.contains(part), "{}: no {part:?} in: {err}", family.name);
    }
}

#[test]
fn a_projection_of_another_shape_is_a_load_error() {
    let _guard = mlx_test_guard();
    for family in &FAMILIES {
        (family.load)(&(family.weights)()).unwrap_or_else(|e| panic!("{}: {e}", family.name));
        let attention = ["q_proj", "k_proj", "v_proj", "o_proj"]
            .map(|leaf| format!("model.layers.0.self_attn.{leaf}"));
        let modules = attention.iter().map(String::as_str).chain(family.mlp);
        for module in modules {
            for axis_from_end in [1, 2] {
                let mut weights = (family.weights)();
                let expected = shape(&weights, module);
                let found = resize(&mut weights, module, axis_from_end, |n| n / 2);
                assert_refused(
                    family,
                    &weights,
                    &[
                        &format!("{module}.weight"),
                        &format!("{expected:?}"),
                        &format!("{found:?}"),
                    ],
                );
            }
        }
    }
}

#[test]
fn a_short_embedding_table_is_refused_and_a_padded_one_loads() {
    let _guard = mlx_test_guard();
    for family in &FAMILIES {
        let mut padded = (family.weights)();
        resize(&mut padded, "model.embed_tokens", 2, |rows| rows + 8);
        (family.load)(&padded).unwrap_or_else(|e| panic!("{} padded: {e}", family.name));

        let mut short = (family.weights)();
        let vocab_size = shape(&short, "model.embed_tokens")[0];
        resize(&mut short, "model.embed_tokens", 2, |rows| rows - 1);
        assert_refused(
            family,
            &short,
            &[
                "model.embed_tokens.weight",
                &format!("{} rows", vocab_size - 1),
                &format!("vocab_size {vocab_size}"),
            ],
        );

        let mut narrow = (family.weights)();
        resize(&mut narrow, "model.embed_tokens", 1, |width| width / 2);
        assert_refused(family, &narrow, &["model.embed_tokens.weight"]);
    }
}

/// `intermediate_size` is not read by a forward, so an MLP whose projections
/// agree on another width computes correctly and keeps loading.
#[test]
fn an_mlp_that_agrees_on_another_width_still_loads() {
    let _guard = mlx_test_guard();
    for family in &FAMILIES {
        let mut weights = (family.weights)();
        let [gate, up, down] = family.mlp;
        for (module, axis_from_end) in [(gate, 2), (up, 2), (down, 1)] {
            resize(&mut weights, module, axis_from_end, |n| n * 2);
        }
        (family.load)(&weights).unwrap_or_else(|e| panic!("{}: {e}", family.name));
    }
}

#[test]
fn a_mixtral_router_past_the_expert_stack_is_refused() {
    let _guard = mlx_test_guard();
    let mixtral = &FAMILIES[3];
    let router = "model.layers.0.block_sparse_moe.gate";
    let mut weights = mixtral_weights();
    resize(&mut weights, router, 2, |experts| experts + 1);
    assert_refused(
        mixtral,
        &weights,
        &[&format!("{router}.weight"), "5 experts"],
    );
    let mut weights = mixtral_weights();
    resize(&mut weights, router, 1, |hidden| hidden / 2);
    assert_refused(mixtral, &weights, &[&format!("{router}.weight")]);
}

/// The published multimodal Gemma 3 configs do not declare `vocab_size`.
#[test]
fn an_undeclared_gemma3_vocab_size_does_not_constrain_the_table() {
    let _guard = mlx_test_guard();
    let args: crate::models::gemma3::ModelArgs =
        serde_json::from_value(json!({"hidden_size": 8})).expect("gemma3 args");
    assert_eq!(args.vocab_size, 0);
    let args = crate::models::gemma3::ModelArgs {
        vocab_size: args.vocab_size,
        ..gemma3_stage_tests::args()
    };
    Gemma3Model::from_weights(&gemma3_stage_tests::weights(), &args)
        .map(|_| ())
        .expect("an undeclared vocab_size loads");
}
