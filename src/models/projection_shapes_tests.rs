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
use crate::models::{
    Gemma3Model, GraniteModel, GraniteMoeModel, Llama3Model, MixtralModel, Qwen3Model,
};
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

const FAMILIES: [Family; 6] = [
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
    // Granite Vision and Granite Docling build this model too.
    Family {
        name: "granite",
        weights: granite_weights,
        load: |w| {
            let args = serde_json::from_value(granite_config()).expect("granite args");
            GraniteModel::from_weights(w, &args).map(|_| ())
        },
        mlp: DENSE_MLP,
    },
    Family {
        name: "granitemoe",
        weights: granitemoe_weights,
        load: |w| {
            let args = serde_json::from_value(granite_config()).expect("granitemoe args");
            let mut weights = w
                .iter()
                .map(|(name, tensor)| (name.clone(), mlxcel_core::copy(tensor)))
                .collect();
            GraniteMoeModel::from_weights(&mut weights, &args).map(|_| ())
        },
        mlp: [
            "model.layers.0.block_sparse_moe.switch_mlp.gate_proj",
            "model.layers.0.block_sparse_moe.switch_mlp.up_proj",
            "model.layers.0.block_sparse_moe.switch_mlp.down_proj",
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

/// One config for both Granite decoders: the dense one ignores the expert
/// counts. The other sizes are those of [`mixtral_args`].
fn granite_config() -> serde_json::Value {
    json!({
        "model_type": "granite",
        "vocab_size": 12,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_experts_per_tok": 2,
        "num_local_experts": 4,
        "rms_norm_eps": 1e-5,
        "logits_scaling": 8.0,
        "attention_multiplier": 0.5,
        "embedding_multiplier": 12.0,
        "residual_multiplier": 0.22,
        "tie_word_embeddings": false
    })
}

fn granite_weights() -> WeightMap {
    let mut weights = mixtral_weights();
    weights.retain(|name, _| !name.contains("block_sparse_moe"));
    for (module, shape) in DENSE_MLP.into_iter().zip([[16, 8], [16, 8], [8, 16]]) {
        weights.insert(format!("{module}.weight"), zeros(&shape));
    }
    weights
}

/// Mixtral's layer under the names `mlx_lm.convert` writes for GraniteMoE.
fn granitemoe_weights() -> WeightMap {
    let mut weights = mixtral_weights();
    for (from, to) in [
        ("gate", "router.layer"),
        ("switch_mlp.w1", "switch_mlp.gate_proj"),
        ("switch_mlp.w2", "switch_mlp.down_proj"),
        ("switch_mlp.w3", "switch_mlp.up_proj"),
    ] {
        let name = |leaf: &str| format!("model.layers.0.block_sparse_moe.{leaf}.weight");
        let tensor = weights.remove(&name(from)).expect("a mixtral module");
        weights.insert(name(to), tensor);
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
fn a_mixtral_router_that_does_not_fit_the_expert_stack_is_refused() {
    let _guard = mlx_test_guard();
    let mixtral = &FAMILIES[3];
    let router = "model.layers.0.block_sparse_moe.gate";
    for routed in [5, 2] {
        let mut weights = mixtral_weights();
        resize(&mut weights, router, 2, |_| routed);
        assert_refused(
            mixtral,
            &weights,
            &[&format!("{router}.weight"), &format!("{routed} experts")],
        );
    }
    for selected in [0, 5] {
        let args = crate::models::mixtral::ModelArgs {
            num_experts_per_tok: selected,
            ..mixtral_args()
        };
        let err = MixtralModel::from_weights(&mixtral_weights(), &args)
            .err()
            .expect("the top-k must fit the router");
        assert!(err.contains("num_experts_per_tok"), "{err}");
    }
    let mut weights = mixtral_weights();
    resize(&mut weights, router, 1, |hidden| hidden / 2);
    assert_refused(mixtral, &weights, &[&format!("{router}.weight")]);
}

/// GraniteMoE's forward reads `num_local_experts`, so its router and its expert
/// stack must both have that many rows.
#[test]
fn a_granitemoe_router_or_stack_of_another_expert_count_is_refused() {
    let _guard = mlx_test_guard();
    let granitemoe = &FAMILIES[5];
    let router = "model.layers.0.block_sparse_moe.router.layer";
    for experts in [2, 5] {
        let mut weights = granitemoe_weights();
        resize(&mut weights, router, 2, |_| experts);
        assert_refused(
            granitemoe,
            &weights,
            &[
                &format!("{router}.weight"),
                "[4, 8]",
                &format!("[{experts}, 8]"),
            ],
        );

        let mut weights = granitemoe_weights();
        let [gate, up, down] = granitemoe.mlp;
        resize(&mut weights, gate, 3, |_| experts);
        let parts: &[&str] = &[
            &format!("{gate}.weight"),
            &format!("{experts} experts"),
            "num_local_experts 4",
        ];
        assert_refused(granitemoe, &weights, parts);

        for module in [up, down] {
            resize(&mut weights, module, 3, |_| experts);
        }
        assert_refused(granitemoe, &weights, parts);
    }
}

#[test]
fn granite_zero_attention_heads_are_refused_with_or_without_a_head_dim() {
    let _guard = mlx_test_guard();
    let weights = granite_weights();
    let mut args: crate::models::granite::ModelArgs =
        serde_json::from_value(granite_config()).expect("granite args");
    args.num_attention_heads = 0;
    for head_dim in [None, Some(4)] {
        args.head_dim = head_dim;
        let err = GraniteModel::from_weights(&weights, &args)
            .err()
            .expect("zero attention heads must fail at load time");
        assert!(err.contains("0 attention heads"), "{err}");
    }
}

/// Every tensor here has the shape the config implies, so only the head counts
/// tell that three key/value heads cannot serve four queries.
#[test]
fn granite_head_counts_that_do_not_divide_are_refused() {
    let _guard = mlx_test_guard();
    let mut config = granite_config();
    config["num_attention_heads"] = 4.into();
    config["num_key_value_heads"] = 3.into();
    let args = serde_json::from_value(config).expect("granite args");
    let mut weights = granite_weights();
    for leaf in ["k_proj", "v_proj"] {
        let module = format!("model.layers.0.self_attn.{leaf}");
        resize(&mut weights, &module, 2, |_| 6);
    }
    let err = GraniteModel::from_weights(&weights, &args)
        .err()
        .expect("the key/value heads must divide the attention heads");
    assert!(err.contains("3 key/value heads"), "{err}");
}

/// The Qwen3 config ties the head, so it has none to damage.
#[test]
fn an_untied_head_of_another_width_is_refused_and_a_short_one_loads() {
    let _guard = mlx_test_guard();
    for family in FAMILIES.iter().filter(|family| family.name != "qwen3") {
        let mut short = (family.weights)();
        resize(&mut short, "lm_head", 2, |rows| rows - 1);
        (family.load)(&short).unwrap_or_else(|e| panic!("{}: {e}", family.name));
        let mut narrow = (family.weights)();
        resize(&mut narrow, "lm_head", 1, |width| width / 2);
        assert_refused(family, &narrow, &["lm_head.weight"]);
    }
}

/// The Idefics2 connector builds its MLPs with the Llama loader at widths of
/// its own: vision to text for the projection, four times the text width
/// inside the perceiver. The released checkpoint has 1152, 4096 and 16384.
#[test]
fn the_idefics2_connector_loads_at_its_own_widths() {
    use crate::vision::idefics2::{Idefics2Connector, Idefics2PerceiverHeads};
    let _guard = mlx_test_guard();
    let args = tiny::tiny_llama_args();
    let text = i32::try_from(args.hidden_size).unwrap();
    let inner = i32::try_from(args.intermediate_size).unwrap();
    let vision = text / 2;
    let heads = Idefics2PerceiverHeads {
        n_heads: 2,
        head_dim: 4,
        n_kv_heads: 1,
    };
    let build = |projection_input: i32| {
        let mut weights = WeightMap::new();
        let mut put = |name: &str, shape: &[i32]| {
            weights.insert(format!("connector.{name}"), zeros(shape));
        };
        put(
            "modality_projection.gate_proj.weight",
            &[inner, projection_input],
        );
        put(
            "modality_projection.up_proj.weight",
            &[inner, projection_input],
        );
        put("modality_projection.down_proj.weight", &[text, inner]);
        put("perceiver_resampler.latents", &[3, text]);
        put("perceiver_resampler.norm.weight", &[text]);
        let layer = "perceiver_resampler.layers.0";
        for norm in [
            "input_latents_norm",
            "input_context_norm",
            "post_attention_layernorm",
        ] {
            put(&format!("{layer}.{norm}.weight"), &[text]);
        }
        for (leaf, shape) in [
            ("self_attn.q_proj", [8, text]),
            ("self_attn.k_proj", [4, text]),
            ("self_attn.v_proj", [4, text]),
            ("self_attn.o_proj", [text, 8]),
            ("mlp.gate_proj", [4 * text, text]),
            ("mlp.up_proj", [4 * text, text]),
            ("mlp.down_proj", [text, 4 * text]),
        ] {
            put(&format!("{layer}.{leaf}.weight"), &shape);
        }
        let vision_hidden = usize::try_from(vision).unwrap();
        Idefics2Connector::from_weights(&weights, "connector", &args, vision_hidden, heads, 1e-5)
    };
    let connector = build(vision).expect("the released layout loads");
    let features = zeros(&[1, 5, vision]);
    assert_eq!(
        mlxcel_core::array_shape(&connector.forward(&features)),
        [1, 3, text]
    );
    let err = build(text).err().expect("not the vision width");
    assert!(
        err.contains("connector.modality_projection.gate_proj.weight"),
        "{err}"
    );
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
