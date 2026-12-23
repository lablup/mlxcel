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

//! Stable Gemma3n graph argument schema shared by prefill and decode.

use super::builder::{Builder, Ty, Val};
use super::gemma3n::Gemma3nConfig;
use super::gemma3n_emit_ops::LayerWeights;

pub(super) struct Decl {
    pub ty: Ty,
    pub loc: String,
}

pub(super) struct Weights {
    pub embed: Val,
    pub token_ple: Val,
    pub ple_projection: Val,
    pub ple_projection_norm: Val,
    pub final_norm: Val,
    pub initial_projections: Vec<Val>,
    pub unembed_projections: Vec<Val>,
    pub layers: Vec<LayerWeights>,
}

pub(super) enum Input {
    Tokens(Val),
    Prepared { embeddings: Val, dense_ple: Val },
}

pub(super) struct Args {
    pub weights: Weights,
    pub input: Input,
    pub positions: Val,
    pub real_len: Val,
    pub attention_bias: Option<Val>,
}

pub(super) fn take(
    decls: &mut Vec<Decl>,
    index: &mut usize,
    ty: Ty,
    loc: impl Into<String>,
) -> Val {
    let value = Builder::arg(*index, ty.clone());
    decls.push(Decl {
        ty,
        loc: loc.into(),
    });
    *index += 1;
    value
}

pub(super) fn build_schema(
    c: &Gemma3nConfig,
    prepared: bool,
    rows: usize,
    scalar_inputs: bool,
    vector_real_len: bool,
) -> (Vec<Decl>, Args) {
    let mut decls = Vec::new();
    let mut index = 0;
    let root = "model.language_model";
    let h = c.hidden;
    let ple_width = c.n_layers * c.hidden_per_layer_input;
    let projection =
        |decls: &mut Vec<Decl>, index: &mut usize, out: usize, in_: usize, name: String| {
            take(decls, index, Ty::f32(vec![out, in_]), name)
        };
    let embed = projection(
        &mut decls,
        &mut index,
        c.vocab,
        h,
        format!("{root}.embed_tokens.weight"),
    );
    let token_ple = projection(
        &mut decls,
        &mut index,
        c.per_layer_vocab,
        ple_width,
        format!("{root}.embed_tokens_per_layer.weight"),
    );
    let ple_projection = projection(
        &mut decls,
        &mut index,
        ple_width,
        h,
        format!("{root}.per_layer_model_projection.weight"),
    );
    let ple_projection_norm = take(
        &mut decls,
        &mut index,
        Ty::f32(vec![c.hidden_per_layer_input]),
        format!("{root}.per_layer_projection_norm.weight"),
    );
    let final_norm = take(
        &mut decls,
        &mut index,
        Ty::f32(vec![h]),
        format!("{root}.norm.weight"),
    );
    let initial_projections = (0..c.altup_num_inputs - 1)
        .map(|plane| {
            projection(
                &mut decls,
                &mut index,
                h,
                h,
                format!("{root}.altup_projections.{plane}.weight"),
            )
        })
        .collect();
    let unembed_projections = (0..c.altup_num_inputs - 1)
        .map(|plane| {
            projection(
                &mut decls,
                &mut index,
                h,
                h,
                format!("{root}.altup_unembed_projections.{plane}.weight"),
            )
        })
        .collect();
    let mut layers = Vec::with_capacity(c.n_layers);
    for layer in 0..c.n_layers {
        let p = format!("{root}.layers.{layer}");
        let concrete = layer < c.kv_cache_layers();
        layers.push(LayerWeights {
            correct_scale: take(
                &mut decls,
                &mut index,
                Ty::f32(vec![h]),
                format!("{p}.altup.correct_output_scale"),
            ),
            correction: take(
                &mut decls,
                &mut index,
                Ty::f32(vec![c.altup_num_inputs, c.altup_num_inputs]),
                format!("{p}.altup.correction_coefs.weight"),
            ),
            router: projection(
                &mut decls,
                &mut index,
                c.altup_num_inputs,
                h,
                format!("{p}.altup.modality_router.weight"),
            ),
            router_norm: take(
                &mut decls,
                &mut index,
                Ty::f32(vec![h]),
                format!("{p}.altup.router_norm.weight"),
            ),
            prediction: take(
                &mut decls,
                &mut index,
                Ty::f32(vec![
                    c.altup_num_inputs * c.altup_num_inputs,
                    c.altup_num_inputs,
                ]),
                format!("{p}.altup.prediction_coefs.weight"),
            ),
            laurel_left: projection(
                &mut decls,
                &mut index,
                c.laurel_rank,
                h,
                format!("{p}.laurel.linear_left.weight"),
            ),
            laurel_right: projection(
                &mut decls,
                &mut index,
                h,
                c.laurel_rank,
                format!("{p}.laurel.linear_right.weight"),
            ),
            laurel_norm: take(
                &mut decls,
                &mut index,
                Ty::f32(vec![h]),
                format!("{p}.laurel.post_laurel_norm.weight"),
            ),
            input_norm: norm(
                &mut decls,
                &mut index,
                h,
                format!("{p}.input_layernorm.weight"),
            ),
            post_attn_norm: norm(
                &mut decls,
                &mut index,
                h,
                format!("{p}.post_attention_layernorm.weight"),
            ),
            pre_ff_norm: norm(
                &mut decls,
                &mut index,
                h,
                format!("{p}.pre_feedforward_layernorm.weight"),
            ),
            post_ff_norm: norm(
                &mut decls,
                &mut index,
                h,
                format!("{p}.post_feedforward_layernorm.weight"),
            ),
            wq: projection(
                &mut decls,
                &mut index,
                c.n_q * c.head_dim,
                h,
                format!("{p}.self_attn.q_proj.weight"),
            ),
            wk: concrete.then(|| {
                projection(
                    &mut decls,
                    &mut index,
                    c.n_kv * c.head_dim,
                    h,
                    format!("{p}.self_attn.k_proj.weight"),
                )
            }),
            wv: concrete.then(|| {
                projection(
                    &mut decls,
                    &mut index,
                    c.n_kv * c.head_dim,
                    h,
                    format!("{p}.self_attn.v_proj.weight"),
                )
            }),
            wo: projection(
                &mut decls,
                &mut index,
                h,
                c.n_q * c.head_dim,
                format!("{p}.self_attn.o_proj.weight"),
            ),
            q_norm: norm(
                &mut decls,
                &mut index,
                c.head_dim,
                format!("{p}.self_attn.q_norm.weight"),
            ),
            k_norm: concrete.then(|| {
                norm(
                    &mut decls,
                    &mut index,
                    c.head_dim,
                    format!("{p}.self_attn.k_norm.weight"),
                )
            }),
            gate: projection(
                &mut decls,
                &mut index,
                c.intermediate[layer],
                h,
                format!("{p}.mlp.gate_proj.weight"),
            ),
            up: projection(
                &mut decls,
                &mut index,
                c.intermediate[layer],
                h,
                format!("{p}.mlp.up_proj.weight"),
            ),
            down: projection(
                &mut decls,
                &mut index,
                h,
                c.intermediate[layer],
                format!("{p}.mlp.down_proj.weight"),
            ),
            ple_gate: projection(
                &mut decls,
                &mut index,
                c.hidden_per_layer_input,
                h,
                format!("{p}.per_layer_input_gate.weight"),
            ),
            ple_projection: projection(
                &mut decls,
                &mut index,
                h,
                c.hidden_per_layer_input,
                format!("{p}.per_layer_projection.weight"),
            ),
            ple_norm: norm(
                &mut decls,
                &mut index,
                h,
                format!("{p}.post_per_layer_input_norm.weight"),
            ),
        });
    }
    let input = if prepared {
        Input::Prepared {
            embeddings: take(&mut decls, &mut index, Ty::f32(vec![rows, h]), "embeddings"),
            dense_ple: take(
                &mut decls,
                &mut index,
                Ty::f32(vec![rows, c.n_layers, c.hidden_per_layer_input]),
                "dense_ple",
            ),
        }
    } else {
        Input::Tokens(take(
            &mut decls,
            &mut index,
            if scalar_inputs {
                Ty::scalar("i32")
            } else {
                Ty::new(vec![rows], "i32")
            },
            "tokens",
        ))
    };
    let positions = take(
        &mut decls,
        &mut index,
        if scalar_inputs {
            Ty::scalar("i32")
        } else {
            Ty::new(vec![rows], "i32")
        },
        "positions",
    );
    let real_len = take(
        &mut decls,
        &mut index,
        if vector_real_len {
            Ty::new(vec![rows], "i32")
        } else {
            Ty::scalar("i32")
        },
        "real_len",
    );
    let attention_bias = prepared.then(|| {
        take(
            &mut decls,
            &mut index,
            Ty::f32(vec![rows, rows]),
            "attention_bias",
        )
    });
    (
        decls,
        Args {
            weights: Weights {
                embed,
                token_ple,
                ple_projection,
                ple_projection_norm,
                final_norm,
                initial_projections,
                unembed_projections,
                layers,
            },
            input,
            positions,
            real_len,
            attention_bias,
        },
    )
}

/// The checkpoint shape of every weight the loader reads for `c`, from the
/// graph's argument declarations: the Gemma3n source of
/// [`graph_weight_shapes`](super::model::graph_weight_shapes) (issue #4272).
pub(crate) fn gemma3n_graph_weight_shapes(
    c: &Gemma3nConfig,
) -> Result<Vec<(crate::weights::WeightSpec, Vec<usize>)>, String> {
    let (decls, _) = build_schema(c, false, 1, false, false);
    super::model::pair_weight_shapes(
        super::gemma3n_weights::gemma3n_weight_specs(c)
            .into_iter()
            .map(Into::into)
            .collect(),
        decls.into_iter().map(|decl| decl.ty.shape).collect(),
    )
}

fn norm(decls: &mut Vec<Decl>, index: &mut usize, width: usize, name: String) -> Val {
    take(decls, index, Ty::f32(vec![width]), name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emitter::{Gemma3nWeightSpec, gemma3n_weight_specs};
    #[cfg(xla_iree_cuda_ptx)]
    use crate::emitter::{Precision, emit_gemma3n_prefill_with_qmv};

    fn config() -> Gemma3nConfig {
        Gemma3nConfig::from_json_str(
            &serde_json::json!({
                "model_type": "gemma3n_text",
                "hidden_size": 128,
                "intermediate_size": [192, 192, 192, 192],
                "max_position_embeddings": 4096,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "rms_norm_eps": 1e-6,
                "vocab_size": 128,
                "vocab_size_per_layer_input": 128,
                "hidden_size_per_layer_input": 64,
                "layer_types": [
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                    "full_attention"
                ],
                "activation_sparsity_pattern": [0.5, 0.0, 0.0, 0.0],
                "sliding_window": 2,
                "rope_theta": 1000000.0,
                "rope_local_base_freq": 10000.0,
                "final_logit_softcapping": 30.0,
                "num_kv_shared_layers": 2,
                "altup_num_inputs": 4,
                "altup_active_idx": 0,
                "altup_coef_clip": 120.0,
                "altup_correct_scale": true,
                "laurel_rank": 64,
                "tie_word_embeddings": true,
                "quantization": {"bits": 4, "group_size": 64}
            })
            .to_string(),
        )
        .unwrap()
        .with_context_capacity(4)
        .unwrap()
    }

    #[test]
    fn native_qmv_keeps_one_f32_carrier_argument_per_loader_weight() {
        let config = config();
        let loader_specs = gemma3n_weight_specs(&config);
        let (declarations, _) = build_schema(&config, false, 4, false, false);
        let graph_weights = &declarations[..loader_specs.len()];

        assert_eq!(graph_weights.len(), loader_specs.len());
        for (declaration, spec) in graph_weights.iter().zip(&loader_specs) {
            assert_eq!(declaration.loc, spec.name());
            assert_eq!(declaration.ty.elt, "f32");
            if matches!(spec, Gemma3nWeightSpec::Projection(_)) {
                assert_eq!(declaration.ty.shape.len(), 2);
            }
        }

        #[cfg(xla_iree_cuda_ptx)]
        {
            let graph = emit_gemma3n_prefill_with_qmv(&config, false, Precision::Bf16, true);
            assert_eq!(
                graph.matches("loc(\"model.language_model").count(),
                loader_specs.len()
            );
            assert!(!graph.contains(".scales\")"));
            assert!(!graph.contains(".biases\")"));
            assert!(graph.contains(
                "(i32, i32, i32, tensor<4x128xf32>, tensor<192x128xf32>) -> tensor<4x192xf32>"
            ));
        }
    }
}
