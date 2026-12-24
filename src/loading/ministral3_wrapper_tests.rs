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

//! A `mistral3` wrapper around a `ministral3` decoder must compute the same
//! logits on every load route (issue #4358): the text-only directory route, the
//! pre-loaded-weights route, and the backbone of the vision route.

use std::collections::HashMap;

use mlxcel_core::generate::LanguageModel;
use mlxcel_core::{MlxArray, UniquePtr};
use safetensors::tensor::{Dtype, TensorView};
use serde_json::{Value, json};

use super::build_pixtral_family_context;
use crate::LoadedModel;
use crate::loading::{load_model, load_model_with_adapter_specs};
use crate::lora::test_support::write_tiny_tokenizer;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::ministral3::{ModelArgs, wrapper_text_config};

const VOCAB: usize = 32;
const HIDDEN: usize = 8;
const IDS: [i32; 12] = [3, 7, 1, 12, 9, 30, 4, 22, 17, 5, 8, 26];
/// Positions 4 and 8 each start a new step of the query scale.
const ORIGINAL_CONTEXT: usize = 4;
const TOLERANCE: f32 = 2e-3;

fn wrapper_config() -> Value {
    json!({
        "architectures": ["Mistral3ForConditionalGeneration"],
        "model_type": "mistral3",
        "image_token_index": 10,
        "language_model_only": true,
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "ministral3",
            "hidden_size": HIDDEN,
            "num_hidden_layers": 2,
            "intermediate_size": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "rms_norm_eps": 1e-5,
            "vocab_size": VOCAB,
            "max_position_embeddings": 64,
            "rope_parameters": {
                "rope_theta": 10000.0,
                "llama_4_scaling_beta": 2.0,
                "original_max_position_embeddings": ORIGINAL_CONTEXT,
                "rope_type": "yarn",
                "type": "yarn",
                "factor": 4.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0
            }
        },
        "vision_config": {"model_type": "pixtral", "hidden_size": 8}
    })
}

/// A two-layer checkpoint under the `language_model.` prefix, whose head is
/// not its embedding.
fn write_checkpoint(config: &Value) -> tempfile::TempDir {
    let mut shapes: Vec<(String, Vec<usize>)> = vec![
        ("model.embed_tokens.weight".into(), vec![VOCAB, HIDDEN]),
        ("lm_head.weight".into(), vec![VOCAB, HIDDEN]),
        ("model.norm.weight".into(), vec![HIDDEN]),
    ];
    for layer in 0..2 {
        let p = format!("model.layers.{layer}");
        for (name, shape) in [
            ("self_attn.q_proj", vec![8, HIDDEN]),
            ("self_attn.k_proj", vec![4, HIDDEN]),
            ("self_attn.v_proj", vec![4, HIDDEN]),
            ("self_attn.o_proj", vec![HIDDEN, 8]),
            ("mlp.gate_proj", vec![16, HIDDEN]),
            ("mlp.up_proj", vec![16, HIDDEN]),
            ("mlp.down_proj", vec![HIDDEN, 16]),
            ("input_layernorm", vec![HIDDEN]),
            ("post_attention_layernorm", vec![HIDDEN]),
        ] {
            shapes.push((format!("{p}.{name}.weight"), shape));
        }
    }
    let buffers: Vec<(String, Vec<usize>, Vec<u8>)> = shapes
        .into_iter()
        .enumerate()
        .map(|(seed, (name, shape))| {
            let len: usize = shape.iter().product();
            let norm = shape.len() == 1;
            let bytes = (0..len)
                .flat_map(|i| {
                    let value = if norm {
                        1.0
                    } else {
                        (((i * 37 + seed * 17 + i * i) % 101) as f32 - 50.0) * 0.02
                    };
                    value.to_le_bytes()
                })
                .collect();
            (format!("language_model.{name}"), shape, bytes)
        })
        .collect();
    let views: HashMap<&str, TensorView<'_>> = buffers
        .iter()
        .map(|(name, shape, bytes)| {
            let view = TensorView::new(Dtype::F32, shape.clone(), bytes).expect("tensor view");
            (name.as_str(), view)
        })
        .collect();

    let dir = tempfile::tempdir().expect("checkpoint dir");
    std::fs::write(dir.path().join("config.json"), config.to_string()).expect("write config");
    safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
        .expect("write weights");
    write_tiny_tokenizer(dir.path());
    dir
}

fn ids(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

/// Logits as one row of `VOCAB` values per position.
fn rows(logits: &MlxArray) -> Vec<Vec<f32>> {
    let logits = mlxcel_core::astype(logits, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::utils::array_to_vec_f32(&logits)
        .chunks(VOCAB)
        .map(<[f32]>::to_vec)
        .collect()
}

fn full_logits(model: &LoadedModel) -> Vec<Vec<f32>> {
    let mut caches = model.make_caches();
    rows(&model.forward(&ids(&IDS), &mut caches, None))
}

fn max_gap(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn assert_rows_match(label: &str, reference: &[Vec<f32>], actual: &[Vec<f32>]) {
    assert_eq!(reference.len(), actual.len(), "{label}");
    let gaps: Vec<f32> = reference
        .iter()
        .zip(actual)
        .map(|(a, b)| max_gap(a, b))
        .collect();
    assert!(
        gaps.iter().all(|gap| *gap < TOLERANCE),
        "{label}: per-position gaps {gaps:?}"
    );
}

fn text_only(config: &Value) -> LoadedModel {
    let dir = write_checkpoint(config);
    let (model, _) = load_model(dir.path()).expect("text-only load");
    assert!(matches!(model, LoadedModel::Ministral3(_)));
    model
}

fn preloaded_weights(config: &Value) -> LoadedModel {
    let dir = write_checkpoint(config);
    let (model, _) =
        load_model_with_adapter_specs(dir.path(), &[], None).expect("pre-loaded weights load");
    assert!(matches!(model, LoadedModel::Ministral3(_)));
    model
}

fn vision_backbone(config: &Value) -> LoadedModel {
    let dir = write_checkpoint(config);
    let context = build_pixtral_family_context(dir.path()).expect("vision route load");
    assert!(matches!(context.text_model, LoadedModel::Llama(_)));
    context.text_model
}

fn with_text_tie(tie: bool) -> Value {
    let mut config = wrapper_config();
    config["text_config"]["tie_word_embeddings"] = json!(tie);
    config
}

/// The published Devstral layout: only the root says the head is untied.
#[test]
fn a_root_level_untied_head_is_used_by_the_text_only_load() {
    let _guard = mlx_test_guard();
    let stored_head = full_logits(&text_only(&with_text_tie(false)));
    let embedding_head = full_logits(&text_only(&with_text_tie(true)));
    assert!(
        max_gap(&stored_head[0], &embedding_head[0]) > 0.1,
        "the fixture's head must differ from its embedding"
    );
    let root_only = full_logits(&text_only(&wrapper_config()));
    assert_rows_match("root tie flag", &stored_head, &root_only);
}

#[test]
fn a_root_level_untied_head_is_used_by_the_preloaded_weights_load() {
    let _guard = mlx_test_guard();
    let stored_head = full_logits(&text_only(&with_text_tie(false)));
    let root_only = full_logits(&preloaded_weights(&wrapper_config()));
    assert_rows_match("root tie flag", &stored_head, &root_only);
}

/// Every way the vision route's backbone reaches a position must scale its
/// query as the text-only model does.
#[test]
fn the_vision_backbone_scales_queries_past_the_original_context() {
    let _guard = mlx_test_guard();
    let config = with_text_tie(false);
    let reference = full_logits(&text_only(&config));
    let model = vision_backbone(&config);

    let mut unscaled = config.clone();
    unscaled["text_config"]["rope_parameters"]["llama_4_scaling_beta"] = json!(0.0);
    let unscaled = full_logits(&text_only(&unscaled));
    assert!(max_gap(&reference[1], &unscaled[1]) < TOLERANCE);
    assert!(
        max_gap(&reference[9], &unscaled[9]) > 10.0 * TOLERANCE,
        "the fixture must react to the query scale"
    );

    assert_rows_match("single-pass prefill", &reference, &full_logits(&model));

    let mut caches = model.make_caches();
    let mut chunked = rows(&model.forward(&ids(&IDS[..5]), &mut caches, None));
    chunked.extend(rows(&model.forward(&ids(&IDS[5..]), &mut caches, None)));
    assert_rows_match("chunked prefill", &reference, &chunked);

    let mut caches = model.make_caches();
    let single: Vec<Vec<f32>> = IDS
        .iter()
        .flat_map(|id| rows(&model.forward(&ids(&[*id]), &mut caches, None)))
        .collect();
    assert_rows_match("single-token decode", &reference, &single);

    let embeddings = model.embed_tokens(&ids(&IDS)).expect("embeddings");
    let mut caches = model.make_caches();
    let embedded =
        rows(&model.forward_with_embeddings(&ids(&IDS), Some(&embeddings), &mut caches, None));
    assert_rows_match("embeddings prefill", &reference, &embedded);

    // Two rows of several tokens each, starting at different positions.
    let starts = [0_usize, 3];
    let len = 7;
    let mut caches: Vec<_> = starts
        .iter()
        .map(|&start| {
            let mut caches = model.make_caches();
            if start > 0 {
                let _ = model.forward(&ids(&IDS[..start]), &mut caches, None);
            }
            caches
        })
        .collect();
    let tokens: Vec<i32> = starts
        .iter()
        .flat_map(|&start| IDS[start..start + len].to_vec())
        .collect();
    let mut refs: Vec<&mut [_]> = caches.iter_mut().map(|c| c.as_mut_slice()).collect();
    let logits = model.forward_batched(
        &mlxcel_core::from_slice_i32(&tokens, &[starts.len() as i32, len as i32]),
        &mut refs,
        None,
    );
    let expected: Vec<Vec<f32>> = starts
        .iter()
        .flat_map(|&start| reference[start..start + len].to_vec())
        .collect();
    assert_rows_match("batched prefill", &expected, &rows(&logits));

    // Rows below, at and past the original context in one batch.
    let lengths = [2_usize, 4, 9];
    let mut caches: Vec<_> = lengths
        .iter()
        .map(|&len| {
            let mut caches = model.make_caches();
            let _ = model.forward(&ids(&IDS[..len]), &mut caches, None);
            caches
        })
        .collect();
    for step in 0..2 {
        let next: Vec<i32> = lengths.iter().map(|len| IDS[len + step]).collect();
        let mut refs: Vec<&mut [_]> = caches.iter_mut().map(|c| c.as_mut_slice()).collect();
        let logits = model.forward_batched(
            &mlxcel_core::from_slice_i32(&next, &[next.len() as i32, 1]),
            &mut refs,
            None,
        );
        let expected: Vec<Vec<f32>> = lengths
            .iter()
            .map(|len| reference[len + step].clone())
            .collect();
        assert_rows_match("batched decode", &expected, &rows(&logits));
    }
}

/// Below the original context the scale is 1 everywhere, and the output is the
/// one the backbone gives without a beta, bit for bit.
#[test]
fn a_scale_of_one_leaves_the_backbone_output_unchanged() {
    let _guard = mlx_test_guard();
    let mut scaled = with_text_tie(false);
    scaled["text_config"]["rope_parameters"]["original_max_position_embeddings"] = json!(IDS.len());
    let mut plain = scaled.clone();
    plain["text_config"]["rope_parameters"]
        .as_object_mut()
        .expect("rope block")
        .remove("llama_4_scaling_beta");
    let (scaled, plain) = (vision_backbone(&scaled), vision_backbone(&plain));
    assert_eq!(full_logits(&scaled), full_logits(&plain));

    let batched = |model: &LoadedModel| {
        let mut caches: Vec<_> = [2_usize, 6]
            .iter()
            .map(|&len| {
                let mut caches = model.make_caches();
                let _ = model.forward(&ids(&IDS[..len]), &mut caches, None);
                caches
            })
            .collect();
        let mut refs: Vec<&mut [_]> = caches.iter_mut().map(|c| c.as_mut_slice()).collect();
        let next = mlxcel_core::from_slice_i32(&[IDS[2], IDS[6]], &[2, 1]);
        rows(&model.forward_batched(&next, &mut refs, None))
    };
    assert_eq!(batched(&scaled), batched(&plain));
}

#[test]
fn a_beta_without_an_original_context_fails_the_vision_load() {
    let _guard = mlx_test_guard();
    let mut config = with_text_tie(false);
    config["text_config"]["rope_parameters"]
        .as_object_mut()
        .expect("rope block")
        .remove("original_max_position_embeddings");
    let dir = write_checkpoint(&config);
    let err = build_pixtral_family_context(dir.path())
        .err()
        .expect("the load must fail")
        .to_string();
    assert!(
        err.contains("llama_4_scaling_beta") && err.contains("original_max_position_embeddings"),
        "{err}"
    );
}

#[test]
fn wrapper_text_config_fills_only_missing_keys_from_the_root() {
    let args = |config: &Value| -> ModelArgs {
        serde_json::from_value(wrapper_text_config(config).expect("text config")).expect("args")
    };
    let root_only = args(&wrapper_config());
    assert!(!root_only.tie_word_embeddings);
    assert_eq!((root_only.group_size(), root_only.bits()), (64, 4));

    let mut config = wrapper_config();
    config["quantization"] = json!({"group_size": 32, "bits": 8});
    assert_eq!((args(&config).group_size(), args(&config).bits()), (32, 8));

    config["text_config"]["tie_word_embeddings"] = json!(true);
    config["text_config"]["quantization"] = json!({"group_size": 128, "bits": 4});
    assert!(args(&config).tie_word_embeddings);
    assert_eq!((args(&config).group_size(), args(&config).bits()), (128, 4));

    // Mistral 4 wrappers share the quantization half.
    config["text_config"] = json!({"model_type": "mistral4"});
    let mistral4 = crate::models::mistral4::wrapper_text_config(&config).expect("text config");
    assert_eq!(mistral4["quantization"]["group_size"], 32);
    assert!(mistral4.get("tie_word_embeddings").is_none());

    let mut neither = wrapper_config();
    neither["tie_word_embeddings"] = Value::Null;
    assert!(args(&neither).tie_word_embeddings);
}

/// The adapter route would read the planes' bytes as weights, without an error.
#[test]
fn a_per_tensor_fp8_wrapper_is_refused_on_the_preloaded_weights_load() {
    let _guard = mlx_test_guard();
    let mut config = wrapper_config();
    config["quantization_config"] = json!({"quant_method": "fp8", "weight_block_size": null});
    let dir = write_checkpoint(&config);
    let err = load_model_with_adapter_specs(dir.path(), &[], None)
        .err()
        .expect("the load must be refused")
        .to_string();
    assert!(err.contains("FP8") && err.contains("LoRA"), "{err}");
}
