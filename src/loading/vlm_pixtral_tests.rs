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

use super::{
    PixtralBackboneRoute, apply_mistral_attention_head_override, build_mistral_text_config,
    pixtral_backbone_route, remap_transformers_five_prefixes,
};
use crate::models::config::inherit_quantization_if_missing;
use mlxcel_core::dtype;
use mlxcel_core::weights::WeightMap;
use serde_json::json;

fn mistral_weight_map() -> WeightMap {
    let mut weights = WeightMap::new();
    weights.insert(
        "model.norm.weight".to_string(),
        mlxcel_core::ones(&[5120], dtype::FLOAT32),
    );
    weights.insert(
        "model.layers.0.mlp.gate_proj.weight".to_string(),
        mlxcel_core::ones(&[14336, 5120], dtype::FLOAT32),
    );
    weights.insert(
        "model.layers.31.self_attn.q_proj.weight".to_string(),
        mlxcel_core::ones(&[4096, 5120], dtype::FLOAT32),
    );
    weights.insert(
        "model.layers.0.self_attn.q_proj.weight".to_string(),
        mlxcel_core::ones(&[4096, 5120], dtype::FLOAT32),
    );
    weights
}

#[test]
fn apply_mistral_attention_head_override_uses_q_proj_shape() {
    let mut text_config = json!({
        "hidden_size": 5120,
        "head_dim": 128,
        "num_attention_heads": 40
    });

    apply_mistral_attention_head_override(&mut text_config, &mistral_weight_map());

    assert_eq!(text_config["num_attention_heads"], 32);
}

#[test]
fn build_mistral_text_config_infers_and_inherits_quantization() {
    let text_config = build_mistral_text_config(
        &json!({
            "text_config": {
                "head_dim": 128
            },
            "quantization": {
                "group_size": 128,
                "bits": 8
            }
        }),
        &mistral_weight_map(),
    )
    .unwrap();

    assert_eq!(text_config["hidden_size"], 5120);
    assert_eq!(text_config["num_hidden_layers"], 32);
    assert_eq!(text_config["intermediate_size"], 14336);
    assert_eq!(text_config["num_attention_heads"], 32);
    assert_eq!(text_config["quantization"]["group_size"], 128);
    assert_eq!(text_config["quantization"]["bits"], 8);
}

#[test]
fn build_mistral_text_config_preserves_existing_quantization() {
    let text_config = build_mistral_text_config(
        &json!({
            "text_config": {
                "head_dim": 128,
                "quantization": {
                    "group_size": 64,
                    "bits": 4
                }
            },
            "quantization": {
                "group_size": 128,
                "bits": 8
            }
        }),
        &mistral_weight_map(),
    )
    .unwrap();

    assert_eq!(text_config["quantization"]["group_size"], 64);
    assert_eq!(text_config["quantization"]["bits"], 4);
}

#[test]
fn inherit_quantization_if_missing_rejects_non_object_configs() {
    let mut text_config = json!(true);
    let full_config = json!({
        "quantization": {"group_size": 128, "bits": 8}
    });

    let err = inherit_quantization_if_missing(&mut text_config, &full_config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("Pixtral/Mistral3 text_config"));
}

fn map_with(keys: &[&str]) -> WeightMap {
    let mut weights = WeightMap::new();
    for key in keys {
        weights.insert(
            (*key).to_string(),
            mlxcel_core::zeros(&[2, 2], dtype::FLOAT16),
        );
    }
    weights
}

/// `mistralai/Mistral-Medium-3.5-128B` nests the language tower one level
/// deeper than the earlier exports. The three prefixes move and `lm_head` does
/// not, and nothing else is touched.
#[test]
fn hf_layout_keys_remap_for_mistral3() {
    let mut weights = map_with(&[
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight_scale_inv",
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "model.vision_tower.transformer.layers.0.attention.q_proj.weight",
        "model.multi_modal_projector.patch_merger.merging_layer.weight",
        "lm_head.weight",
    ]);
    remap_transformers_five_prefixes(&mut weights);

    assert!(weights.contains_key("model.layers.0.self_attn.q_proj.weight"));
    assert!(weights.contains_key("model.layers.0.self_attn.q_proj.weight_scale_inv"));
    assert!(weights.contains_key("model.embed_tokens.weight"));
    assert!(weights.contains_key("model.norm.weight"));
    assert!(weights.contains_key("vision_tower.transformer.layers.0.attention.q_proj.weight"));
    assert!(weights.contains_key("multi_modal_projector.patch_merger.merging_layer.weight"));
    // `lm_head` is not under any remapped prefix.
    assert!(weights.contains_key("lm_head.weight"));
    assert!(
        !weights
            .keys()
            .any(|k| k.starts_with("model.language_model."))
    );
    assert_eq!(weights.len(), 7, "every key was renamed, none dropped");
}

/// The earlier exports put the language tower at `language_model.`, which
/// `strip_language_model_prefix` handles. This remap must not touch them, or
/// every existing Mistral 3 checkpoint loses its keys.
#[test]
fn remap_leaves_the_older_language_model_layout_alone() {
    let mut weights = map_with(&[
        "language_model.model.layers.0.self_attn.q_proj.weight",
        "language_model.model.norm.weight",
        "vision_tower.transformer.layers.0.attention.q_proj.weight",
        "multi_modal_projector.merging_layer.weight",
        "model.layers.0.self_attn.q_proj.weight",
    ]);
    let before: Vec<String> = {
        let mut keys: Vec<String> = weights.keys().cloned().collect();
        keys.sort();
        keys
    };
    remap_transformers_five_prefixes(&mut weights);
    let after: Vec<String> = {
        let mut keys: Vec<String> = weights.keys().cloned().collect();
        keys.sort();
        keys
    };
    assert_eq!(before, after, "a non-transformers-5 map must be untouched");
}

/// The text-only route (`Ministral3Model::load_from_text_config`) parses
/// `text_config` on its own, while the checkpoint declares
/// `quantization_config` on the wrapper beside it, as both
/// `mistralai/Mistral-Medium-3.5-128B` and `mistralai/Ministral-3-3B-Instruct-2512`
/// do. The declaration must be read from the wrapper; checking `text_config`
/// alone never sees it.
#[test]
fn text_config_gets_the_mxfp8_block_from_the_wrapper_declaration() {
    let wrapper = json!({
        "model_type": "mistral3",
        "quantization_config": {
            "activation_scheme": "static",
            "dequantize": false,
            "modules_to_not_convert": ["model.vision_tower", "model.multi_modal_projector", "lm_head"],
            "quant_method": "fp8",
            "weight_block_size": null
        },
        "text_config": {"model_type": "ministral3", "hidden_size": 12288}
    });
    let mut text_config = wrapper["text_config"].clone();
    // The nested config carries no declaration of its own.
    assert!(
        !crate::models::merge_per_tensor_fp8_quantization(&mut text_config.clone()).expect("merge")
    );
    assert!(
        crate::models::merge_per_tensor_fp8_quantization_into(&wrapper, &mut text_config)
            .expect("merge")
    );
    assert_eq!(
        text_config["quantization"],
        json!({"group_size": 32, "bits": 8, "mode": "mxfp8"})
    );

    // An explicit block on the text config still wins.
    let mut explicit = json!({"quantization": {"group_size": 64, "bits": 4}});
    assert!(
        !crate::models::merge_per_tensor_fp8_quantization_into(&wrapper, &mut explicit)
            .expect("merge")
    );
    assert_eq!(
        explicit["quantization"],
        json!({"group_size": 64, "bits": 4})
    );

    // A block FP8 wrapper is the other route's input.
    let mut block_wrapper = wrapper.clone();
    block_wrapper["quantization_config"]["weight_block_size"] = json!([128, 128]);
    let mut untouched = wrapper["text_config"].clone();
    assert!(
        !crate::models::merge_per_tensor_fp8_quantization_into(&block_wrapper, &mut untouched)
            .expect("merge")
    );
    assert!(untouched.get("quantization").is_none());
}

/// The VLM route merges into the wrapper and `build_mistral_text_config`
/// inherits the block, so the Llama backbone reads the planes as `mxfp8`.
#[test]
fn vlm_text_config_inherits_the_merged_mxfp8_block() {
    let mut wrapper = json!({
        "model_type": "mistral3",
        "quantization_config": {"quant_method": "fp8", "weight_block_size": null},
        "text_config": {"model_type": "ministral3", "head_dim": 128}
    });
    assert!(crate::models::merge_per_tensor_fp8_quantization(&mut wrapper).expect("merge"));
    let text_config = build_mistral_text_config(&wrapper, &mistral_weight_map()).unwrap();
    assert_eq!(
        text_config["quantization"],
        json!({"group_size": 32, "bits": 8, "mode": "mxfp8"})
    );
}

/// The VLM route builds `Ministral3Model` for a `ministral3` text decoder
/// (issue #4358), so the backbone resolves the YaRN frequencies and the Llama 4
/// attention scale the checkpoint declares. The old route sent it to
/// `Llama3Model`, which drops `rope_parameters`, `sliding_window` and
/// `layer_types`.
#[test]
fn the_mistral3_text_config_resolves_yarn_through_the_ministral3_backbone() {
    // `text_config` of `mistralai/Mistral-Medium-3.5-128B` as published: the
    // transformers-5 `rope_parameters` block.
    let text_config = json!({
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 12288,
        "intermediate_size": 28672,
        "max_position_embeddings": 262_144,
        "model_type": "ministral3",
        "num_attention_heads": 96,
        "num_hidden_layers": 88,
        "num_key_value_heads": 8,
        "pad_token_id": 11,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {
            "beta_fast": 4.0,
            "beta_slow": 1.0,
            "factor": 64.0,
            "llama_4_scaling_beta": 0,
            "mscale": 1.0,
            "mscale_all_dim": 0.0,
            "original_max_position_embeddings": 4096,
            "rope_theta": 1_000_000.0,
            "rope_type": "yarn",
            "type": "yarn"
        },
        "sliding_window": null,
        "tie_word_embeddings": false,
        "vocab_size": 131_072
    });
    let full = json!({
        "model_type": "mistral3",
        "text_config": text_config,
        "vision_config": {}
    });
    assert_eq!(
        pixtral_backbone_route(&full),
        PixtralBackboneRoute::Ministral3,
        "a ministral3 text decoder must not route to the Llama backbone"
    );

    let args: crate::models::ministral3::ModelArgs =
        serde_json::from_value(full["text_config"].clone())
            .expect("the text_config parses as the Ministral 3 backbone");
    let params = args
        .rope_parameters
        .as_ref()
        .expect("the checkpoint declares rope_parameters");
    assert_eq!(params.rope_theta, 1_000_000.0);
    assert_eq!(params.factor, Some(64.0));
    assert_eq!(params.original_max_position_embeddings, 4096);
    assert_eq!(params.llama_4_scaling_beta, 0.0);
    match args.rope_scaling_kind() {
        Ok(crate::models::rope_utils::RopeScalingKind::Yarn { mscale, .. }) => {
            // The frequency table is what a factor-64 extension needs; a plain
            // `base^(2i/d)` table at this context length is the failure this
            // check exists to catch. The magnitude multiplier must also be a
            // usable number rather than a NaN from a malformed block.
            assert!(
                mscale.is_finite() && mscale > 0.0,
                "YaRN must resolve a finite positive magnitude multiplier, got {mscale}"
            );
        }
        Ok(_) => panic!("the factor-64 block must resolve as YaRN, not Default"),
        Err(e) => panic!("rope_scaling_kind failed: {e}"),
    }
}

#[test]
fn plain_llama_and_mistral_backbones_still_route_to_llama() {
    let pixtral = json!({
        "model_type": "mistral3",
        "text_config": { "model_type": "llama" }
    });
    let mistral_small = json!({
        "model_type": "mistral3",
        "text_config": { "model_type": "mistral" }
    });
    assert_eq!(
        pixtral_backbone_route(&pixtral),
        PixtralBackboneRoute::Llama
    );
    assert_eq!(
        pixtral_backbone_route(&mistral_small),
        PixtralBackboneRoute::Llama
    );
}

#[test]
fn mistral4_backbone_still_routes_to_mistral4() {
    let config = json!({
        "model_type": "mistral3",
        "text_config": { "model_type": "mistral4" }
    });
    assert_eq!(
        pixtral_backbone_route(&config),
        PixtralBackboneRoute::Mistral4
    );
}

// ---------------------------------------------------------------------------
// Synthetic `mistral3` + `ministral3` wrapper: the vision route and the
// text-only route must build the same decoder and agree past the Llama 4
// attention-scale threshold (issue #4358, defect 2).
// ---------------------------------------------------------------------------

mod synth {
    use super::super::build_pixtral_family_context;
    use crate::LoadedModel;
    use crate::lora::test_support::{
        OwnedTensor, ones_vector, temp_dir, tensor_from_values, write_tiny_tokenizer,
    };
    use mlxcel_core::cache::{LayerState, LayerStateForward};
    use mlxcel_core::generate::LanguageModel;
    use serde_json::json;
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

    const H: usize = 8;
    const FFN: usize = 16;
    const VOCAB: usize = 32;
    const HEADS: usize = 2;
    const KV_HEADS: usize = 1;
    const HEAD_DIM: usize = 4;
    /// Threshold the Llama 4 attention scale counts from, kept tiny so the
    /// test crosses it at position 2.
    const THRESHOLD: usize = 2;

    fn filled(rows: usize, cols: usize, value: f32) -> OwnedTensor {
        tensor_from_values(rows, cols, &vec![value; rows * cols])
    }

    fn weights() -> HashMap<String, OwnedTensor> {
        let q_out = HEADS * HEAD_DIM;
        let kv_out = KV_HEADS * HEAD_DIM;
        let mut t: HashMap<String, OwnedTensor> = HashMap::new();
        t.insert("model.embed_tokens.weight".into(), filled(VOCAB, H, 0.01));
        t.insert("lm_head.weight".into(), filled(VOCAB, H, 0.5));
        for (name, shape) in [
            ("self_attn.q_proj", (q_out, H)),
            ("self_attn.k_proj", (kv_out, H)),
            ("self_attn.v_proj", (kv_out, H)),
            ("self_attn.o_proj", (H, q_out)),
            ("mlp.gate_proj", (FFN, H)),
            ("mlp.up_proj", (FFN, H)),
            ("mlp.down_proj", (H, FFN)),
        ] {
            t.insert(
                format!("model.layers.0.{name}.weight"),
                filled(shape.0, shape.1, 0.1),
            );
        }
        t.insert(
            "model.layers.0.input_layernorm.weight".into(),
            ones_vector(H),
        );
        t.insert(
            "model.layers.0.post_attention_layernorm.weight".into(),
            ones_vector(H),
        );
        t.insert("model.norm.weight".into(), ones_vector(H));
        t
    }

    fn write_checkpoint(dir: &Path, language_model_only: bool) {
        std::fs::create_dir_all(dir).expect("create model dir");
        let mut config = json!({
            "model_type": "mistral3",
            "architectures": ["Mistral3ForConditionalGeneration"],
            "tie_word_embeddings": false,
            "vision_config": {
                "hidden_size": 8,
                "num_hidden_layers": 0,
                "num_attention_heads": 1,
                "head_dim": 8,
                "image_size": 8,
                "patch_size": 4,
                "rope_theta": 10000.0,
                "rms_norm_eps": 1e-5
            },
            "text_config": {
                "model_type": "ministral3",
                "hidden_size": H,
                "num_hidden_layers": 1,
                "intermediate_size": FFN,
                "num_attention_heads": HEADS,
                "num_key_value_heads": KV_HEADS,
                "head_dim": HEAD_DIM,
                "rms_norm_eps": 1e-5,
                "vocab_size": VOCAB,
                "max_position_embeddings": 128,
                "rope_parameters": {
                    "rope_theta": 10000.0,
                    "llama_4_scaling_beta": 0.1,
                    "original_max_position_embeddings": THRESHOLD
                }
            }
        });
        if language_model_only {
            config["language_model_only"] = json!(true);
        }
        std::fs::write(dir.join("config.json"), config.to_string()).expect("write config");
        write_tiny_tokenizer(dir);
        // Wrapper checkpoints store the decoder under `language_model.`.
        let tensors: HashMap<String, OwnedTensor> = weights()
            .into_iter()
            .map(|(k, v)| (format!("language_model.{k}"), v))
            .collect();
        safetensors::serialize_to_file(&tensors, None, &dir.join("model.safetensors"))
            .expect("write safetensors");
    }

    fn make_variant_dir(language_model_only: bool) -> PathBuf {
        let suffix = if language_model_only {
            "text"
        } else {
            "vision"
        };
        let dir = temp_dir(&format!("ministral3_synth_{suffix}"));
        write_checkpoint(&dir, language_model_only);
        dir
    }

    fn ministral3_model(loaded: &LoadedModel) -> &crate::models::ministral3::Ministral3Wrapper {
        match loaded {
            LoadedModel::Ministral3(model) => model,
            _ => panic!("both routes must build the Ministral 3 decoder"),
        }
    }

    /// Logits of the final position of `ids` in one pass.
    fn prefill_last(model: &crate::models::ministral3::Ministral3Wrapper, ids: &[i32]) -> Vec<f32> {
        let input = mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32]);
        let logits = LanguageModel::forward(model, &input, &mut [], None);
        mlxcel_core::eval(&logits);
        let shape = mlxcel_core::array_shape(&logits);
        let vocab = shape[2] as usize;
        let flat = mlxcel_core::utils::array_to_vec_f32(&logits);
        flat[flat.len() - vocab..].to_vec()
    }

    fn fresh_state(model: &crate::models::ministral3::Ministral3Wrapper) -> Vec<LayerState> {
        LanguageModel::make_layer_state(model).expect("layer state")
    }

    /// Runs one `forward_layer_state` request over a single row, returning the
    /// projected logits.
    fn layer_state_run(
        model: &crate::models::ministral3::Ministral3Wrapper,
        state: &mut [LayerState],
        ids: &[i32],
        last_pos: Option<usize>,
    ) -> Vec<f32> {
        let input = mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32]);
        let request = LayerStateForward::tokens(&input).with_last_pos(last_pos);
        let out = LanguageModel::forward_layer_state(model, &request, &mut [state])
            .expect("layer-state forward");
        mlxcel_core::eval(&out);
        mlxcel_core::utils::array_to_vec_f32(&out)
    }

    fn assert_close(left: &[f32], right: &[f32], what: &str) {
        assert_eq!(left.len(), right.len(), "{what}: length");
        let max = left
            .iter()
            .zip(right)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max <= 1e-4, "{what}: max abs diff {max}");
    }

    #[test]
    fn vision_and_text_routes_agree_across_routes_and_shapes_past_the_threshold() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();

        let vision_dir = make_variant_dir(false);
        let text_dir = make_variant_dir(true);

        // Text-only route: no vision tower, decoder from the text_config.
        let (text_loaded, _tok) = crate::load_model(&text_dir).expect("text-only route loads");
        let text_model = ministral3_model(&text_loaded);

        // Vision route's decoder: the same wrapper config with vision_config
        // still attached. `build_pixtral_family_context` builds the text
        // decoder without touching the ViT weights.
        let context = build_pixtral_family_context(&vision_dir).expect("vision context");
        let vision_model = ministral3_model(&context.text_model);

        let ids: Vec<i32> = (1..=8).collect();
        let split = 4;

        // 1. single-pass prefill
        let text_prefill = prefill_last(text_model, &ids);
        let vision_prefill = prefill_last(vision_model, &ids);
        assert_close(&text_prefill, &vision_prefill, "single-pass prefill");

        // 2. chunked prefill: two calls over the caller-owned state.
        let chunked = |model: &crate::models::ministral3::Ministral3Wrapper| {
            let mut state = fresh_state(model);
            let _ = layer_state_run(model, &mut state, &ids[..split], None);
            layer_state_run(
                model,
                &mut state,
                &ids[split..],
                Some(ids.len() - split - 1),
            )
        };
        assert_close(
            &chunked(text_model),
            &chunked(vision_model),
            "chunked prefill",
        );
        assert_close(
            &chunked(text_model),
            &text_prefill,
            "chunked vs single-pass",
        );

        // 3. single decode: prefill the prefix, then decode one token.
        let decode = |model: &crate::models::ministral3::Ministral3Wrapper| {
            let mut state = fresh_state(model);
            let _ = layer_state_run(model, &mut state, &ids[..ids.len() - 1], None);
            layer_state_run(model, &mut state, &ids[ids.len() - 1..], Some(0))
        };
        assert_close(&decode(text_model), &decode(vision_model), "single decode");

        // 4. batched decode with rows on both sides of the threshold.
        let batch = |model: &crate::models::ministral3::Ministral3Wrapper| {
            let mut rows: Vec<Vec<LayerState>> = (0..2).map(|_| fresh_state(model)).collect();
            let (row0, row1) = rows.split_at_mut(1);
            // Row 0 stops below the threshold (offset 1), row 1 past it (offset 4).
            let _ = layer_state_run(model, &mut row0[0], &ids[..1], None);
            let _ = layer_state_run(model, &mut row1[0], &ids[..4], None);
            let dec = mlxcel_core::from_slice_i32(&[9, 10], &[2, 1]);
            let request = LayerStateForward::tokens(&dec);
            let out = LanguageModel::forward_layer_state(
                model,
                &request,
                &mut [row0[0].as_mut_slice(), row1[0].as_mut_slice()],
            )
            .expect("batched decode");
            mlxcel_core::eval(&out);
            mlxcel_core::utils::array_to_vec_f32(&out)
        };
        let text_batch = batch(text_model);
        let vision_batch = batch(vision_model);
        assert_close(&text_batch, &vision_batch, "batched decode");
        assert_eq!(text_batch.len(), 2 * VOCAB, "two rows of logits");
    }
}
