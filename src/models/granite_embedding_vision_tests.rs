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

use serde_json::json;

use super::*;

/// The released `config.json`, trimmed to the fields the port reads.
fn released_config() -> Value {
    let layer_types: Vec<&str> = (0..22)
        .map(|i| {
            if i % 3 == 0 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    json!({
        "model_type": "modernvbertr2_granite_naflex_qformer",
        "additional_vocab_size": 40,
        "image_token_id": 262191,
        "downsample_rate": "2/4",
        "projector_pos_embed_grid_size": 32,
        "use_projector_pos_embed": true,
        "use_image_newline": true,
        "qformer_spatial_offset": null,
        "qformer_config": {
            "encoder_hidden_size": 1152, "hidden_act": "gelu", "hidden_size": 1152,
            "intermediate_size": 3072, "layer_norm_eps": 1e-12,
            "num_attention_heads": 18, "num_hidden_layers": 1
        },
        "text_config": {
            "classifier_activation": "silu", "classifier_pooling": "cls",
            "global_attn_every_n_layers": 3, "hidden_activation": "gelu",
            "hidden_size": 768, "intermediate_size": 1152, "layer_norm_eps": 1e-12,
            "layer_types": layer_types, "local_attention": 128,
            "max_position_embeddings": 32768, "model_type": "modernbert",
            "norm_bias": false, "norm_eps": 1e-12, "num_attention_heads": 12,
            "num_hidden_layers": 22,
            "rope_parameters": {
                "full_attention": {"rope_theta": 150000.0, "rope_type": "default"},
                "sliding_attention": {"rope_theta": 160000.0, "rope_type": "default"}
            },
            "vocab_size": 262152
        },
        "vision_config": {
            "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152,
            "intermediate_size": 4304, "layer_norm_eps": 1e-06,
            "model_type": "siglip2_vision_model", "num_attention_heads": 16,
            "num_channels": 3, "num_hidden_layers": 27, "num_patches": 4096,
            "patch_size": 16
        }
    })
}

#[test]
fn released_config_parses_with_upstream_thetas_and_geometry() {
    let parsed = GraniteEmbeddingVisionConfig::from_config(&released_config()).unwrap();
    // `rope_parameters` wins over ModernBERT's own 160000 / 10000 defaults.
    assert_eq!(parsed.text.global_rope_theta, 150_000.0);
    assert_eq!(parsed.text.local_rope_theta, Some(160_000.0));
    assert_eq!(parsed.text.rope_base(0), 150_000.0);
    assert_eq!(parsed.text.rope_base(1), 160_000.0);
    assert_eq!(parsed.text.local_window(), 65);
    assert_eq!(parsed.vision.num_patches, 4096);
    assert_eq!(parsed.vision.num_hidden_layers, 27);
    let connector = parsed.connector;
    assert_eq!((connector.query_side, connector.window_side), (2, 4));
    assert_eq!(connector.qformer_eps, 1e-12);
    assert_eq!(connector.pos_embed_grid, Some(32));
    assert_eq!(
        (connector.vision_hidden, connector.text_hidden),
        (1152, 768)
    );
    assert_eq!(parsed.image_token_id, 262_191);
    assert_eq!(parsed.additional_vocab_size, 40);
}

#[test]
fn image_newline_follows_the_config_and_defaults_to_upstream_false() {
    let parsed = GraniteEmbeddingVisionConfig::from_config(&released_config()).unwrap();
    assert!(parsed.connector.use_image_newline);
    assert_eq!(parsed.connector.num_image_tokens(32, 32), 16 * 17);

    // Upstream `ModernVBertGraniteNaflexQformerConfig` and its processor
    // default `use_image_newline` to `False`; a config without the key gets
    // no newline row and the matching token count.
    let mut config = released_config();
    config.as_object_mut().unwrap().remove("use_image_newline");
    let parsed = GraniteEmbeddingVisionConfig::from_config(&config).unwrap();
    assert!(!parsed.connector.use_image_newline);
    assert_eq!(parsed.connector.num_image_tokens(32, 32), 16 * 16);

    config["use_image_newline"] = json!(false);
    let parsed = GraniteEmbeddingVisionConfig::from_config(&config).unwrap();
    assert!(!parsed.connector.use_image_newline);
}

#[test]
fn text_config_lift_falls_back_to_existing_keys_then_defaults() {
    let mut config = released_config();
    let text = config["text_config"].as_object_mut().unwrap();
    text.remove("rope_parameters");
    text.insert("global_rope_theta".into(), json!(1000.0));
    let lifted = text_config(&config).unwrap();
    assert_eq!(lifted["global_rope_theta"], json!(1000.0));
    assert_eq!(lifted["local_rope_theta"], json!(160_000.0));
    // The unused classifier head fields are dropped, so `silu` never
    // reaches ModernBERT's classifier validation.
    assert!(lifted.get("classifier_activation").is_none());
}

#[test]
fn config_rejections_name_the_offending_field() {
    let cases: [(&str, Box<dyn Fn(&mut Value)>); 9] = [
        (
            "qformer_spatial_offset",
            Box::new(|c| c["qformer_spatial_offset"] = json!(1)),
        ),
        (
            "downsample_rate",
            Box::new(|c| c["downsample_rate"] = json!("3/4")),
        ),
        (
            "downsample_rate",
            Box::new(|c| c["downsample_rate"] = json!("0/4")),
        ),
        (
            "hidden_act",
            Box::new(|c| c["vision_config"]["hidden_act"] = json!("gelu")),
        ),
        (
            "num_patches",
            Box::new(|c| c["vision_config"]["num_patches"] = json!(4000)),
        ),
        (
            "Q-Former widths",
            Box::new(|c| c["qformer_config"]["hidden_size"] = json!(768)),
        ),
        (
            "image_token_id",
            Box::new(|c| c["image_token_id"] = json!(262_192 + 40)),
        ),
        (
            "layer_types[1]",
            Box::new(|c| c["text_config"]["layer_types"][1] = json!("full_attention")),
        ),
        (
            "layer_types has",
            Box::new(|c| {
                c["text_config"]["layer_types"]
                    .as_array_mut()
                    .unwrap()
                    .pop();
            }),
        ),
    ];
    for (needle, mutate) in cases {
        let mut config = released_config();
        mutate(&mut config);
        let err = GraniteEmbeddingVisionConfig::from_config(&config)
            .expect_err(needle)
            .to_string();
        assert!(err.contains(needle), "{needle}: {err}");
    }
}

#[test]
fn downsample_rate_accepts_the_released_and_unit_rates() {
    for (raw, expected) in [
        ("2/4", (2, 4)),
        ("4/8", (4, 8)),
        ("1/1", (1, 1)),
        (" 2 / 4 ", (2, 4)),
    ] {
        let config = json!({ "downsample_rate": raw });
        assert_eq!(downsample_rate(&config).unwrap(), expected, "{raw}");
    }
    assert_eq!(downsample_rate(&json!({})).unwrap(), (2, 4));
    for raw in ["4/2", "2", "a/b", "2/128", "-2/4"] {
        assert!(
            downsample_rate(&json!({ "downsample_rate": raw })).is_err(),
            "{raw}"
        );
    }
}

#[test]
fn gather_plan_routes_text_extra_and_image_rows() {
    // vocab 10, 3 extra ids (10, 11, 12), image token 12; batch [2, 4].
    let ids = [1, 12, 12, 2, 3, 11, 0, 0];
    let (index, slots) = gather_plan(&ids, 10, 3, 12).unwrap();
    assert_eq!(slots, 2);
    // Base rows 0..8, extra table rows 8..11, image rows from 11.
    assert_eq!(index, vec![0, 11, 12, 3, 4, 8 + 1, 6, 7]);
}

#[test]
fn gather_plan_handles_empty_and_rejects_out_of_vocabulary_ids() {
    assert_eq!(gather_plan(&[], 10, 3, 12).unwrap(), (vec![], 0));
    assert!(gather_plan(&[13], 10, 3, 12).is_err());
    assert!(gather_plan(&[-1], 10, 3, 12).is_err());
    // The last extra id is valid.
    assert_eq!(gather_plan(&[12], 10, 3, 11).unwrap(), (vec![1 + 2], 0));
}

#[test]
fn expand_placeholders_replaces_each_image_in_order() {
    let ids = [2, 9, 1];
    assert_eq!(
        expand_placeholders(&ids, 9, &[3]).unwrap(),
        vec![2, 9, 9, 9, 1]
    );
    let two = [9, 5, 9];
    assert_eq!(
        expand_placeholders(&two, 9, &[1, 2]).unwrap(),
        vec![9, 5, 9, 9]
    );
    // Placeholder / image count mismatches are errors, not truncation.
    assert!(expand_placeholders(&ids, 9, &[]).is_err());
    assert!(expand_placeholders(&ids, 9, &[1, 1]).is_err());
    // No images, no placeholders: identity.
    assert_eq!(expand_placeholders(&[2, 1], 9, &[]).unwrap(), vec![2, 1]);
}

#[test]
fn split_weights_reads_upstream_and_converted_layouts() {
    let tensor = || mlxcel_core::zeros(&[2, 2], dtype::FLOAT32);
    for additional_key in [
        "text_model.embeddings.tok_embeddings.additional_embedding.weight",
        "additional_embedding.weight",
    ] {
        let mut weights = WeightMap::new();
        weights.insert(additional_key.to_string(), tensor());
        weights.insert("text_model.final_norm.weight".to_string(), tensor());
        weights.insert("connector.pos_embed".to_string(), tensor());
        weights.insert("vision_model.post_layernorm.weight".to_string(), tensor());
        let (text, _table, quant, rest) = split_weights(weights).unwrap();
        assert!(text.contains_key("final_norm.weight"), "{additional_key}");
        assert!(
            !text.keys().any(|k| k.contains("additional")),
            "{additional_key}"
        );
        assert!(quant.is_none());
        assert!(rest.contains_key("connector.pos_embed.weight"));
        assert!(rest.contains_key("vision_model.post_layernorm.weight"));
    }
    let mut missing = WeightMap::new();
    missing.insert("text_model.final_norm.weight".to_string(), tensor());
    assert!(split_weights(missing).is_err());
}

// Synthetic checkpoint: a tiny random-weight directory on disk, loaded
// through the production `load_embedding_model` path (detection, pooling
// config, tokenizer check) and run through the `EmbeddingEngine`.

mod synthetic {
    use std::path::{Path, PathBuf};

    use serde_json::{Value, json};

    use super::super::GraniteEmbeddingVisionModel;
    use crate::embeddings::engine::{EmbedOptions, EmbeddingEngine, EmbeddingEngineError};
    use crate::embeddings::loader::load_embedding_model;
    use crate::embeddings::model::{EmbeddingBatch, EmbeddingModel, ImageInput};
    use crate::models::ModelType;
    use crate::models::embedding_test_support::{
        Rng, max_abs_diff, mlx_test_guard, temp_dir, to_vec, write_f32_safetensors,
    };

    const HIDDEN: i32 = 8;
    const TEXT_INTERMEDIATE: i32 = 6;
    const TEXT_LAYERS: usize = 3;
    const VOCAB: i32 = 16;
    const ADDITIONAL: i32 = 4;
    /// `<row>` (the first additional-vocabulary id) and `<image>`.
    const ROW_TOKEN: u32 = 16;
    const IMAGE_TOKEN: u32 = 17;
    const VISION_HIDDEN: i32 = 8;
    const VISION_INTERMEDIATE: i32 = 12;
    const PATCH: i32 = 2;
    const QFORMER_INTERMEDIATE: i32 = 12;

    fn config() -> Value {
        json!({
            "model_type": "modernvbertr2_granite_naflex_qformer",
            "additional_vocab_size": ADDITIONAL,
            "image_token_id": IMAGE_TOKEN,
            "downsample_rate": "2/4",
            "projector_pos_embed_grid_size": 2,
            "use_projector_pos_embed": true,
            "use_image_newline": true,
            "qformer_spatial_offset": null,
            "qformer_config": {
                "encoder_hidden_size": VISION_HIDDEN, "hidden_act": "gelu",
                "hidden_size": VISION_HIDDEN, "intermediate_size": QFORMER_INTERMEDIATE,
                "layer_norm_eps": 1e-12, "num_attention_heads": 2, "num_hidden_layers": 1
            },
            "text_config": {
                "classifier_activation": "silu", "global_attn_every_n_layers": 3,
                "hidden_activation": "gelu", "hidden_size": HIDDEN,
                "intermediate_size": TEXT_INTERMEDIATE, "layer_norm_eps": 1e-5,
                "layer_types": ["full_attention", "sliding_attention", "sliding_attention"],
                "local_attention": 8, "max_position_embeddings": 64,
                "model_type": "modernbert", "norm_bias": false, "norm_eps": 1e-5,
                "num_attention_heads": 2, "num_hidden_layers": TEXT_LAYERS,
                "pad_token_id": 0,
                "rope_parameters": {
                    "full_attention": {"rope_theta": 150000.0, "rope_type": "default"},
                    "sliding_attention": {"rope_theta": 160000.0, "rope_type": "default"}
                },
                "vocab_size": VOCAB
            },
            "vision_config": {
                "hidden_act": "gelu_pytorch_tanh", "hidden_size": VISION_HIDDEN,
                "intermediate_size": VISION_INTERMEDIATE, "layer_norm_eps": 1e-6,
                "num_attention_heads": 2, "num_channels": 3, "num_hidden_layers": 1,
                "num_patches": 16, "patch_size": PATCH
            }
        })
    }

    fn weight_specs() -> Vec<(String, Vec<i32>, Vec<f32>)> {
        let mut rng = Rng::new(0x6e5b);
        let mut specs = Vec::new();
        let mut push = |name: String, shape: Vec<i32>, scale: f32| {
            let count = shape.iter().map(|&d| d as usize).product();
            specs.push((name, shape, rng.values(count, scale)));
        };
        let norm = |push: &mut dyn FnMut(String, Vec<i32>, f32), prefix: &str, width: i32| {
            push(format!("{prefix}.weight"), vec![width], 0.2);
            push(format!("{prefix}.bias"), vec![width], 0.1);
        };
        let linear =
            |push: &mut dyn FnMut(String, Vec<i32>, f32), prefix: &str, out: i32, inp: i32| {
                push(format!("{prefix}.weight"), vec![out, inp], 0.5);
                push(format!("{prefix}.bias"), vec![out], 0.1);
            };

        // ModernBERT text model (upstream key layout).
        push(
            "text_model.embeddings.tok_embeddings.weight".into(),
            vec![VOCAB, HIDDEN],
            1.0,
        );
        push(
            "text_model.embeddings.tok_embeddings.additional_embedding.weight".into(),
            vec![ADDITIONAL, HIDDEN],
            1.0,
        );
        push(
            "text_model.embeddings.norm.weight".into(),
            vec![HIDDEN],
            0.2,
        );
        push("text_model.final_norm.weight".into(), vec![HIDDEN], 0.2);
        for layer in 0..TEXT_LAYERS {
            let p = format!("text_model.layers.{layer}");
            push(
                format!("{p}.attn.Wqkv.weight"),
                vec![3 * HIDDEN, HIDDEN],
                0.5,
            );
            push(format!("{p}.attn.Wo.weight"), vec![HIDDEN, HIDDEN], 0.5);
            push(
                format!("{p}.mlp.Wi.weight"),
                vec![2 * TEXT_INTERMEDIATE, HIDDEN],
                0.5,
            );
            push(
                format!("{p}.mlp.Wo.weight"),
                vec![HIDDEN, TEXT_INTERMEDIATE],
                0.5,
            );
            push(format!("{p}.mlp_norm.weight"), vec![HIDDEN], 0.2);
            if layer > 0 {
                push(format!("{p}.attn_norm.weight"), vec![HIDDEN], 0.2);
            }
        }

        // SigLIP2 packed-patch tower.
        let v = "vision_model";
        linear(
            &mut push,
            &format!("{v}.embeddings.patch_embedding"),
            VISION_HIDDEN,
            PATCH * PATCH * 3,
        );
        push(
            format!("{v}.embeddings.position_embedding.weight"),
            vec![16, VISION_HIDDEN],
            0.5,
        );
        let l = format!("{v}.encoder.layers.0");
        norm(&mut push, &format!("{l}.layer_norm1"), VISION_HIDDEN);
        norm(&mut push, &format!("{l}.layer_norm2"), VISION_HIDDEN);
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            linear(
                &mut push,
                &format!("{l}.self_attn.{proj}"),
                VISION_HIDDEN,
                VISION_HIDDEN,
            );
        }
        linear(
            &mut push,
            &format!("{l}.mlp.fc1"),
            VISION_INTERMEDIATE,
            VISION_HIDDEN,
        );
        linear(
            &mut push,
            &format!("{l}.mlp.fc2"),
            VISION_HIDDEN,
            VISION_INTERMEDIATE,
        );
        norm(&mut push, &format!("{v}.post_layernorm"), VISION_HIDDEN);

        // Window Q-Former connector.
        let c = "connector";
        norm(&mut push, &format!("{c}.norm"), VISION_HIDDEN);
        push(format!("{c}.query"), vec![1, 4, VISION_HIDDEN], 0.5);
        push(
            format!("{c}.image_positions"),
            vec![1, 16, VISION_HIDDEN],
            0.5,
        );
        norm(&mut push, &format!("{c}.qformer.layernorm"), VISION_HIDDEN);
        let q = format!("{c}.qformer.encoder.layer.0");
        for attn in ["attention", "crossattention"] {
            for proj in ["query", "key", "value"] {
                linear(
                    &mut push,
                    &format!("{q}.{attn}.attention.{proj}"),
                    VISION_HIDDEN,
                    VISION_HIDDEN,
                );
            }
            linear(
                &mut push,
                &format!("{q}.{attn}.output.dense"),
                VISION_HIDDEN,
                VISION_HIDDEN,
            );
            norm(
                &mut push,
                &format!("{q}.{attn}.output.LayerNorm"),
                VISION_HIDDEN,
            );
        }
        linear(
            &mut push,
            &format!("{q}.intermediate_query.dense"),
            QFORMER_INTERMEDIATE,
            VISION_HIDDEN,
        );
        linear(
            &mut push,
            &format!("{q}.output_query.dense"),
            VISION_HIDDEN,
            QFORMER_INTERMEDIATE,
        );
        norm(
            &mut push,
            &format!("{q}.output_query.LayerNorm"),
            VISION_HIDDEN,
        );
        linear(&mut push, &format!("{c}.out_linear"), HIDDEN, VISION_HIDDEN);
        push(format!("{c}.pos_embed"), vec![4, HIDDEN], 0.5);
        push(format!("{c}.newline"), vec![HIDDEN], 0.5);
        specs
    }

    /// Whitespace `WordLevel` tokenizer with `<row>` and `<image>` as added
    /// tokens at the additional-vocabulary ids.
    fn write_tokenizer(dir: &Path) {
        let mut vocab = serde_json::Map::new();
        for (id, word) in ["<pad>", "hello", "world", "page", "<unk>"]
            .iter()
            .enumerate()
        {
            vocab.insert((*word).to_string(), json!(id));
        }
        // The added tokens must also sit in the model vocabulary, or the
        // tokenizer assigns them the next free ids instead.
        vocab.insert("<row>".to_string(), json!(ROW_TOKEN));
        vocab.insert("<image>".to_string(), json!(IMAGE_TOKEN));
        let added = |id: u32, content: &str| {
            json!({"id": id, "content": content, "single_word": false, "lstrip": false,
                   "rstrip": false, "normalized": false, "special": true})
        };
        let tokenizer = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [added(ROW_TOKEN, "<row>"), added(IMAGE_TOKEN, "<image>")],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}
        });
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_string(&tokenizer).unwrap(),
        )
        .unwrap();
    }

    fn checkpoint(name: &str) -> PathBuf {
        let dir = temp_dir(name);
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string(&config()).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("processor_config.json"),
            serde_json::to_string(&json!({
                "image_token": "<image>",
                "image_processor": {
                    "patch_size": PATCH, "min_num_patches": 16, "max_num_patches": 64,
                    "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                    "resample": 2
                }
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::create_dir_all(dir.join("1_Pooling")).unwrap();
        std::fs::write(
            dir.join("1_Pooling/config.json"),
            r#"{"embedding_dimension": 8, "pooling_mode": "cls", "include_prompt": false}"#,
        )
        .unwrap();
        write_tokenizer(&dir);
        write_f32_safetensors(&dir.join("model.safetensors"), &weight_specs());
        dir
    }

    fn gradient(width: u32, height: u32, seed: u8) -> ImageInput {
        let image = image::RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([
                (x * 29 + u32::from(seed)) as u8,
                (y * 31) as u8,
                ((x + y) * 13 + u32::from(seed) * 7) as u8,
            ])
        });
        ImageInput {
            image: image::DynamicImage::ImageRgb8(image),
        }
    }

    fn norm(values: &[f32]) -> f32 {
        values.iter().map(|v| v * v).sum::<f32>().sqrt()
    }

    #[test]
    fn synthetic_checkpoint_embeds_text_and_images_through_the_engine() {
        let _guard = mlx_test_guard();
        let dir = checkpoint("granite_embedding_vision_engine");
        let loaded = load_embedding_model(&dir).unwrap();
        assert_eq!(loaded.model_type, ModelType::GraniteEmbeddingVision);
        let engine = EmbeddingEngine::new(loaded, 4);
        assert_eq!(engine.dim(), HIDDEN as usize);
        assert!(engine.supports_images());
        let options = EmbedOptions::default();

        // Texts: unit vectors, and a padded micro-batch matches single runs.
        let texts = ["hello world page".to_string(), "world".to_string()];
        let batched = engine.embed_texts(&texts, &options).unwrap();
        assert_eq!(batched.prompt_tokens, 4);
        for (i, text) in texts.iter().enumerate() {
            let single = engine
                .embed_texts(std::slice::from_ref(text), &options)
                .unwrap();
            let (a, b) = (&batched.vectors[i].values, &single.vectors[0].values);
            assert_eq!(a.len(), HIDDEN as usize);
            assert!((norm(a) - 1.0).abs() < 1e-4, "text {i} norm {}", norm(a));
            assert!(max_abs_diff(a, b) < 1e-4, "text {i} batched vs single");
        }

        // A literal `<image>` in text is a client error naming the row.
        let err = engine
            .embed_texts(&["hello".to_string(), "page <image>".to_string()], &options)
            .unwrap_err();
        assert!(
            matches!(err, EmbeddingEngineError::InvalidRow { index: 1, .. }),
            "{err:?}"
        );

        // Images: 8x8 px is a 4x4 patch grid (2x2 connector rows plus a
        // newline per row); 16x8 px a 4x8 grid (2x4 rows plus newlines).
        for (image, tokens) in [(gradient(8, 8, 0), 2 * 3), (gradient(16, 8, 5), 2 * 5)] {
            let reply = engine.embed_image(image, &options).unwrap();
            assert_eq!(reply.prompt_tokens, tokens);
            let values = &reply.vectors[0].values;
            assert_eq!(values.len(), HIDDEN as usize);
            assert!(values.iter().all(|v| v.is_finite()));
            assert!(
                (norm(values) - 1.0).abs() < 1e-4,
                "image norm {}",
                norm(values)
            );
        }
        let a = engine.embed_image(gradient(8, 8, 0), &options).unwrap();
        let b = engine.embed_image(gradient(8, 8, 90), &options).unwrap();
        assert!(
            max_abs_diff(&a.vectors[0].values, &b.vectors[0].values) > 1e-3,
            "different images must embed differently"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn input_embeddings_route_extra_vocabulary_and_image_rows() {
        let _guard = mlx_test_guard();
        let dir = checkpoint("granite_embedding_vision_gather");
        let config: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let model = GraniteEmbeddingVisionModel::load(&dir, &config).unwrap();
        let specs = weight_specs();
        let table = |key: &str| {
            specs
                .iter()
                .find(|(name, _, _)| name == key)
                .map(|(_, _, values)| values.clone())
                .unwrap()
        };
        let tokens = table("text_model.embeddings.tok_embeddings.weight");
        let additional = table("text_model.embeddings.tok_embeddings.additional_embedding.weight");
        let d = HIDDEN as usize;

        // Text with an extra-vocabulary id: row 1 reads `additional[0]`.
        let ids = mlxcel_core::from_slice_i32(&[1, ROW_TOKEN as i32, 2], &[1, 3]);
        let mask = mlxcel_core::from_slice_i32(&[1, 1, 1], &[1, 3]);
        let batch = EmbeddingBatch {
            input_ids: &ids,
            attention_mask: &mask,
            token_type_ids: None,
            images: None,
        };
        let rows = to_vec(&model.input_embeddings(&batch).unwrap());
        assert_eq!(&rows[..d], &tokens[d..2 * d]);
        assert_eq!(&rows[d..2 * d], &additional[..d]);
        assert_eq!(&rows[2 * d..], &tokens[2 * d..3 * d]);

        // Image prompt: every placeholder reads the connector rows in order.
        let images = [gradient(8, 8, 3)];
        let expanded = model.expand_image_tokens(&[IMAGE_TOKEN], &images).unwrap();
        assert_eq!(expanded.len(), 6);
        let ids_i32: Vec<i32> = expanded.iter().map(|&id| id as i32).collect();
        let ids = mlxcel_core::from_slice_i32(&ids_i32, &[1, 6]);
        let mask = mlxcel_core::from_slice_i32(&[1; 6], &[1, 6]);
        let batch = EmbeddingBatch {
            input_ids: &ids,
            attention_mask: &mask,
            token_type_ids: None,
            images: Some(&images),
        };
        let rows = to_vec(&model.input_embeddings(&batch).unwrap());
        let features = to_vec(&model.image_features(&images[0]).unwrap());
        assert_eq!(rows.len(), features.len());
        assert!(max_abs_diff(&rows, &features) < 1e-6);

        // Placeholders without images are rejected inside the model too.
        let ids = mlxcel_core::from_slice_i32(&[1, IMAGE_TOKEN as i32], &[1, 2]);
        let mask = mlxcel_core::from_slice_i32(&[1, 1], &[1, 2]);
        let batch = EmbeddingBatch {
            input_ids: &ids,
            attention_mask: &mask,
            token_type_ids: None,
            images: None,
        };
        assert!(model.input_embeddings(&batch).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
