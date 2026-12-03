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
