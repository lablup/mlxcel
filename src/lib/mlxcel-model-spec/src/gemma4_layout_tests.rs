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

//! The Gemma 4 layer table against the shapes of the released checkpoints
//! (31B, 12B, 26B-A4B dense K=V layouts; E2B KV sharing).

use super::*;
use serde_json::json;

fn layer_types(layers: usize, period: usize) -> Vec<&'static str> {
    (0..layers)
        .map(|layer| {
            if (layer + 1) % period == 0 {
                FULL_ATTENTION
            } else {
                SLIDING_ATTENTION
            }
        })
        .collect()
}

/// `gemma-4-31b-it`: 60 layers, 5 sliding then 1 full, K=V on full layers.
fn dense_31b() -> serde_json::Value {
    json!({
        "num_hidden_layers": 60,
        "layer_types": layer_types(60, 6),
        "head_dim": 256,
        "global_head_dim": 512,
        "num_key_value_heads": 16,
        "num_global_key_value_heads": 4,
        "attention_k_eq_v": true,
        "num_kv_shared_layers": 0,
        "sliding_window": 1024,
        "intermediate_size": 21504,
        "use_double_wide_mlp": false,
        "rope_parameters": {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1_000_000.0,
                "rope_type": "proportional"
            },
            "sliding_attention": {"rope_theta": 10_000.0, "rope_type": "default"}
        }
    })
}

/// `gemma-4-e2b-it`: 35 layers, 4 sliding then 1 full, the last 20 share K/V.
fn shared_e2b() -> serde_json::Value {
    json!({
        "num_hidden_layers": 35,
        "layer_types": layer_types(35, 5),
        "head_dim": 256,
        "global_head_dim": 512,
        "num_key_value_heads": 1,
        "num_global_key_value_heads": null,
        "attention_k_eq_v": false,
        "num_kv_shared_layers": 20,
        "sliding_window": 512,
        "intermediate_size": 6144,
        "use_double_wide_mlp": true
    })
}

#[test]
fn dense_table_alternates_sliding_and_full_shapes() {
    let text = Gemma4TextGeometry::from_text_config(&dense_31b()).unwrap();
    let table = text.geometry().table().unwrap();
    assert_eq!(table.len(), 60);
    let sliding = Gemma4LayerFacts {
        sliding: true,
        head_dim: 256,
        kv_heads: 16,
        k_eq_v: false,
        window: Some(1024),
        kv_shared: false,
        kv_source: None,
        stores_shared_kv: false,
        mlp_intermediate: 21504,
    };
    let full = Gemma4LayerFacts {
        sliding: false,
        head_dim: 512,
        kv_heads: 4,
        k_eq_v: true,
        window: None,
        ..sliding
    };
    for (layer, row) in table.iter().enumerate() {
        let mut expected = if (layer + 1) % 6 == 0 { full } else { sliding };
        // The last layer of each type is the donor position even when no
        // layer shares K/V; `stored_kv_unread` says nothing reads it.
        expected.stores_shared_kv = layer >= 58;
        assert_eq!(*row, expected, "layer {layer}");
    }
    assert!(text.geometry().stored_kv_unread());
    assert_eq!(text.rope_for_layer(0), Gemma4Rope::DEFAULT);
    assert_eq!(
        text.rope_for_layer(5),
        Gemma4Rope {
            theta: 1_000_000.0,
            partial_rotary_factor: 0.25,
            proportional: true
        }
    );
}

#[test]
fn kv_shared_tail_reads_the_last_unshared_layer_of_its_type() {
    let text = Gemma4TextGeometry::from_text_config(&shared_e2b()).unwrap();
    let geometry = text.geometry();
    let table = geometry.table().unwrap();
    assert_eq!(geometry.first_kv_shared_layer_idx(), 15);
    // Layers 0..15 own their K/V; 13 is the last sliding one and 14 the last
    // full one, so they are the two donors.
    for (layer, row) in table.iter().enumerate().take(15) {
        assert!(!row.kv_shared, "layer {layer}");
        assert_eq!(row.kv_source, None, "layer {layer}");
        assert_eq!(row.stores_shared_kv, layer == 13 || layer == 14);
        assert_eq!(row.mlp_intermediate, 6144);
    }
    for (layer, row) in table.iter().enumerate().skip(15) {
        assert!(row.kv_shared, "layer {layer}");
        let source = if row.sliding { 13 } else { 14 };
        assert_eq!(row.kv_source, Some(source), "layer {layer}");
        assert!(!row.stores_shared_kv);
        assert_eq!(row.mlp_intermediate, 12288, "double-wide MLP");
    }
    // Without `attention_k_eq_v` or `per_layer_config` a full layer keeps the
    // base KV-head count and its own value projection.
    assert_eq!(table[4].head_dim, 512);
    assert_eq!(table[4].kv_heads, 1);
    assert!(!table[4].k_eq_v);
    assert_eq!(table[4].window, None);
    assert_eq!(table[3].window, Some(512));
    assert!(!geometry.stored_kv_unread());
}

#[test]
fn per_layer_config_supplies_the_full_attention_shape() {
    let mut config = dense_31b();
    let map = config.as_object_mut().unwrap();
    map.remove("global_head_dim");
    map.remove("num_global_key_value_heads");
    map.insert("attention_k_eq_v".into(), json!(false));
    let per_layer: serde_json::Map<String, serde_json::Value> = (0..60)
        .filter(|layer| (layer + 1) % 6 == 0)
        .map(|layer| {
            (
                layer.to_string(),
                json!({"head_dim": 512, "num_key_value_heads": 4}),
            )
        })
        .collect();
    map.insert("per_layer_config".into(), per_layer.into());
    let text = Gemma4TextGeometry::from_text_config(&config).unwrap();
    assert!(text.has_per_layer_config);
    let table = text.geometry().table().unwrap();
    assert_eq!((table[5].head_dim, table[5].kv_heads), (512, 4));
    assert_eq!((table[0].head_dim, table[0].kv_heads), (256, 16));
    assert!(!table[5].k_eq_v);
}

#[test]
fn shared_tail_without_a_donor_of_its_type_is_refused() {
    let mut config = shared_e2b();
    // Share every layer: no unshared layer is left to donate K/V.
    config["num_kv_shared_layers"] = json!(35);
    let text = Gemma4TextGeometry::from_text_config(&config).unwrap();
    let error = text.geometry().table().unwrap_err();
    assert!(error.contains("KV-sharing source layer"), "{error}");
}

#[test]
fn malformed_geometry_is_refused_by_name() {
    let mut short = dense_31b();
    short["num_hidden_layers"] = json!(59);
    assert!(
        Gemma4TextGeometry::from_text_config(&short)
            .unwrap_err()
            .contains("layer_types")
    );
    let mut kind = dense_31b();
    kind["layer_types"][0] = json!("chunked_attention");
    assert!(
        Gemma4TextGeometry::from_text_config(&kind)
            .unwrap_err()
            .contains("sliding_attention")
    );
    let mut rope = dense_31b();
    rope["rope_parameters"]["full_attention"]["rope_type"] = json!("yarn");
    assert!(
        Gemma4TextGeometry::from_text_config(&rope)
            .unwrap_err()
            .contains("rope_type")
    );
}

#[test]
fn proportional_pairs_follow_the_full_head_size() {
    // Gemma 4 full layers: a quarter of a 512-wide head, 64 pairs.
    assert_eq!(proportional_rope_pairs(512, 0.25), 64);
    assert_eq!(proportional_rope_pairs(256, 1.0), 128);
    assert_eq!(proportional_rope_pairs(256, 4.0), 128, "clamped to half");
    assert_eq!(proportional_rope_pairs(6, 0.5), 1, "floor(1.5)");
    assert_eq!(proportional_rope_pairs(256, 0.0), 0);
    assert_eq!(default_rope_dims(256, 1.0), 256);
    assert_eq!(default_rope_dims(256, 0.25), 64);
}

#[test]
fn an_overflowing_double_wide_mlp_is_refused_by_layer() {
    let mut config = shared_e2b();
    config["intermediate_size"] = json!(usize::MAX);
    config["use_double_wide_mlp"] = json!(true);
    let text = Gemma4TextGeometry::from_text_config(&config).unwrap();
    let geometry = text.geometry();
    assert_eq!(geometry.mlp_intermediate_size(0), Ok(usize::MAX));
    let error = geometry.table().unwrap_err();
    assert!(
        error.contains("layer 15: double-wide `intermediate_size"),
        "{error}"
    );
}
