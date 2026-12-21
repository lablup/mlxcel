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

use super::*;
use crate::models::{
    embedding_test_support::mlx_test_guard, popular_dense_batched_decode_tests::tiny_granite_model,
};
use mx::utils::array_to_vec_f32;

#[test]
fn granite_docling_cached_features_and_chunked_logits() {
    let _guard = mlx_test_guard();
    let model = tiny_granite_model();
    let ids = mx::from_slice_i32(&[1, 7, 7, 7, 7, 2, 3, 4, 5], &[1, 9]);
    let embeds = model.input_embeddings(&ids);
    let page = mx::from_slice_f32(&[1., 2., 3.], &[1, 3, 1, 1]);
    let cache = Mutex::new(VisionFeatureCache::new(1));
    let data: Vec<_> = (0..32).map(|n| (n as f32 * 0.23).sin()).collect();
    let cold = cached_page(&page, Some(&cache), None, || {
        Ok(DeepStackFeatures::new(
            mx::from_slice_f32(&data, &[4, 8]),
            vec![mx::from_slice_f32(&data, &[4, 8])],
        ))
    })
    .unwrap();
    let warm = cached_page(&page, Some(&cache), None, || panic!("cache miss")).unwrap();
    let no_taps = DeepStackFeatures::new(mx::copy(&cold.hidden_states), vec![]);
    let pack = |p| pack_features(&ids, &embeds, 7, &[p]).unwrap().inputs_embeds;
    let predict = |e: &MlxArray| project(&model, 8, e, &mut model.make_caches(), None, None);
    let inputs = pack(cold);
    let expected = array_to_vec_f32(&predict(&inputs));
    assert_eq!(expected, array_to_vec_f32(&predict(&pack(warm))));
    let baseline = array_to_vec_f32(&predict(&pack(no_taps)));
    assert!(
        expected[32..64]
            .iter()
            .zip(&baseline[32..64])
            .any(|(a, b)| (a - b).abs() > 1e-4)
    );

    let mut caches = model.make_caches();
    let mut offset = 0;
    let mut actual = Vec::new();
    for len in [1, 3, 5] {
        let chunk = mx::slice(&inputs, &[0, offset, 0], &[1, offset + len, 16]);
        actual.extend(array_to_vec_f32(&project(
            &model,
            8,
            &chunk,
            &mut caches,
            None,
            None,
        )));
        offset += len;
    }
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }
}

/// A salted request keys the Docling page cache under its `cache_salt` seed
/// (issue #4155): the same page misses under another salt and under none, and
/// hits under its own salt.
#[test]
fn granite_docling_page_cache_is_partitioned_by_cache_salt() {
    use crate::server::prompt_cache::CacheSalt;

    let _guard = mlx_test_guard();
    let seed = |salt: &str| Some(CacheSalt::parse(salt).unwrap().unwrap().seed());
    let page = mx::from_slice_f32(&[1., 2., 3.], &[1, 3, 1, 1]);
    let cache = Mutex::new(VisionFeatureCache::new(8));
    let data: Vec<_> = (0..32).map(|n| (n as f32 * 0.23).sin()).collect();
    let encode = || {
        Ok(DeepStackFeatures::new(
            mx::from_slice_f32(&data, &[4, 8]),
            vec![mx::from_slice_f32(&data, &[4, 8])],
        ))
    };
    let misses = std::cell::Cell::new(0);
    let counted = || {
        misses.set(misses.get() + 1);
        encode()
    };

    cached_page(&page, Some(&cache), seed("org-a"), counted).unwrap();
    assert_eq!(misses.get(), 1);
    cached_page(&page, Some(&cache), seed("org-a"), counted).unwrap();
    assert_eq!(misses.get(), 1, "the same salt hits");
    cached_page(&page, Some(&cache), seed("org-b"), counted).unwrap();
    assert_eq!(misses.get(), 2, "another salt misses");
    cached_page(&page, Some(&cache), None, counted).unwrap();
    assert_eq!(misses.get(), 3, "no salt misses a salted entry");
    cached_page(&page, Some(&cache), None, counted).unwrap();
    assert_eq!(misses.get(), 3, "unsalted behavior is unchanged");
}

#[test]
fn granite_docling_page_order_and_slot_validation() {
    let _guard = mlx_test_guard();
    let ids = mx::from_slice_i32(&[1, 0, 1, 1], &[2, 2]);
    let text = mx::ones(&[2, 2, 1], mx::dtype::FLOAT32);
    let page = |values: &[f32]| {
        DeepStackFeatures::new(
            mx::from_slice_f32(values, &[values.len() as i32, 1]),
            vec![],
        )
    };
    let packed = pack_features(&ids, &text, 1, &[page(&[3., 4.]), page(&[5.])]).unwrap();
    assert_eq!(array_to_vec_f32(&packed.inputs_embeds), [3., 1., 4., 5.]);
    let error = pack_features(&ids, &text, 1, &[page(&[3.])]).err().unwrap();
    assert!(error.contains("3 image tokens") && error.contains("1 features"));
}

/// The `TestModels.granite_docling` case of mlx-vlm 4a59281a (model_cases.json):
/// text hidden 32 x 2 layers, vision hidden 16 x 2 layers, 16px tiles of 2px
/// patches, coarse scale_factor 4 (4 tokens per tile), taps [0, 1], image id 63.
fn tiny_docling() -> GraniteDoclingVlModel {
    use crate::vision::granite_docling_tower::GraniteDoclingVisionConfig;
    use mx::weights::WeightMap;

    let mut weights = WeightMap::new();
    let mut seed = 3229_u32;
    let mut param = |name: String, shape: &[i32]| {
        let n: i32 = shape.iter().product();
        let data: Vec<_> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = ((seed >> 8) as f32 / 16777216.0 - 0.5) * 0.4;
                if shape.len() == 1 && name.ends_with("weight") {
                    1. + v
                } else {
                    v
                }
            })
            .collect();
        weights.insert(name, mx::from_slice_f32(&data, shape));
    };
    let (text, inter, vocab) = (32, 64, 64);
    param("model.embed_tokens.weight".into(), &[vocab, text]);
    param("model.norm.weight".into(), &[text]);
    for layer in 0..2 {
        let p = format!("model.layers.{layer}");
        for (name, out, input) in [
            ("self_attn.q_proj", 32, text),
            ("self_attn.k_proj", 16, text),
            ("self_attn.v_proj", 16, text),
            ("self_attn.o_proj", text, 32),
            ("mlp.gate_proj", inter, text),
            ("mlp.up_proj", inter, text),
            ("mlp.down_proj", text, inter),
        ] {
            param(format!("{p}.{name}.weight"), &[out, input]);
        }
        param(format!("{p}.input_layernorm.weight"), &[text]);
        param(format!("{p}.post_attention_layernorm.weight"), &[text]);
    }
    let (vis, vinter, merged) = (16, 32, 16 * 16);
    let v = |name: &str| format!("vision_model.{name}");
    param(v("embeddings.patch_embedding.weight"), &[vis, 3, 2, 2]);
    param(v("embeddings.patch_embedding.bias"), &[vis]);
    param(v("embeddings.position_embedding.weight"), &[64, vis]);
    let mut norms = vec![
        ("post_layernorm".to_string(), vis),
        ("connector.ln_in".to_string(), vis),
        ("connector.ln_mid".to_string(), text),
        ("connector.ln_out".to_string(), text),
    ];
    for layer in 0..2 {
        let p = format!("encoder.layers.{layer}");
        for (name, out, input) in [
            ("self_attn.q_proj", vis, vis),
            ("self_attn.k_proj", vis, vis),
            ("self_attn.v_proj", vis, vis),
            ("self_attn.out_proj", vis, vis),
            ("mlp.fc1", vinter, vis),
            ("mlp.fc2", vis, vinter),
        ] {
            param(v(&format!("{p}.{name}.weight")), &[out, input]);
            param(v(&format!("{p}.{name}.bias")), &[out]);
        }
        norms.push((format!("{p}.layer_norm1"), vis));
        norms.push((format!("{p}.layer_norm2"), vis));
        let m = format!("connector.coarse.deepstack_mergers.{layer}");
        norms.push((format!("{m}.layer_norm"), merged));
        param(v(&format!("{m}.linear_1.weight")), &[text, merged]);
        param(v(&format!("{m}.linear_1.bias")), &[text]);
        param(v(&format!("{m}.linear_2.weight")), &[text, text]);
        param(v(&format!("{m}.linear_2.bias")), &[text]);
    }
    for (name, width) in norms {
        param(v(&format!("{name}.weight")), &[width]);
        param(v(&format!("{name}.bias")), &[width]);
    }
    param(v("connector.coarse.projection.weight"), &[text, merged]);
    param(v("connector.mlp_fc2.weight"), &[text, text]);

    let args: crate::models::granite::ModelArgs = serde_json::from_value(serde_json::json!({
        "model_type": "granite_docling_text", "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5, "vocab_size": 64, "embedding_multiplier": 12.0,
        "logits_scaling": 4.0, "residual_multiplier": 0.263, "attention_multiplier": 0.015625
    }))
    .unwrap();
    let vision = GraniteDoclingVisionConfig {
        hidden_size: vis,
        intermediate_size: vinter,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        image_size: 16,
        patch_size: 2,
        out_hidden_size: text,
        deepstack_visual_indexes: vec![0, 1],
        use_fine_route: false,
        ..Default::default()
    };
    let mut processor = GraniteDoclingProcessor::default();
    processor.image_seq_len = 4;
    GraniteDoclingVlModel {
        text_model: GraniteModel::from_weights(&weights, &args).unwrap(),
        vision_tower: GraniteDoclingTower::from_weights(&weights, &vision, 64, 4).unwrap(),
        processor,
        image_token_id: 63,
        hidden_size: text,
        eos_token_ids: vec![0],
    }
}

#[test]
fn granite_docling_tiny_model_chunked_prefill_and_feature_cache() {
    let _guard = mlx_test_guard();
    let model = tiny_docling();
    let ids = mx::from_slice_i32(&[1, 63, 63, 63, 63, 2, 3, 4, 5], &[1, 9]);
    let pixels: Vec<_> = (0..16 * 16 * 3).map(|i| (i as f32 * 0.37).sin()).collect();
    let page = mx::from_slice_f32(&pixels, &[1, 16, 16, 3]);
    let cache = Mutex::new(VisionFeatureCache::new(4));
    let cold = model
        .get_input_embeddings_with_cache(&ids, std::slice::from_ref(&page), Some(&cache), None)
        .unwrap()
        .inputs_embeds;
    // Two taps ride as extra channels beside the 32-wide input embedding.
    assert_eq!(mx::array_shape(&cold), [1, 9, 96]);
    let warm = model
        .get_input_embeddings_with_cache(&ids, std::slice::from_ref(&page), Some(&cache), None)
        .unwrap()
        .inputs_embeds;
    let full = |e: &MlxArray| {
        array_to_vec_f32(&model.forward_with_embeddings(
            &ids,
            Some(e),
            &mut model.make_caches(),
            None,
        ))
    };
    let expected = full(&cold);
    assert_eq!(
        expected,
        full(&warm),
        "cache hit must give identical logits"
    );

    let mut caches = model.make_caches();
    let mut offset = 0;
    let mut chunked = Vec::new();
    for len in [1, 3, 5] {
        let chunk = mx::slice(&cold, &[0, offset, 0], &[1, offset + len, 96]);
        let chunk_ids = mx::slice(&ids, &[0, offset], &[1, offset + len]);
        chunked.extend(array_to_vec_f32(&model.forward_with_embeddings(
            &chunk_ids,
            Some(&chunk),
            &mut caches,
            None,
        )));
        offset += len;
    }
    assert_eq!(chunked.len(), expected.len());
    for (a, b) in chunked.iter().zip(&expected) {
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }

    // Zeroing the DeepStack channels changes the logits at image positions.
    let main = mx::slice(&cold, &[0, 0, 0], &[1, 9, 32]);
    let zeroed = mx::concatenate(&main, &mx::zeros(&[1, 9, 64], mx::dtype::FLOAT32), 2);
    let without = full(&zeroed);
    let vocab = 64;
    for position in 1..5 {
        let range = position * vocab..(position + 1) * vocab;
        assert!(
            expected[range.clone()]
                .iter()
                .zip(&without[range])
                .any(|(a, b)| (a - b).abs() > 1e-4),
            "image position {position} ignored DeepStack"
        );
    }
    // The first text token precedes every image token, so it is unaffected.
    for (a, b) in expected[..vocab].iter().zip(&without[..vocab]) {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
}

#[test]
fn granite_docling_shared_decoder_is_bit_identical_without_taps() {
    // Plain Granite checkpoints never pass taps: the token path, the embedding
    // path with no taps, and an all-zero tap must give the same logits bit for bit.
    let _guard = mlx_test_guard();
    let model = tiny_granite_model();
    let ids = mx::from_slice_i32(&[1, 4, 9, 2, 7], &[1, 5]);
    let token_path = array_to_vec_f32(&GraniteModel::forward(
        &model,
        &ids,
        &mut model.make_caches(),
        None,
    ));
    let embeds = model.input_embeddings(&ids);
    let no_taps = array_to_vec_f32(&model.forward_with_embeddings_and_deepstack(
        &embeds,
        &[],
        &mut model.make_caches(),
        None,
        None,
    ));
    let zero_tap = array_to_vec_f32(&model.forward_with_embeddings_and_deepstack(
        &embeds,
        &[mx::zeros(&[1, 5, 8], mx::dtype::FLOAT32)],
        &mut model.make_caches(),
        None,
        None,
    ));
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&token_path), bits(&no_taps));
    assert_eq!(bits(&token_path), bits(&zero_tap));
}
