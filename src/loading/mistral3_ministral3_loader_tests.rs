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

//! Loader tests for a `mistral3` wrapper whose text decoder is `ministral3`
//! (issue #4358).
//!
//! A synthetic untied wrapper checkpoint (root `tie_word_embeddings: false`,
//! key absent in `text_config`, a stored `lm_head.weight` that differs from the
//! embedding) goes through both public entry points. The text-only route must
//! project through the stored head, and a wrapper checkpoint whose weights
//! carry the `language_model.` prefix must load on the pre-loaded-weights
//! (adapter) route too.

use crate::LoadedModel;
use crate::lora::test_support::{
    OwnedTensor, ones_vector, temp_dir, tensor_from_values, write_tiny_tokenizer,
};
use serde_json::json;
use std::collections::HashMap;
use std::path::Path;

const H: usize = 8;
const FFN: usize = 16;
const VOCAB: usize = 32;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 4;

fn filled(rows: usize, cols: usize, value: f32) -> OwnedTensor {
    tensor_from_values(rows, cols, &vec![value; rows * cols])
}

fn write_tiny_ministral3_wrapper(dir: &Path, prefixed: bool) {
    std::fs::create_dir_all(dir).expect("create model dir");

    // Root declares the tie (false) and the wrapper nests the decoder under
    // `text_config`, which itself declares none (issue #4358).
    let config = json!({
        "model_type": "mistral3",
        "architectures": ["Mistral3ForConditionalGeneration"],
        "tie_word_embeddings": false,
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
            "max_position_embeddings": 128
        }
    });
    std::fs::write(dir.join("config.json"), config.to_string()).expect("write config");
    write_tiny_tokenizer(dir);

    let q_out = HEADS * HEAD_DIM;
    let kv_out = KV_HEADS * HEAD_DIM;
    let mut tensors: HashMap<String, OwnedTensor> = HashMap::new();
    let mut add = |name: &str, tensor: OwnedTensor| {
        tensors.insert(name.to_string(), tensor);
    };

    // The embedding and the lm_head must differ so a tied projection and the
    // stored head give different logits.
    add("model.embed_tokens.weight", filled(VOCAB, H, 0.01));
    add("lm_head.weight", filled(VOCAB, H, 0.5));

    add(
        "model.layers.0.self_attn.q_proj.weight",
        filled(q_out, H, 0.1),
    );
    add(
        "model.layers.0.self_attn.k_proj.weight",
        filled(kv_out, H, 0.1),
    );
    add(
        "model.layers.0.self_attn.v_proj.weight",
        filled(kv_out, H, 0.1),
    );
    add(
        "model.layers.0.self_attn.o_proj.weight",
        filled(H, q_out, 0.1),
    );
    add("model.layers.0.mlp.gate_proj.weight", filled(FFN, H, 0.1));
    add("model.layers.0.mlp.up_proj.weight", filled(FFN, H, 0.1));
    add("model.layers.0.mlp.down_proj.weight", filled(H, FFN, 0.1));
    add("model.layers.0.input_layernorm.weight", ones_vector(H));
    add(
        "model.layers.0.post_attention_layernorm.weight",
        ones_vector(H),
    );
    add("model.norm.weight", ones_vector(H));

    // The `language_model.`-prefixed layout is what the wrapper checkout ships.
    let mut file_tensors: HashMap<String, OwnedTensor> = HashMap::new();
    for (name, tensor) in tensors {
        let key = if prefixed {
            format!("language_model.{name}")
        } else {
            name
        };
        file_tensors.insert(key, tensor);
    }
    safetensors::serialize_to_file(&file_tensors, None, &dir.join("model.safetensors"))
        .expect("write model safetensors");
}

fn logits_after_forward(loaded: &LoadedModel, ids: &[i32]) -> Vec<f32> {
    let input = mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32]);
    let model = match loaded {
        LoadedModel::Ministral3(model) => model,
        other => panic!(
            "expected LoadedModel::Ministral3, got {}",
            if matches!(other, LoadedModel::Llama(_)) {
                "Llama"
            } else {
                "another variant"
            }
        ),
    };
    let logits = mlxcel_core::generate::LanguageModel::forward(model, &input, &mut [], None);
    mlxcel_core::eval(&logits);
    mlxcel_core::utils::array_to_vec_f32(&logits)
}

/// Text-only load of an untied wrapper checkpoint must use the stored
/// `lm_head.weight`, not the embedding (defect 1, issue #4358).
#[test]
fn text_only_load_uses_the_stored_lm_head_of_an_untied_wrapper() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = temp_dir("ministral3_untied_text");
    write_tiny_ministral3_wrapper(&dir, true);

    let (loaded, _tokenizer) =
        crate::load_model(&dir).expect("an untied ministral3 wrapper loads text-only");
    let LoadedModel::Ministral3(model) = &loaded else {
        panic!("a ministral3 text decoder must load as LoadedModel::Ministral3");
    };
    assert!(
        model.model().lm_head.is_some(),
        "the stored lm_head must not be dropped when the root declares tie_word_embeddings false"
    );

    let logits = logits_after_forward(&loaded, &[1, 2, 3]);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "logits must be finite"
    );
}

/// The adapter-capable (pre-loaded-weights) route must keep the stored head and
/// must strip the `language_model.` prefix the wrapper checkout stores.
#[test]
fn adapter_route_loads_a_prefixed_untied_wrapper() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = temp_dir("ministral3_untied_adapter");
    write_tiny_ministral3_wrapper(&dir, true);

    let (loaded, _tokenizer) = crate::load_model_with_adapter_specs(&dir, &[], None)
        .expect("a prefixed untied ministral3 wrapper loads without adapters");
    let LoadedModel::Ministral3(model) = &loaded else {
        panic!("a ministral3 text decoder must load as LoadedModel::Ministral3");
    };
    assert!(
        model.model().lm_head.is_some(),
        "the stored head survives the adapter route"
    );
}
