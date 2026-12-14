// Copyright 2026 Lablup Inc.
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

//! `mlxcel generate` refuses a plain DFlash drafter that does not fit its
//! target before any forward (issue #4061).

use super::load_paired_drafter;
use mlxcel::models::{Llama3Model, Qwen3Model, llama3, qwen3};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::WeightMap;

const WIDTH: i32 = 16;
const VOCAB: i32 = 8;

/// A one-layer target, all zeros: no forward reads it.
fn target_weights() -> WeightMap {
    let mut weights = WeightMap::new();
    let mut put = |name: &str, shape: &[i32]| {
        weights.insert(
            format!("{name}.weight"),
            mlxcel_core::zeros(shape, mlxcel_core::dtype::FLOAT32),
        );
    };
    put("model.embed_tokens", &[VOCAB, WIDTH]);
    put("lm_head", &[VOCAB, WIDTH]);
    put("model.norm", &[WIDTH]);
    for (name, shape) in layer(WIDTH) {
        put(&format!("model.layers.0.{name}"), &shape);
    }
    weights
}

/// One decoder layer, the same for a target and a drafter.
fn layer(width: i32) -> [(&'static str, Vec<i32>); 11] {
    [
        ("input_layernorm", vec![width]),
        ("post_attention_layernorm", vec![width]),
        ("self_attn.q_proj", vec![16, width]),
        ("self_attn.k_proj", vec![16, width]),
        ("self_attn.v_proj", vec![16, width]),
        ("self_attn.o_proj", vec![width, 16]),
        ("self_attn.q_norm", vec![8]),
        ("self_attn.k_norm", vec![8]),
        ("mlp.gate_proj", vec![32, width]),
        ("mlp.up_proj", vec![32, width]),
        ("mlp.down_proj", vec![width, 32]),
    ]
}

fn config(width: i32) -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen3", "vocab_size": VOCAB, "hidden_size": width,
        "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
        "num_key_value_heads": 2, "head_dim": 8, "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0, "tie_word_embeddings": false,
    })
}

/// A drafter checkpoint of zeros that borrows the target's table and head.
fn drafter_dir(width: i32) -> tempfile::TempDir {
    let mut shapes = vec![
        ("fc".to_string(), vec![width, width]),
        ("hidden_norm".to_string(), vec![width]),
        ("norm".to_string(), vec![width]),
    ];
    shapes.extend(layer(width).map(|(name, shape)| (format!("layers.0.{name}"), shape)));
    let mut header = serde_json::Map::new();
    let mut end = 0;
    for (name, shape) in shapes {
        let start = end;
        end += 4 * shape.iter().product::<i32>() as usize;
        header.insert(
            format!("{name}.weight"),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let header = serde_json::to_vec(&header).expect("header");
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.resize(file.len() + end, 0);

    let mut config = config(width);
    config["architectures"] = serde_json::json!(["DFlashDraftModel"]);
    config["dflash_config"] = serde_json::json!({"mask_token_id": 7, "target_layer_ids": [0]});
    let dir = tempfile::tempdir().expect("folder");
    std::fs::write(dir.path().join("model.safetensors"), file).expect("weights");
    std::fs::write(dir.path().join("config.json"), config.to_string()).expect("config");
    dir
}

#[test]
fn a_plain_drafter_of_another_width_is_an_error_on_qwen3_and_llama() {
    let qwen3_args: qwen3::ModelArgs = serde_json::from_value(config(WIDTH)).expect("config");
    let qwen3 = Qwen3Model::from_weights(&target_weights(), &qwen3_args).expect("qwen3");
    let llama_args: llama3::ModelArgs = serde_json::from_value(config(WIDTH)).expect("config");
    let llama = Llama3Model::from_weights(&target_weights(), &llama_args).expect("llama");
    let (fitting, other) = (drafter_dir(WIDTH), drafter_dir(WIDTH * 2));
    for target in [&qwen3 as &dyn LanguageModel, &llama as &dyn LanguageModel] {
        let load = |dir: &tempfile::TempDir| {
            load_paired_drafter(dir.path(), target, |_| true, String::new)
        };
        let (_, taps) = load(&fitting).expect("a drafter that fits");
        assert_eq!(taps, [0]);
        let Err(error) = load(&other) else {
            panic!("a drafter of another width must be refused");
        };
        let error = error.to_string();
        assert!(
            error.contains("hidden_size is 32") && error.contains("target's is 16"),
            "{error}"
        );
    }
}
