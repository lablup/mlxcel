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
//! A tiny random-weight drafter for the tiny loop model, as a checkpoint
//! folder holds it.

use mlxcel_core::dtype;
use mlxcel_core::weights::WeightMap;
use serde_json::{Value, json};

use crate::models::ace_music_loop::test_support::{HIDDEN, save};

/// Width of the Markov factors.
const RANK: i32 = 8;

/// The config of a drafter for the tiny loop model over `vocabulary` tokens.
pub(in crate::musicgen::ace_music) fn config(vocabulary: i32) -> Value {
    json!({
        "architectures": ["Qwen3DSparkModel"],
        "model_type": "qwen3",
        "block_size": 8,
        "hidden_size": HIDDEN,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "layer_types": ["full_attention"],
        "markov_head_type": "vanilla",
        "markov_rank": RANK,
        "mask_token_id": 7,
        "num_target_layers": 32,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10_000_000.0, "rope_type": "default"},
        "target_layer_ids": [1, 6, 23, 26, 29],
        "target_layer_ids_by_depth": {
            "1": [1, 6, 15, 18, 21],
            "2": [1, 6, 23, 26, 29],
            "3": [1, 6, 31, 34, 37],
        },
        "tie_word_embeddings": false,
        "vocab_size": vocabulary,
    })
}

pub(super) struct Drafter {
    pub config: Value,
    pub weights: WeightMap,
}

impl Drafter {
    /// A drafter over `vocabulary` tokens. `seed` decides its weights.
    pub(super) fn new(vocabulary: i32, seed: u64) -> Self {
        let mut weights = WeightMap::new();
        let mut key = seed * 1000;
        let mut matrix = |name: &str, rows: i32, columns: i32| {
            key += 1;
            let key = mlxcel_core::random_key(key);
            // SAFETY: `key` is a live array for the whole call.
            let values =
                unsafe { mlxcel_core::random_normal(&[rows, columns], dtype::FLOAT32, &*key) };
            let values = mlxcel_core::multiply_scalar(&values, 1.0 / (columns as f32).sqrt());
            weights.insert(
                format!("{name}.weight"),
                mlxcel_core::astype(&values, dtype::BFLOAT16),
            );
        };
        matrix("embed_tokens", vocabulary, HIDDEN);
        matrix("lm_head", vocabulary, HIDDEN);
        matrix("markov_head.markov_w1", vocabulary, RANK);
        matrix("markov_head.markov_w2", vocabulary, RANK);
        matrix("fc", HIDDEN, 5 * HIDDEN);
        for (name, rows, columns) in [
            ("self_attn.q_proj", 16, HIDDEN),
            ("self_attn.k_proj", 8, HIDDEN),
            ("self_attn.v_proj", 8, HIDDEN),
            ("self_attn.o_proj", HIDDEN, 16),
            ("mlp.gate_proj", 32, HIDDEN),
            ("mlp.up_proj", 32, HIDDEN),
            ("mlp.down_proj", HIDDEN, 32),
        ] {
            matrix(&format!("layers.0.{name}"), rows, columns);
        }
        for (name, width) in [
            ("hidden_norm", HIDDEN),
            ("norm", HIDDEN),
            ("layers.0.input_layernorm", HIDDEN),
            ("layers.0.post_attention_layernorm", HIDDEN),
            ("layers.0.self_attn.q_norm", 8),
            ("layers.0.self_attn.k_norm", 8),
        ] {
            weights.insert(
                format!("{name}.weight"),
                mlxcel_core::ones(&[width], dtype::BFLOAT16),
            );
        }
        Self {
            config: config(vocabulary),
            weights,
        }
    }

    pub(super) fn write(&self) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("temp dir");
        std::fs::write(dir.path().join("config.json"), self.config.to_string()).expect("config");
        save(&dir.path().join("model.safetensors"), &self.weights);
        dir
    }
}
