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

//! The text path of the whole audio model, built at tiny widths.

use std::path::PathBuf;

use mlxcel_core::weights::WeightMap;
use serde_json::json;

use super::config::config_tests::checkpoint;
use super::encoder::encoder_tests::{downsampler_weights, tiny_trunk_weights};
use super::{Lfm3AudioConfig, Lfm3AudioModel};
use crate::models::embedding_test_support::Rng;
use crate::models::last_row_logits_harness::last_row_case;
use crate::models::lfm3::lfm3_tests as backbone;

const BACKBONE_HIDDEN: i32 = 16;
const DEPTH_HIDDEN: i32 = 16;
const ENCODER_HIDDEN: i32 = 8;
const CODEBOOKS: i32 = 2;
const CODES: i32 = 5;

fn tiny_config() -> Lfm3AudioConfig {
    let mut root = checkpoint();
    root.as_object_mut().unwrap().remove("quantization");
    root["codebooks"] = json!(CODEBOOKS);
    root["audio_vocab_size"] = json!(CODES);
    root["maskgit_steps"] = json!(1);
    root["lfm"] = backbone::tiny_config();
    root["depthformer"] = backbone::single_full_config();
    root["encoder"]["dim_conv"] = json!(4);
    root["encoder"]["dim_out"] = json!(ENCODER_HIDDEN);
    let trunk = &mut root["encoder"]["lfm"];
    trunk["hidden_size"] = json!(ENCODER_HIDDEN);
    trunk["intermediate_size"] = json!(8);
    trunk["block_auto_adjust_ff_dim"] = json!(false);
    trunk["num_hidden_layers"] = json!(3);
    trunk["num_attention_heads"] = json!(2);
    trunk["num_key_value_heads"] = json!(1);
    Lfm3AudioConfig::parse(&root.to_string()).expect("tiny config")
}

fn tiny_model() -> Lfm3AudioModel {
    let mut weights: WeightMap = backbone::weights(true);
    weights.extend(downsampler_weights());
    for (key, value) in tiny_trunk_weights() {
        let rest = key.strip_prefix("model.").unwrap();
        weights.insert(format!("audio_tower.lfm.{rest}"), value);
    }
    for (key, value) in backbone::single_full_weights() {
        if let Some(rest) = key.strip_prefix("model.") {
            weights.insert(format!("depth_decoder.model.{rest}"), value);
        }
    }
    let mut rng = Rng::new(3214);
    let mut add = |name: &str, shape: &[i32]| {
        weights.insert(name.to_string(), rng.tensor(shape, 0.5));
    };
    add("audio_projector.layer_norm.weight", &[ENCODER_HIDDEN]);
    add("audio_projector.layer_norm.bias", &[ENCODER_HIDDEN]);
    add(
        "audio_projector.linear_1.weight",
        &[BACKBONE_HIDDEN, ENCODER_HIDDEN],
    );
    add(
        "audio_projector.linear_2.weight",
        &[BACKBONE_HIDDEN, BACKBONE_HIDDEN],
    );
    add(
        "codebook_embedding.weight",
        &[CODEBOOKS * CODES, BACKBONE_HIDDEN],
    );
    add(
        "depth_decoder.depth_linear.weight",
        &[CODEBOOKS * DEPTH_HIDDEN, BACKBONE_HIDDEN],
    );
    add("depth_decoder.mask_embedding", &[DEPTH_HIDDEN]);
    for k in 0..CODEBOOKS {
        let prefix = format!("depth_decoder.depth_embeddings.{k}");
        add(
            &format!("{prefix}.embedding.weight"),
            &[CODES, DEPTH_HIDDEN],
        );
        add(&format!("{prefix}.embedding_norm.weight"), &[DEPTH_HIDDEN]);
    }
    Lfm3AudioModel::from_weights(tiny_config(), weights, PathBuf::new()).expect("tiny model")
}

last_row_case!(
    lfm3_audio_last_row_logits_match_the_full_forward,
    tiny_model,
    embeddings
);
