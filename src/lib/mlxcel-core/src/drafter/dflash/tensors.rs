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

//! The tensors of a self-contained DSpark drafter, checked against its config.
//!
//! [`DFlashDraftModel::from_weights`](super::model::DFlashDraftModel::from_weights)
//! builds its layers from whatever shapes a file holds. A shape the forward
//! cannot use then throws while MLX builds the graph, which ends the process
//! in the middle of a request. A caller that runs a drafter nobody named
//! checks every shape here first.
//!
//! Used by: ACE-Music drafter

use super::config::DFlashConfig;
use crate::weights::{WeightMap, take_float_tensor};

/// Most layers a drafter may declare; the published ones have five. The count
/// sizes lists and caches before a tensor is read.
const MAX_LAYERS: usize = 64;

/// Check that `config` describes a drafter the forward can run, with its own
/// embedding table and full-vocabulary head. Reads no weights.
///
/// # Errors
///
/// Names the field that does not.
pub fn check_dspark_dimensions(config: &DFlashConfig) -> Result<(), String> {
    tensor_shapes(config).map(drop)
}

/// The tensors a DSpark drafter runs, taken out of `weights`. Others, such as
/// the confidence head, are dropped.
///
/// # Errors
///
/// As [`check_dspark_dimensions`], and names the tensor that is missing, not
/// dense floating point, or not of the shape `config` gives it.
pub fn take_dspark_tensors(
    mut weights: WeightMap,
    config: &DFlashConfig,
) -> Result<WeightMap, String> {
    tensor_shapes(config)?
        .into_iter()
        .map(|(name, shape)| {
            let tensor = take_float_tensor(&mut weights, &name, &shape)?;
            Ok((name, tensor))
        })
        .collect()
}

fn tensor_shapes(config: &DFlashConfig) -> Result<Vec<(String, Vec<i32>)>, String> {
    let size = |what: &str, value: Option<usize>| {
        value
            .and_then(|value| i32::try_from(value).ok())
            .filter(|&value| value > 0)
            .ok_or_else(|| format!("config.json gives no usable {what}"))
    };
    let width = size("hidden_size", Some(config.hidden_size))?;
    let inner = size("intermediate_size", Some(config.intermediate_size))?;
    let vocabulary = size("vocab_size", Some(config.vocab_size))?;
    let rank = size("markov_rank", Some(config.markov_rank))?;
    let taps = size(
        "target_layer_ids",
        config
            .target_layer_ids
            .len()
            .checked_mul(config.hidden_size),
    )?;
    let head = size("head_dim", Some(config.head_dim))?;
    let heads = |what: &str, count: usize| size(what, count.checked_mul(config.head_dim));
    let queries = heads("num_attention_heads", config.num_attention_heads)?;
    let keys = heads("num_key_value_heads", config.num_key_value_heads)?;
    if head % 2 != 0 || queries % keys != 0 {
        return Err(format!(
            "config.json gives {} attention heads, {} key and value heads and head_dim {head}, \
             which do not divide",
            config.num_attention_heads, config.num_key_value_heads
        ));
    }
    if !(1..=MAX_LAYERS).contains(&config.num_hidden_layers) {
        return Err(format!(
            "config.json gives {} layers, not 1 to {MAX_LAYERS}",
            config.num_hidden_layers
        ));
    }
    if config.attention_bias {
        return Err("attention_bias is not supported".to_string());
    }
    if config.has_reduced_draft_vocab() {
        return Err("a reduced draft_vocab_size is not supported".to_string());
    }

    let mut shapes = vec![
        ("embed_tokens.weight".to_string(), vec![vocabulary, width]),
        ("lm_head.weight".to_string(), vec![vocabulary, width]),
        (
            "markov_head.markov_w1.weight".to_string(),
            vec![vocabulary, rank],
        ),
        (
            "markov_head.markov_w2.weight".to_string(),
            vec![vocabulary, rank],
        ),
        ("fc.weight".to_string(), vec![width, taps]),
        ("hidden_norm.weight".to_string(), vec![width]),
        ("norm.weight".to_string(), vec![width]),
    ];
    for layer in 0..config.num_hidden_layers {
        for (name, shape) in [
            ("self_attn.q_proj", vec![queries, width]),
            ("self_attn.k_proj", vec![keys, width]),
            ("self_attn.v_proj", vec![keys, width]),
            ("self_attn.o_proj", vec![width, queries]),
            ("self_attn.q_norm", vec![head]),
            ("self_attn.k_norm", vec![head]),
            ("mlp.gate_proj", vec![inner, width]),
            ("mlp.up_proj", vec![inner, width]),
            ("mlp.down_proj", vec![width, inner]),
            ("input_layernorm", vec![width]),
            ("post_attention_layernorm", vec![width]),
        ] {
            shapes.push((format!("layers.{layer}.{name}.weight"), shape));
        }
    }
    Ok(shapes)
}

#[cfg(test)]
#[path = "tensors_tests.rs"]
mod tests;
