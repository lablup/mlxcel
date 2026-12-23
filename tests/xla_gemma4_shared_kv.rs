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

//! Real-IREE gate for the diagnostic K/V readback of a KV-shared model
//! (issue #4248): a Gemma 4 E2B / E4B shared layer owns no cache row, so
//! `read_slot_kv` must return the row of the layer it borrows K/V from.
//!
//! The synthetic checkpoint has the `gemma4-e2b-tiny` asset's config.
//!
//! Ignored in ordinary CI; run with the pinned IREE distribution:
//! `cargo test --release --features xla-iree,test-utils --test xla_gemma4_shared_kv -- --ignored --test-threads=1`.

#![cfg(all(feature = "xla-iree", feature = "test-utils"))]

use std::collections::HashMap;
use std::path::Path;

use mlxcel_xla::IreeRaggedLlama;
use safetensors::{Dtype, tensor::TensorView};
use serde_json::{Value, json};
use tempfile::TempDir;

const E2B_TINY: &str = include_str!("../src/lib/mlxcel-xla/assets/gemma4-e2b-tiny/config.json");
const CAPACITY: usize = 16;
const PROMPT: [i32; 5] = [2, 7, 4, 9, 3];

/// Pseudo-random values in `[-scale, scale]` from a per-`seed` xorshift stream.
fn values(elements: usize, seed: usize, scale: f32) -> Vec<f32> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (seed as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (0..elements)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (2.0 * unit - 1.0) * scale
        })
        .collect()
}

/// The asset's config stretched to `layers` alternating sliding / full layers,
/// of which the last `layers - 2` share K/V.
fn stretched(layers: usize) -> Value {
    let mut config: Value = serde_json::from_str(E2B_TINY).expect("asset config");
    let text = &mut config["text_config"];
    text["num_hidden_layers"] = json!(layers);
    text["num_kv_shared_layers"] = json!(layers - 2);
    text["layer_types"] = (0..layers)
        .map(|layer| ["sliding_attention", "full_attention"][layer % 2])
        .collect();
    config
}

fn create_checkpoint(config: &Value) -> TempDir {
    let dir = tempfile::tempdir().expect("temporary model directory");
    std::fs::write(dir.path().join("config.json"), config.to_string()).expect("model config");
    let text = &config["text_config"];
    let dim = |key: &str| text[key].as_u64().expect("integer config field") as usize;
    let (hidden, layers, vocab) = (
        dim("hidden_size"),
        dim("num_hidden_layers"),
        dim("vocab_size"),
    );
    let (heads, kv_heads) = (dim("num_attention_heads"), dim("num_key_value_heads"));
    let (ple, ple_vocab) = (
        dim("hidden_size_per_layer_input"),
        dim("vocab_size_per_layer_input"),
    );
    let shared_from = layers - dim("num_kv_shared_layers");

    let mut tensors: Vec<(String, Vec<usize>)> = vec![
        ("embed_tokens.weight".into(), vec![vocab, hidden]),
        (
            "embed_tokens_per_layer.weight".into(),
            vec![ple_vocab, layers * ple],
        ),
        (
            "per_layer_model_projection.weight".into(),
            vec![layers * ple, hidden],
        ),
        ("per_layer_projection_norm.weight".into(), vec![ple]),
        ("norm.weight".into(), vec![hidden]),
    ];
    for layer in 0..layers {
        let head_dim = if text["layer_types"][layer] == "full_attention" {
            dim("global_head_dim")
        } else {
            dim("head_dim")
        };
        let shared = layer >= shared_from;
        // `use_double_wide_mlp` widens the KV-shared layers.
        let inter = dim("intermediate_size") * if shared { 2 } else { 1 };
        let mut add = |name: &str, shape: &[usize]| {
            tensors.push((format!("layers.{layer}.{name}"), shape.to_vec()));
        };
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "post_per_layer_input_norm",
        ] {
            add(&format!("{norm}.weight"), &[hidden]);
        }
        add("layer_scalar", &[1]);
        add("mlp.gate_proj.weight", &[inter, hidden]);
        add("mlp.up_proj.weight", &[inter, hidden]);
        add("mlp.down_proj.weight", &[hidden, inter]);
        add("per_layer_input_gate.weight", &[ple, hidden]);
        add("per_layer_projection.weight", &[hidden, ple]);
        add("self_attn.q_proj.weight", &[heads * head_dim, hidden]);
        add("self_attn.o_proj.weight", &[hidden, heads * head_dim]);
        add("self_attn.q_norm.weight", &[head_dim]);
        if !shared {
            add("self_attn.k_proj.weight", &[kv_heads * head_dim, hidden]);
            add("self_attn.v_proj.weight", &[kv_heads * head_dim, hidden]);
            add("self_attn.k_norm.weight", &[head_dim]);
        }
    }
    let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .into_iter()
        .enumerate()
        .map(|(seed, (name, shape))| {
            let mut data = values(shape.iter().product(), seed + 1, 0.5);
            if shape.len() == 1 {
                // Norm weights and layer scalars stay near one.
                data.iter_mut()
                    .for_each(|value| *value = 1.0 + *value / 4.0);
            }
            let data = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            (format!("language_model.model.{name}"), shape, data)
        })
        .collect();
    let views: HashMap<&str, TensorView<'_>> = bytes
        .iter()
        .map(|(name, shape, data)| {
            let view = TensorView::new(Dtype::F32, shape.clone(), data).expect("tensor view");
            (name.as_str(), view)
        })
        .collect();
    safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
        .expect("model weights");
    dir
}

fn device() -> String {
    std::env::var("MLXCEL_XLA_DEVICE").unwrap_or_else(|_| "local-task".to_string())
}

/// Prefill `prompt` into slot 1 and return each layer's K then V slice at the
/// last prompt position.
fn slot_kv(engine: &mut IreeRaggedLlama, prompt: &[i32], width: usize) -> Vec<Vec<f32>> {
    engine
        .prefill_slot_logits(1, prompt)
        .expect("token prefill of slot 1");
    let kv = engine
        .read_slot_kv(1, prompt.len() - 1, width)
        .expect("read every layer's K/V");
    kv.chunks(2 * width).map(<[f32]>::to_vec).collect()
}

fn load(model: &Path, capacity: usize) -> IreeRaggedLlama {
    IreeRaggedLlama::load(model, &device(), 4, capacity).expect("load the ragged engine")
}

/// The asset itself (layers 2 and 3 share), and the same layers repeated until
/// layer 20 exists, so a row index far past the cache's two rows is covered.
#[test]
#[ignore = "requires the pinned IREE distribution and compiler"]
fn a_shared_layer_returns_its_source_layers_rows() {
    let asset: Value = serde_json::from_str(E2B_TINY).expect("asset config");
    assert_eq!(stretched(4), asset, "four layers are the asset");
    for layers in [4, 22] {
        let model = create_checkpoint(&stretched(layers));
        let mut engine = load(model.path(), CAPACITY);
        let kv = slot_kv(&mut engine, &PROMPT, 4);
        assert_eq!(kv.len(), layers);
        for (own, other) in [(0, 1), (1, 0)] {
            assert!(kv[own].iter().all(|value| value.is_finite()));
            assert!(kv[own].iter().any(|&value| value != 0.0), "row {own}");
            assert_ne!(kv[own], kv[other], "the two source rows differ");
        }
        for layer in 2..layers {
            assert_eq!(kv[layer], kv[layer % 2], "layer {layer} of {layers}");
        }
    }
}

#[test]
#[ignore = "requires the pinned IREE distribution and compiler"]
fn an_unreadable_slice_is_refused() {
    let model = create_checkpoint(&stretched(4));
    let mut engine = load(model.path(), CAPACITY);
    assert!(engine.read_slot_kv(0, 0, 4).is_err(), "nothing prefilled");
    slot_kv(&mut engine, &PROMPT, 4);
    assert!(engine.read_slot_kv(0, 0, 4).is_err(), "another slot");
    assert!(engine.read_slot_kv(1, CAPACITY, 4).is_err(), "position");
    assert!(engine.read_slot_kv(1, 0, 4096).is_err(), "width");
    assert!(engine.read_slot_kv(1, 0, 0).is_err(), "zero width");
}

/// Gemma 4 E2B: layer 20 (sliding) borrows from 13, layer 19 (full) from 14.
#[test]
#[ignore = "requires models/gemma-4-e2b-it-4bit and an accelerator"]
fn e2b_layer_20_returns_layer_13() {
    let model = Path::new("models/gemma-4-e2b-it-4bit");
    if !model.join("config.json").is_file() {
        eprintln!("skipped: no checkpoint at {}", model.display());
        return;
    }
    let mut engine = load(model, 256);
    let kv = slot_kv(&mut engine, &[2, 818, 5279, 529, 7001, 563], 256);
    assert_eq!(kv.len(), 35);
    assert_eq!(kv[20], kv[13]);
    assert_eq!(kv[19], kv[14]);
    assert_ne!(kv[13], kv[14]);
    assert_ne!(kv[13], kv[12]);
}
