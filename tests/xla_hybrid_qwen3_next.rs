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

//! Real-IREE gate for a tiny synthetic Qwen3-Next hybrid (epic #564, issue
//! #3353): three GatedDeltaNet layers and one gated full-attention layer, with a
//! softmax-routed MoE (four experts plus a gated shared expert) on the odd
//! layers and a dense SwiGLU MLP on the even ones.
//!
//! Every batched stream from the continuous-batching engine must equal the
//! request's single-sequence reference (`IreeLlama`, the CLI path), which proves
//! the delta/convs state is carried per slot and the ragged graph agrees with the
//! single-sequence graph. The checkpoint matches `spike/openxla/qwen3_next_fixture.py`
//! (the fixture the HF fp32 oracle in `qwen3_next_oracle.py` reads), so the same
//! model is used for the token-exact and reference-exact gates.
//!
//! Ignored in ordinary CI; run with the pinned IREE distribution:
//! `cargo test --release --features xla-iree,test-utils --test xla_hybrid_qwen3_next -- --ignored`.

#![cfg(all(feature = "xla-iree", feature = "test-utils"))]

use std::collections::HashMap;

use mlxcel_xla::{EngineEvent, SampleParams, XlaBatchEngine, XlaReferenceEngine};
use safetensors::{Dtype, tensor::TensorView};
use tempfile::TempDir;

const CAPACITY: usize = 64;
const B: usize = 4;
const HIDDEN: usize = 16;
const VOCAB: usize = 32;
const LAYERS: usize = 4;
const N_Q: usize = 4;
const N_KV: usize = 2;
const HEAD_DIM: usize = 8;
const INTER: usize = 24;
const HK: usize = 2;
const HV: usize = 4;
const DK: usize = 8;
const DV: usize = 8;
const KERNEL: usize = 4;
const KEY_DIM: usize = HK * DK;
const VALUE_DIM: usize = HV * DV;
const CONV_DIM: usize = 2 * KEY_DIM + VALUE_DIM;
const EXPERTS: usize = 4;
const EXPERT_INTER: usize = 12;
const SHARED_INTER: usize = 20;
const EOS: i32 = 31;

/// Distinct prompts of different lengths; the EOS id never appears in them.
const PROMPTS: [&[i32]; 6] = [
    &[3, 17, 5, 29, 11, 8],
    &[21, 4, 4, 19, 2],
    &[9],
    &[14, 1, 27, 6, 6, 12, 25, 7, 18],
    &[2, 30, 13],
    &[22, 5, 16, 16, 9, 1, 3],
];

struct TinyModel {
    dir: TempDir,
}

impl TinyModel {
    fn path(&self) -> &std::path::Path {
        self.dir.path()
    }
}

fn deterministic_values(elements: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..elements)
        .map(|index| ((((index * 7 + seed * 13) % 31) as f32) - 15.0) / 15.0 * scale)
        .collect()
}

fn ranged_values(elements: usize, seed: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..elements)
        .map(|index| lo + (hi - lo) * (((index * 5 + seed * 3) % 11) as f32 / 10.0))
        .collect()
}

fn create_tiny_qwen3_next() -> TinyModel {
    let dir = tempfile::tempdir().expect("temporary model directory");
    std::fs::write(
        dir.path().join("config.json"),
        format!(
            r#"{{"model_type":"qwen3_next","hidden_size":{HIDDEN},"num_hidden_layers":{LAYERS},
            "intermediate_size":{INTER},"num_attention_heads":{N_Q},"num_key_value_heads":{N_KV},
            "head_dim":{HEAD_DIM},"vocab_size":{VOCAB},"max_position_embeddings":32,
            "rms_norm_eps":1e-5,"hidden_act":"silu","attention_bias":false,
            "tie_word_embeddings":true,"eos_token_id":{EOS},
            "linear_num_key_heads":{HK},"linear_num_value_heads":{HV},
            "linear_key_head_dim":{DK},"linear_value_head_dim":{DV},
            "linear_conv_kernel_dim":{KERNEL},"num_experts":{EXPERTS},
            "num_experts_per_tok":2,"decoder_sparse_step":2,
            "moe_intermediate_size":{EXPERT_INTER},"shared_expert_intermediate_size":{SHARED_INTER},
            "norm_topk_prob":true,"mlp_only_layers":[],
            "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
            "rope_parameters":{{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0.5}}}}"#
        ),
    )
    .expect("model config");

    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![VOCAB, HIDDEN],
            deterministic_values(VOCAB * HIDDEN, 1, 0.8),
        ),
        (
            "model.norm.weight".into(),
            vec![HIDDEN],
            ranged_values(HIDDEN, 2, 0.6, 1.4),
        ),
    ];
    for layer in 0..LAYERS {
        let p = format!("model.layers.{layer}.");
        let s = 10 * (layer + 1);
        tensors.push((
            format!("{p}input_layernorm.weight"),
            vec![HIDDEN],
            ranged_values(HIDDEN, s, 0.6, 1.4),
        ));
        tensors.push((
            format!("{p}post_attention_layernorm.weight"),
            vec![HIDDEN],
            ranged_values(HIDDEN, s + 1, 0.6, 1.4),
        ));
        if layer == 3 {
            tensors.extend([
                (
                    format!("{p}self_attn.q_proj.weight"),
                    vec![N_Q * 2 * HEAD_DIM, HIDDEN],
                    deterministic_values(N_Q * 2 * HEAD_DIM * HIDDEN, s + 2, 0.3),
                ),
                (
                    format!("{p}self_attn.k_proj.weight"),
                    vec![N_KV * HEAD_DIM, HIDDEN],
                    deterministic_values(N_KV * HEAD_DIM * HIDDEN, s + 3, 0.3),
                ),
                (
                    format!("{p}self_attn.v_proj.weight"),
                    vec![N_KV * HEAD_DIM, HIDDEN],
                    deterministic_values(N_KV * HEAD_DIM * HIDDEN, s + 4, 0.3),
                ),
                (
                    format!("{p}self_attn.o_proj.weight"),
                    vec![HIDDEN, N_Q * HEAD_DIM],
                    deterministic_values(HIDDEN * N_Q * HEAD_DIM, s + 5, 0.3),
                ),
                (
                    format!("{p}self_attn.q_norm.weight"),
                    vec![HEAD_DIM],
                    ranged_values(HEAD_DIM, s + 6, 0.6, 1.4),
                ),
                (
                    format!("{p}self_attn.k_norm.weight"),
                    vec![HEAD_DIM],
                    ranged_values(HEAD_DIM, s + 7, 0.6, 1.4),
                ),
            ]);
        } else {
            tensors.extend([
                (
                    format!("{p}linear_attn.in_proj_qkvz.weight"),
                    vec![2 * KEY_DIM + 2 * VALUE_DIM, HIDDEN],
                    deterministic_values((2 * KEY_DIM + 2 * VALUE_DIM) * HIDDEN, s + 2, 0.35),
                ),
                (
                    format!("{p}linear_attn.in_proj_ba.weight"),
                    vec![2 * HV, HIDDEN],
                    deterministic_values(2 * HV * HIDDEN, s + 3, 0.35),
                ),
                (
                    format!("{p}linear_attn.conv1d.weight"),
                    vec![CONV_DIM, 1, KERNEL],
                    deterministic_values(CONV_DIM * KERNEL, s + 4, 0.6),
                ),
                (
                    format!("{p}linear_attn.dt_bias"),
                    vec![HV],
                    ranged_values(HV, s + 5, 0.05, 0.4),
                ),
                (
                    format!("{p}linear_attn.A_log"),
                    vec![HV],
                    ranged_values(HV, s + 6, 0.2, 1.5),
                ),
                (
                    format!("{p}linear_attn.norm.weight"),
                    vec![DV],
                    ranged_values(DV, s + 7, 0.6, 1.4),
                ),
                (
                    format!("{p}linear_attn.out_proj.weight"),
                    vec![HIDDEN, VALUE_DIM],
                    deterministic_values(HIDDEN * VALUE_DIM, s + 8, 0.35),
                ),
            ]);
        }
        if layer == 1 || layer == 3 {
            tensors.extend([
                (
                    format!("{p}mlp.gate.weight"),
                    vec![EXPERTS, HIDDEN],
                    deterministic_values(EXPERTS * HIDDEN, s + 12, 0.25),
                ),
                (
                    format!("{p}mlp.switch_mlp.gate_proj.weight"),
                    vec![EXPERTS, EXPERT_INTER, HIDDEN],
                    deterministic_values(EXPERTS * EXPERT_INTER * HIDDEN, s + 9, 0.2),
                ),
                (
                    format!("{p}mlp.switch_mlp.up_proj.weight"),
                    vec![EXPERTS, EXPERT_INTER, HIDDEN],
                    deterministic_values(EXPERTS * EXPERT_INTER * HIDDEN, s + 10, 0.2),
                ),
                (
                    format!("{p}mlp.switch_mlp.down_proj.weight"),
                    vec![EXPERTS, HIDDEN, EXPERT_INTER],
                    deterministic_values(EXPERTS * HIDDEN * EXPERT_INTER, s + 11, 0.2),
                ),
                (
                    format!("{p}mlp.shared_expert.gate_proj.weight"),
                    vec![SHARED_INTER, HIDDEN],
                    deterministic_values(SHARED_INTER * HIDDEN, s + 13, 0.2),
                ),
                (
                    format!("{p}mlp.shared_expert.up_proj.weight"),
                    vec![SHARED_INTER, HIDDEN],
                    deterministic_values(SHARED_INTER * HIDDEN, s + 14, 0.2),
                ),
                (
                    format!("{p}mlp.shared_expert.down_proj.weight"),
                    vec![HIDDEN, SHARED_INTER],
                    deterministic_values(HIDDEN * SHARED_INTER, s + 15, 0.2),
                ),
                (
                    format!("{p}mlp.shared_expert_gate.weight"),
                    vec![1, HIDDEN],
                    deterministic_values(HIDDEN, s + 16, 0.25),
                ),
            ]);
        } else {
            tensors.extend([
                (
                    format!("{p}mlp.gate_proj.weight"),
                    vec![INTER, HIDDEN],
                    deterministic_values(INTER * HIDDEN, s + 9, 0.25),
                ),
                (
                    format!("{p}mlp.up_proj.weight"),
                    vec![INTER, HIDDEN],
                    deterministic_values(INTER * HIDDEN, s + 10, 0.25),
                ),
                (
                    format!("{p}mlp.down_proj.weight"),
                    vec![HIDDEN, INTER],
                    deterministic_values(HIDDEN * INTER, s + 11, 0.25),
                ),
            ]);
        }
    }

    let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .into_iter()
        .map(|(name, shape, values)| {
            assert_eq!(values.len(), shape.iter().product::<usize>(), "{name}");
            let raw = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            (name, shape, raw)
        })
        .collect();
    let views = bytes
        .iter()
        .map(|(name, shape, raw)| {
            (
                name.as_str(),
                TensorView::new(Dtype::F32, shape.clone(), raw).expect("valid tensor view"),
            )
        })
        .collect::<HashMap<_, _>>();
    safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
        .expect("model weights");
    TinyModel { dir }
}

fn device() -> String {
    std::env::var("MLXCEL_XLA_DEVICE").unwrap_or_else(|_| "local-task".to_string())
}

/// The single-sequence reference stream (the CLI's `IreeLlama` path) for each
/// `(prompt, budget)`.
fn references(model: &TinyModel, requests: &[(&[i32], usize)], eos: &[i32]) -> Vec<Vec<i32>> {
    let mut reference =
        XlaReferenceEngine::load_with_context_capacity(model.path(), &device(), CAPACITY)
            .expect("load the reference engine");
    requests
        .iter()
        .map(|(prompt, cap)| reference.generate(prompt, *cap, eos).expect("reference"))
        .collect()
}

/// Drive `requests` through the batch engine to completion; the per-request
/// token streams in submission order.
fn run_batch(engine: &mut XlaBatchEngine, requests: &[(&[i32], usize)]) -> Vec<Vec<i32>> {
    let ids: Vec<u64> = requests
        .iter()
        .map(|(prompt, cap)| {
            engine
                .submit(prompt, *cap, SampleParams::greedy())
                .expect("submit")
        })
        .collect();
    let mut streams: HashMap<u64, Vec<i32>> = HashMap::new();
    let mut steps = 0;
    while !engine.is_idle() {
        steps += 1;
        assert!(steps < 512, "engine exceeded the safety step cap");
        for event in engine.pump().expect("pump") {
            if let EngineEvent::Token { req_id, token } = event {
                streams.entry(req_id).or_default().push(token);
            }
        }
    }
    ids.iter()
        .map(|id| streams.remove(id).unwrap_or_default())
        .collect()
}

/// More requests than slots: each batched stream must equal its own
/// single-sequence reference, so the delta/conv state is per slot and no row
/// disturbs another.
#[test]
#[ignore = "requires the pinned IREE distribution and compiler"]
fn qwen3_next_batched_streams_match_the_single_sequence_reference() {
    let model = create_tiny_qwen3_next();
    let requests: Vec<(&[i32], usize)> = PROMPTS
        .iter()
        .enumerate()
        .map(|(i, prompt)| (*prompt, 3 + (i * 5) % 11))
        .collect();
    assert!(requests.len() > B, "the workload must recycle slots");
    let mut engine =
        XlaBatchEngine::load_with_context_capacity(model.path(), B, &device(), CAPACITY)
            .expect("load the batch engine");
    let eos = engine.eos_token_ids().to_vec();
    let want = references(&model, &requests, &eos);
    let got = run_batch(&mut engine, &requests);
    for (i, (want, got)) in want.iter().zip(&got).enumerate() {
        assert_eq!(
            want, got,
            "request {i} diverged from its single-sequence reference"
        );
    }
}
