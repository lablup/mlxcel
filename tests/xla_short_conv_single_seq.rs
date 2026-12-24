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

//! Real-IREE gate for the LFM2 short-conv state handoff (issue #4200): the
//! conv tail a prefill returns is imported into the decode module through
//! `@state_import`, so a prompt prefix plus decode steps must agree token for
//! token with a full-prompt prefill.
//!
//! The checkpoint is a synthetic three-layer LFM2 (conv, attention, conv) with
//! its conv weights in the MLX `[C, K, 1]` layout. The HF fp32 oracle for a
//! real checkpoint is `scripts/xla/validate_arch.sh`.
//!
//! Ignored by a plain `cargo test`. The `xla-compile` CI job runs it on
//! `local-task` (#4247); locally, run with the pinned IREE distribution:
//! `cargo test --profile test-fast --features xla-iree,test-utils --test xla_short_conv_single_seq -- --ignored`.

// `IreeLlama` and its test hooks are exported only under `test-support`, which
// the root `test-utils` feature enables.
#![cfg(all(feature = "xla-iree", feature = "test-utils"))]

use std::collections::HashMap;

use mlxcel_xla::{IreeLlama, XlaReferenceEngine};
use safetensors::{Dtype, tensor::TensorView};
use tempfile::TempDir;

const CAPACITY: usize = 24;
const HIDDEN: usize = 16;
const VOCAB: usize = 32;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = HIDDEN / HEADS;
const KERNEL: usize = 3;
// `block_ff_dim` 48, auto-adjusted to 2 * 48 / 3 = 32.
const FFN: usize = 32;
const NEW_TOKENS: usize = 8;
const ATTENTION_LAYER: usize = 1;
const LAYERS: usize = 3;

/// Pseudo-random values in `[-scale, scale]` from a per-`seed` xorshift
/// stream, so the synthetic layers mix history instead of mapping each token
/// to a fixed successor.
fn deterministic_values(elements: usize, seed: usize, scale: f32) -> Vec<f32> {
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

/// Values in `[lo, hi]`, varied by `seed`.
fn ranged_values(elements: usize, seed: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..elements)
        .map(|index| lo + (hi - lo) * (((index * 5 + seed * 3) % 11) as f32 / 10.0))
        .collect()
}

fn create_tiny_lfm2() -> TempDir {
    let dir = tempfile::tempdir().expect("temporary model directory");
    std::fs::write(
        dir.path().join("config.json"),
        format!(
            r#"{{"model_type":"lfm2","hidden_size":{HIDDEN},"num_hidden_layers":{LAYERS},"vocab_size":{VOCAB},"num_attention_heads":{HEADS},"num_key_value_heads":{KV_HEADS},"block_ff_dim":48,"block_auto_adjust_ff_dim":true,"block_ffn_dim_multiplier":1.0,"block_multiple_of":8,"conv_L_cache":{KERNEL},"conv_bias":false,"full_attn_idxs":[{ATTENTION_LAYER}],"norm_eps":1e-5,"rope_theta":1000000.0,"tie_embedding":true,"eos_token_id":0}}"#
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
            "model.embedding_norm.weight".into(),
            vec![HIDDEN],
            ranged_values(HIDDEN, 2, 0.6, 1.4),
        ),
    ];
    for layer in 0..LAYERS {
        let p = format!("model.layers.{layer}.");
        let seed = 10 * (layer + 1);
        let mut add = |name: &str, shape: &[usize], values: Vec<f32>| {
            assert_eq!(values.len(), shape.iter().product::<usize>());
            tensors.push((format!("{p}{name}"), shape.to_vec(), values));
        };
        add(
            "operator_norm.weight",
            &[HIDDEN],
            ranged_values(HIDDEN, seed, 0.6, 1.4),
        );
        add(
            "ffn_norm.weight",
            &[HIDDEN],
            ranged_values(HIDDEN, seed + 1, 0.6, 1.4),
        );
        add(
            "feed_forward.w1.weight",
            &[FFN, HIDDEN],
            deterministic_values(FFN * HIDDEN, seed + 2, 0.5),
        );
        add(
            "feed_forward.w3.weight",
            &[FFN, HIDDEN],
            deterministic_values(FFN * HIDDEN, seed + 3, 0.5),
        );
        add(
            "feed_forward.w2.weight",
            &[HIDDEN, FFN],
            deterministic_values(HIDDEN * FFN, seed + 4, 0.4),
        );
        if layer == ATTENTION_LAYER {
            let (q, kv) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
            add(
                "self_attn.q_proj.weight",
                &[q, HIDDEN],
                deterministic_values(q * HIDDEN, seed + 5, 0.5),
            );
            add(
                "self_attn.k_proj.weight",
                &[kv, HIDDEN],
                deterministic_values(kv * HIDDEN, seed + 6, 0.5),
            );
            add(
                "self_attn.v_proj.weight",
                &[kv, HIDDEN],
                deterministic_values(kv * HIDDEN, seed + 7, 0.5),
            );
            add(
                "self_attn.out_proj.weight",
                &[HIDDEN, q],
                deterministic_values(HIDDEN * q, seed + 8, 0.4),
            );
            add(
                "self_attn.q_layernorm.weight",
                &[HEAD_DIM],
                ranged_values(HEAD_DIM, seed + 9, 0.6, 1.4),
            );
            add(
                "self_attn.k_layernorm.weight",
                &[HEAD_DIM],
                ranged_values(HEAD_DIM, seed + 10, 0.6, 1.4),
            );
        } else {
            add(
                "conv.in_proj.weight",
                &[3 * HIDDEN, HIDDEN],
                deterministic_values(3 * HIDDEN * HIDDEN, seed + 5, 0.6),
            );
            add(
                "conv.conv.weight",
                &[HIDDEN, KERNEL, 1],
                deterministic_values(HIDDEN * KERNEL, seed + 6, 0.8),
            );
            add(
                "conv.out_proj.weight",
                &[HIDDEN, HIDDEN],
                deterministic_values(HIDDEN * HIDDEN, seed + 7, 0.5),
            );
        }
    }
    let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .into_iter()
        .map(|(name, shape, values)| {
            let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            (name, shape, data)
        })
        .collect();
    let views = bytes
        .iter()
        .map(|(name, shape, data)| {
            (
                name.as_str(),
                TensorView::new(Dtype::F32, shape.clone(), data).expect("valid tensor view"),
            )
        })
        .collect::<HashMap<_, _>>();
    safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
        .expect("model weights");
    dir
}

fn device() -> String {
    std::env::var("MLXCEL_XLA_DEVICE").unwrap_or_else(|_| "local-task".to_string())
}

/// Prefill `prompt[..split]`, feed the rest of the prompt through decode, then
/// continue greedily, so the conv tail crosses the prefill to decode boundary
/// after `split` tokens.
fn split_route(
    engine: &mut IreeLlama,
    prompt: &[i32],
    split: usize,
    new_tokens: usize,
) -> Vec<i32> {
    let mut next = engine
        .prefill_first(&prompt[..split])
        .expect("prefix prefill");
    for (position, &token) in prompt.iter().enumerate().skip(split) {
        next = engine
            .decode(token, position as i32)
            .expect("decode a prompt token");
    }
    let mut out = vec![next];
    let mut position = prompt.len() as i32;
    while out.len() < new_tokens {
        next = engine.decode(next, position).expect("greedy decode");
        position += 1;
        out.push(next);
    }
    out
}

const PROMPT_A: [i32; 6] = [3, 17, 5, 29, 11, 8];
const PROMPT_B: [i32; 5] = [21, 4, 4, 19, 2];

#[test]
#[ignore = "requires the pinned IREE distribution and compiler"]
fn short_conv_prefill_then_decode_equals_a_full_prefill() {
    let model = create_tiny_lfm2();
    let mut reference =
        XlaReferenceEngine::load_with_context_capacity(model.path(), &device(), CAPACITY)
            .expect("load the reference engine");
    let mut engine =
        IreeLlama::load(model.path(), &device(), CAPACITY).expect("load the IREE engine");
    for prompt in [&PROMPT_A[..], &PROMPT_B[..]] {
        let full = reference
            .generate(prompt, NEW_TOKENS, &[])
            .expect("full-prompt prefill route");
        // One prompt token (shorter than the K-1 tail), a mid split, and every
        // prompt token but the last.
        for split in [1, 2, prompt.len() - 1] {
            assert_eq!(
                split_route(&mut engine, prompt, split, NEW_TOKENS),
                full,
                "prefill of {split} tokens + decodes vs full prefill"
            );
        }
    }
    // The agreement is only meaningful if the output depends on history the
    // conv tail carries: a prompt's continuation changes with a prefix.
    let pairs: [(&[i32], &[i32]); 3] = [
        (&PROMPT_A, &PROMPT_B),
        (&PROMPT_B, &PROMPT_A),
        (&PROMPT_A[3..], &PROMPT_B[2..]),
    ];
    let sensitive = pairs.iter().any(|(prefix, prompt)| {
        let joined = [*prefix, *prompt].concat();
        let continued = reference
            .generate(&joined, NEW_TOKENS, &[])
            .expect("joined prompt");
        let alone = reference
            .generate(prompt, NEW_TOKENS, &[])
            .expect("prompt alone");
        continued != alone
    });
    assert!(sensitive, "the synthetic model must be history-sensitive");
}
