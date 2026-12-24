// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Synthesize a tiny Kimi-Linear checkpoint and record its MLX-eager greedy
//! continuation (issue #3354).
//!
//! HF's `modeling_kimi_linear.py` cannot run on CPU (its chunked KDA kernel is
//! a CUDA extension), so the OpenXLA token-exactness oracle for Kimi-Linear is
//! mlxcel's own MLX eager model, as the issue's "families whose HF modeling
//! code cannot run on CPU" decision allows. This example owns both halves of
//! that reference so it is reproducible from the repo alone:
//!
//! 1. write a deterministic, seeded tiny checkpoint (`config.json` plus
//!    `model.safetensors`) in the MLX-converted layout the OpenXLA loader reads;
//! 2. load it back through `KimiLinearModel::from_weights` (the MLX eager
//!    implementation, on the MLX backend this build selects), run a greedy
//!    temperature-0 continuation of `--max-new` tokens with no EOS stop, and
//!    write it in the `oracle_continuation.py` JSON format `xla_oracle_check`
//!    and `xla_batch_bench` consume unchanged.
//!
//! The committed artifacts live in `spike/openxla/kimi_linear_reference/`; the
//! `hip` gate consumes the recorded JSON without rerunning this example.
//!
//! ```bash
//! cargo run --release --example xla_kimi_linear_oracle -- \
//!   --out spike/openxla/kimi_linear_reference
//! ```

use std::collections::HashMap;
use std::path::PathBuf;

use mlxcel::models::kimi_linear::{KimiLinearConfig, KimiLinearModel};
use mlxcel_core::{MlxArray, UniquePtr};

/// The synthetic model's `config.json`, in the field spelling MLX's
/// `KimiLinearConfig` deserializes (and the OpenXLA reader reads).
const CONFIG_JSON: &str = r#"{
  "model_type": "kimi_linear",
  "vocab_size": 128,
  "hidden_size": 32,
  "num_hidden_layers": 4,
  "num_attention_heads": 4,
  "num_key_value_heads": 4,
  "intermediate_size": 64,
  "head_dim": 8,
  "rope_theta": 10000.0,
  "rms_norm_eps": 1e-6,
  "linear_attn_config": {
    "kda_layers": [1, 2, 3],
    "num_heads": 4,
    "head_dim": 16,
    "short_conv_kernel_size": 4
  },
  "num_experts": 8,
  "moe_intermediate_size": 16,
  "kv_lora_rank": 16,
  "qk_nope_head_dim": 8,
  "qk_rope_head_dim": 4,
  "v_head_dim": 8,
  "mla_use_nope": false,
  "num_experts_per_token": 2,
  "num_shared_experts": 0,
  "moe_router_activation_func": "sigmoid",
  "moe_renormalize": true,
  "routed_scaling_factor": 1.0,
  "first_k_dense_replace": 0,
  "moe_layer_freq": 1,
  "use_grouped_topk": true,
  "num_expert_group": 1,
  "topk_group": 1,
  "tie_word_embeddings": true,
  "eos_token_id": null
}"#;

/// A tiny linear congruential generator so the fixture is identical on every
/// machine without a random-number dependency.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // Top 24 bits into [-1, 1).
        ((self.0 >> 40) as f32) / (1u32 << 23) as f32 - 1.0
    }

    fn scaled(&mut self, scale: f32) -> f32 {
        self.next() * scale
    }

    fn positive(&mut self, low: f32, high: f32) -> f32 {
        low + (self.next() * 0.5 + 0.5) * (high - low)
    }
}

/// `(name, shape, values)` for every tensor of the tiny checkpoint, in the
/// MLX-converted layout (flattened `A_log`/`dt_bias`, `q_conv.conv.weight`, the
/// per-head `embed_q`/`unembed_out` pair, stacked `switch_mlp.*`, and the
/// correction bias under `mlp.*`).
fn fixture_tensors() -> Vec<(String, Vec<i32>, Vec<f32>)> {
    let mut rng = Lcg(0x5eed_3354);
    let mut out: Vec<(String, Vec<i32>, Vec<f32>)> = Vec::new();
    let mut put = |name: String, shape: Vec<i32>, f: &mut dyn FnMut(&mut Lcg) -> f32| {
        let count: usize = shape.iter().map(|&d| d as usize).product();
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            values.push(f(&mut rng));
        }
        out.push((name, shape, values));
    };

    let (hidden, vocab) = (32i32, 128i32);
    let (hv, dk) = (4i32, 16i32);
    let proj = hv * dk;
    let (nq, qk_nope, qk_rope, v_head, rank) = (4i32, 8i32, 4i32, 8i32, 16i32);
    let q_head = qk_nope + qk_rope;
    let (n_experts, mi) = (8i32, 16i32);

    put(
        "model.embed_tokens.weight".into(),
        vec![vocab, hidden],
        &mut |r| r.scaled(0.2),
    );
    put("model.norm.weight".into(), vec![hidden], &mut |r| {
        1.0 + r.scaled(0.05)
    });
    for layer in 0..4usize {
        let p = format!("model.layers.{layer}");
        let one = |r: &mut Lcg| 1.0 + r.scaled(0.05);
        put(
            format!("{p}.input_layernorm.weight"),
            vec![hidden],
            &mut one.clone(),
        );
        put(
            format!("{p}.post_attention_layernorm.weight"),
            vec![hidden],
            &mut one.clone(),
        );
        let a = format!("{p}.self_attn");
        if layer < 3 {
            for name in ["q_proj", "k_proj", "v_proj"] {
                put(format!("{a}.{name}.weight"), vec![proj, hidden], &mut |r| {
                    r.scaled(0.12)
                });
            }
            for name in ["q_conv", "k_conv", "v_conv"] {
                put(
                    format!("{a}.{name}.conv.weight"),
                    vec![proj, 4, 1],
                    &mut |r| r.scaled(0.5),
                );
            }
            put(format!("{a}.f_a_proj.weight"), vec![dk, hidden], &mut |r| {
                r.scaled(0.12)
            });
            put(format!("{a}.f_b_proj.weight"), vec![proj, dk], &mut |r| {
                r.scaled(0.12)
            });
            put(format!("{a}.b_proj.weight"), vec![hv, hidden], &mut |r| {
                r.scaled(0.12)
            });
            put(format!("{a}.g_a_proj.weight"), vec![dk, hidden], &mut |r| {
                r.scaled(0.12)
            });
            put(format!("{a}.g_b_proj.weight"), vec![proj, dk], &mut |r| {
                r.scaled(0.12)
            });
            put(format!("{a}.A_log"), vec![hv], &mut |r| {
                r.positive(1.0, 3.0)
            });
            put(format!("{a}.dt_bias"), vec![hv * dk], &mut |r| {
                r.scaled(0.5)
            });
            put(format!("{a}.o_norm.weight"), vec![dk], &mut |r| {
                1.0 + r.scaled(0.05)
            });
            put(format!("{a}.o_proj.weight"), vec![hidden, proj], &mut |r| {
                r.scaled(0.12)
            });
        } else {
            put(
                format!("{a}.q_proj.weight"),
                vec![nq * q_head, hidden],
                &mut |r| r.scaled(0.12),
            );
            put(
                format!("{a}.kv_a_proj_with_mqa.weight"),
                vec![rank + qk_rope, hidden],
                &mut |r| r.scaled(0.12),
            );
            put(format!("{a}.kv_a_layernorm.weight"), vec![rank], &mut |r| {
                1.0 + r.scaled(0.05)
            });
            put(
                format!("{a}.embed_q.weight"),
                vec![nq, rank, qk_nope],
                &mut |r| r.scaled(0.12),
            );
            put(
                format!("{a}.unembed_out.weight"),
                vec![nq, v_head, rank],
                &mut |r| r.scaled(0.12),
            );
            put(
                format!("{a}.o_proj.weight"),
                vec![hidden, nq * v_head],
                &mut |r| r.scaled(0.12),
            );
        }
        let mp = format!("{p}.mlp");
        put(
            format!("{mp}.gate.weight"),
            vec![n_experts, hidden],
            &mut |r| r.scaled(0.2),
        );
        put(
            format!("{mp}.e_score_correction_bias"),
            vec![n_experts],
            &mut |r| r.scaled(0.2),
        );
        put(
            format!("{mp}.switch_mlp.gate_proj.weight"),
            vec![n_experts, mi, hidden],
            &mut |r| r.scaled(0.12),
        );
        put(
            format!("{mp}.switch_mlp.up_proj.weight"),
            vec![n_experts, mi, hidden],
            &mut |r| r.scaled(0.12),
        );
        put(
            format!("{mp}.switch_mlp.down_proj.weight"),
            vec![n_experts, hidden, mi],
            &mut |r| r.scaled(0.12),
        );
    }
    out
}

/// `TensorView`s over the little-endian f32 bytes with the given shapes; both
/// must outlive the returned map.
fn views_with_shapes<'a>(
    bytes: &'a HashMap<String, Vec<u8>>,
    shapes: &HashMap<String, Vec<i32>>,
) -> HashMap<String, safetensors::tensor::TensorView<'a>> {
    bytes
        .iter()
        .map(|(name, data)| {
            let shape = shapes[name].iter().map(|&d| d as usize).collect();
            let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape, data)
                .expect("tensor view");
            (name.clone(), view)
        })
        .collect()
}

fn to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// The divergence gate needs the candidates and scores on both sides.
// Stable sorting preserves the original first-maximum rule for ties.
fn top_five(values: &[f32]) -> (Vec<i32>, Vec<f32>) {
    assert!(values.iter().all(|v| v.is_finite()), "non-finite logits");
    let mut ranked: Vec<_> = values.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("finite logits"));
    ranked
        .into_iter()
        .take(5)
        .map(|(id, score)| (id as i32, score))
        .unzip()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |flag: &str, default: &str| -> String {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
            .unwrap_or_else(|| default.to_string())
    };
    let out = PathBuf::from(arg("--out", "spike/openxla/kimi_linear_reference"));
    let max_new: usize = arg("--max-new", "40").parse().expect("--max-new");
    let prompt_ids: Vec<i32> = arg("--prompt-ids", "1,2,3,4,5,6,7,8")
        .split(',')
        .map(|s| s.trim().parse().expect("prompt id"))
        .collect();
    std::fs::create_dir_all(&out).expect("create out dir");

    let config_text = CONFIG_JSON.trim().to_string();
    std::fs::write(out.join("config.json"), format!("{config_text}\n")).expect("write config");

    let tensors = fixture_tensors();
    let values: HashMap<String, Vec<f32>> = tensors
        .iter()
        .map(|(name, _, values)| (name.clone(), values.clone()))
        .collect();
    // Register the shapes in the deterministic order `fixture_tensors` built.
    let shapes: HashMap<String, Vec<i32>> = tensors
        .into_iter()
        .map(|(name, shape, _)| (name, shape))
        .collect();
    let value_bytes: HashMap<String, Vec<u8>> = values
        .iter()
        .map(|(name, data)| {
            let bytes = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            (name.clone(), bytes)
        })
        .collect();
    let views = views_with_shapes(&value_bytes, &shapes);
    safetensors::serialize_to_file(views, None, &out.join("model.safetensors"))
        .expect("write safetensors");

    // Reload the file so the recorded oracle is provably the committed fixture.
    let bytes = std::fs::read(out.join("model.safetensors")).expect("read safetensors");
    let parsed = safetensors::SafeTensors::deserialize(&bytes).expect("parse safetensors");
    let mut weights: HashMap<String, UniquePtr<MlxArray>> = HashMap::new();
    for (name, view) in parsed.tensors() {
        let shape: Vec<i32> = view.shape().iter().map(|&d| d as i32).collect();
        let data = to_f32(view.data());
        weights.insert(name, mlxcel_core::from_slice_f32(&data, &shape));
    }

    let config: KimiLinearConfig =
        serde_json::from_str(&config_text).expect("config.json deserializes");
    let model = KimiLinearModel::from_weights(&weights, &config).expect("model loads on MLX");

    // Greedy continuation: no EOS stop, pure next-token argmax.
    let mut caches = model.make_kimi_caches();
    let prompt = mlxcel_core::from_slice_i32(&prompt_ids, &[1, prompt_ids.len() as i32]);
    let logits = model.forward(&prompt, &mut caches);
    mlxcel_core::eval(&logits);
    let row = mlxcel_core::generate::logits_at_position(&logits, prompt_ids.len() - 1);
    mlxcel_core::eval(&row);
    let mut ref_ids = Vec::new();
    let mut top_ids = Vec::new();
    let mut top_logits = Vec::new();
    let mut record = |logits: &MlxArray| {
        let (ids, scores) = top_five(&mlxcel_core::utils::array_to_vec_f32(logits));
        let next = ids[0];
        ref_ids.push(next);
        top_ids.push(ids);
        top_logits.push(scores);
        next
    };
    let mut next = record(&row);
    for _ in 1..max_new {
        let token = mlxcel_core::from_slice_i32(&[next], &[1, 1]);
        let logits = model.forward(&token, &mut caches);
        mlxcel_core::eval(&logits);
        next = record(&logits);
    }

    let oracle = serde_json::json!({
        "oracle_kind": "mlx",
        "prompt_text": "kimi-linear-tiny synthetic prompt",
        "prompt_ids": prompt_ids,
        "ref_token_ids": ref_ids,
        "ref_top5_ids": top_ids,
        "ref_top5_logits": top_logits,
    });
    std::fs::write(
        out.join("oracle.json"),
        format!(
            "{}\n",
            serde_json::to_string(&oracle).expect("serialize oracle")
        ),
    )
    .expect("write oracle");
    std::fs::write(
        out.join("prompt_ids.json"),
        format!(
            "{}\n",
            serde_json::to_string(&serde_json::json!({ "prompt_ids": prompt_ids }))
                .expect("serialize prompts")
        ),
    )
    .expect("write prompts");
    println!(
        "wrote {} tensors and {} greedy ids to {}",
        weights.len(),
        ref_ids.len(),
        out.display()
    );
}

#[test]
fn top_five_keeps_the_first_maximum_and_aligns_scores() {
    let (ids, scores) = top_five(&[0.0, 2.0, 2.0, -1.0, 0.5, 1.0]);
    assert_eq!(ids, [1, 2, 5, 4, 0]);
    assert_eq!(scores, [2.0, 2.0, 1.0, 0.5, 0.0]);
}
