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

//! Tests for Nemotron-Labs-Diffusion: config normalization, key renaming,
//! the pure block-loop helpers, the eager attention and logit processing on
//! small arrays, the block engine on a tiny patterned-weight model, and a
//! real-checkpoint comparison against recorded mlx-vlm output (`#[ignore]`).

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde_json::{Value, json};

use super::generate::{block_lengths, denoise_step_count, first_eos};
use super::sampler::{NldSampler, RevealCriteria, RevealRule, descending_order};
use super::sampling::process_logits;
use super::{
    NemotronLabsDiffusionModel, NldAttention, NldFinishReason, NldGenerateOptions,
    NldGenerationMode, NldStepTrace, eager_attention, normalize_config, sanitize_weight_keys,
};

/// The `native` reveal rule over precomputed threshold hits: the forced last
/// step or a single position reveals everything, otherwise the hits plus the
/// most confident position.
fn select_transfer(keep: &[bool], conf: &[f32], force: bool) -> Vec<bool> {
    if force || keep.len() <= 1 {
        return vec![true; keep.len()];
    }
    let rule = RevealRule {
        sampler: NldSampler::Native,
        threshold: 0.9,
        min_threshold: 0.45,
        scaling_factor: 1.0,
        num_to_transfer: 1,
        max_transfer_per_step: None,
    };
    let order = descending_order(conf);
    let criteria = RevealCriteria {
        threshold: order.iter().map(|&i| keep[i]).collect(),
        ..RevealCriteria::default()
    };
    let kept = rule.combine(&criteria, keep.len());
    let mut out = vec![false; keep.len()];
    for (rank, &position) in order.iter().enumerate() {
        out[position] = kept[rank];
    }
    out
}

// -------------------------------------------------------------------------
// Fixtures
// -------------------------------------------------------------------------

/// `config.json` of `nvidia/Nemotron-Labs-Diffusion-3B` at revision
/// `0d51902da1f8869f83413ce642fab402fa5641e0`, minus `auto_map`.
fn published_config() -> Value {
    json!({
        "ar_loss_weight": 1.0, "architectures": ["NemotronLabsDiffusionModel"],
        "attention_bias": false, "attention_dropout": 0.0, "attn_implementation": "sdpa",
        "block_size": 32, "bos_token_id": 1, "dlm_loss_weight": null,
        "dlm_paradigm": "bidirectional", "dp_varying_mask_ratio": false, "eos_token_id": 11,
        "head_dim": 128, "hidden_act": "silu", "hidden_size": 3072, "initializer_range": 0.02,
        "intermediate_size": 9216, "mask_token_id": 100, "max_position_embeddings": 262144,
        "mlp_bias": false, "model_type": "nemotron_labs_diffusion", "num_attention_heads": 32,
        "num_hidden_layers": 26, "num_key_value_heads": 8, "rms_norm_eps": 1e-05,
        "rope_parameters": {
            "beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0, "llama_4_scaling_beta": 0.1,
            "mscale": 1.0, "mscale_all_dim": 1.0, "original_max_position_embeddings": 16384,
            "rope_theta": 1000000.0, "rope_type": "yarn"
        },
        "sliding_window": null, "tie_word_embeddings": false, "torch_dtype": "bfloat16",
        "transformers_version": "5.0.0", "use_cache": false, "vocab_size": 131072
    })
}

pub(super) const TINY_VOCAB: i32 = 16;
pub(super) const TINY_MASK: i32 = 3;

pub(super) fn tiny_config() -> Value {
    json!({
        "model_type": "nemotron_labs_diffusion", "hidden_size": 8, "num_hidden_layers": 2,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
        "intermediate_size": 16, "vocab_size": TINY_VOCAB, "rms_norm_eps": 1e-6,
        "max_position_embeddings": 4096, "tie_word_embeddings": false,
        "mask_token_id": TINY_MASK, "eos_token_id": [],
        "rope_parameters": {
            "rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0,
            "original_max_position_embeddings": 4, "llama_4_scaling_beta": 0.1,
            "mscale": 1.0, "mscale_all_dim": 1.0
        }
    })
}

pub(super) fn patterned(shape: &[i32], seed: usize) -> UniquePtr<MlxArray> {
    let len: i32 = shape.iter().product();
    let data: Vec<f32> = (0..len as usize)
        .map(|i| (((i * 37 + seed * 17) % 101) as f32 - 50.0) * 0.03)
        .collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

/// Patterned weights under the checkpoint's own `encoder.*` /
/// `diffusion_head.*` names.
pub(super) fn tiny_checkpoint_weights() -> WeightMap {
    let mut w = WeightMap::new();
    w.insert(
        "encoder.embed_tokens.weight".into(),
        patterned(&[TINY_VOCAB, 8], 1),
    );
    w.insert(
        "diffusion_head.weight".into(),
        patterned(&[TINY_VOCAB, 8], 2),
    );
    w.insert(
        "encoder.norm.weight".into(),
        mlxcel_core::ones(&[8], dtype::FLOAT32),
    );
    for layer in 0..2 {
        let p = format!("encoder.layers.{layer}");
        for (name, shape) in [
            ("self_attn.q_proj", vec![8, 8]),
            ("self_attn.k_proj", vec![4, 8]),
            ("self_attn.v_proj", vec![4, 8]),
            ("self_attn.o_proj", vec![8, 8]),
            ("mlp.gate_proj", vec![16, 8]),
            ("mlp.up_proj", vec![16, 8]),
            ("mlp.down_proj", vec![8, 16]),
        ] {
            let seed = w.len() + layer * 7;
            w.insert(format!("{p}.{name}.weight"), patterned(&shape, seed));
        }
        for name in ["input_layernorm", "post_attention_layernorm"] {
            w.insert(
                format!("{p}.{name}.weight"),
                mlxcel_core::ones(&[8], dtype::FLOAT32),
            );
        }
    }
    w
}

pub(super) fn tiny_model() -> NemotronLabsDiffusionModel {
    let (args, nld) = normalize_config(&tiny_config()).unwrap();
    let weights = sanitize_weight_keys(tiny_checkpoint_weights());
    NemotronLabsDiffusionModel::from_weights(&weights, &args, &nld).unwrap()
}

pub(super) fn host_f32(array: &MlxArray) -> Vec<f32> {
    let a = mlxcel_core::astype(array, dtype::FLOAT32);
    mlxcel_core::eval(&a);
    mlxcel_core::array_to_raw_bytes(&a)
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
        .collect()
}

pub(super) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

// -------------------------------------------------------------------------
// Config and keys
// -------------------------------------------------------------------------

#[test]
fn published_config_loads_as_yarn_ministral3_with_diffusion_fields() {
    let (args, nld) = normalize_config(&published_config()).unwrap();
    let rope = args.rope_parameters.as_ref().unwrap();
    assert_eq!(rope.rope_type.as_deref(), Some("yarn"));
    assert_eq!(rope.rope_theta, 1_000_000.0);
    assert_eq!(rope.llama_4_scaling_beta, 0.1);
    assert_eq!(rope.original_max_position_embeddings, 16384);
    assert_eq!(rope.factor, Some(16.0));
    assert!(!args.tie_word_embeddings);
    assert_eq!(args.head_dim(), 128);
    assert_eq!(args.num_kv_heads(), 8);
    assert!(args.sliding_window.is_none() && args.layer_types.is_none());
    assert_eq!(nld.mask_token_id, 100);
    assert_eq!(nld.eos_token_ids(), vec![11]);
    assert_eq!(nld.default_generation_mode, "ar");
    assert_eq!(nld.default_diffusion_steps, 32);
    assert_eq!(nld.default_diffusion_threshold, None);
}

#[test]
fn missing_rope_parameters_fall_back_to_rope_scaling_then_default() {
    let mut cfg = published_config();
    let rope = cfg["rope_parameters"].take();
    cfg.as_object_mut().unwrap().remove("rope_parameters");
    cfg["rope_scaling"] = rope;
    let (args, _) = normalize_config(&cfg).unwrap();
    assert_eq!(
        args.rope_parameters.as_ref().unwrap().rope_type.as_deref(),
        Some("yarn")
    );

    let mut cfg = published_config();
    cfg.as_object_mut().unwrap().remove("rope_parameters");
    cfg["rope_theta"] = json!(500000.0);
    let (args, _) = normalize_config(&cfg).unwrap();
    let rope = args.rope_parameters.as_ref().unwrap();
    assert_eq!(rope.rope_type.as_deref(), Some("default"));
    assert_eq!(rope.rope_theta, 500000.0);
    // No Llama 4 scale without beta: the reference's scale is 1.
    assert_eq!(rope.llama_4_scaling_beta, 0.0);
    assert!(rope.yarn_freqs(128).is_none());
}

#[test]
fn llama4_scale_needs_both_beta_and_original_max() {
    let mut cfg = published_config();
    cfg["rope_parameters"]
        .as_object_mut()
        .unwrap()
        .remove("original_max_position_embeddings");
    let (args, _) = normalize_config(&cfg).unwrap();
    let rope = args.rope_parameters.as_ref().unwrap();
    assert_eq!(rope.llama_4_scaling_beta, 0.0);
    assert_eq!(rope.original_max_position_embeddings, 4096);

    let mut cfg = published_config();
    cfg["rope_parameters"]
        .as_object_mut()
        .unwrap()
        .remove("llama_4_scaling_beta");
    let (args, _) = normalize_config(&cfg).unwrap();
    let rope = args.rope_parameters.as_ref().unwrap();
    assert_eq!(rope.llama_4_scaling_beta, 0.0);
    assert_eq!(rope.original_max_position_embeddings, 16384);
}

#[test]
fn sliding_window_and_layer_types_are_ignored_like_the_reference() {
    let mut cfg = published_config();
    cfg["sliding_window"] = json!(4096);
    cfg["layer_types"] = json!(vec!["sliding_attention"; 26]);
    let (args, _) = normalize_config(&cfg).unwrap();
    assert!(args.sliding_window.is_none());
    assert!(args.layer_types_vec().iter().all(|t| t == "full_attention"));
}

#[test]
fn config_rejections_name_the_field() {
    let mut cfg = published_config();
    cfg["rope_parameters"]["rope_type"] = json!("llama3");
    assert!(normalize_config(&cfg).unwrap_err().contains("rope_type"));

    for bad in [-1, 131072] {
        let mut cfg = published_config();
        cfg["mask_token_id"] = json!(bad);
        assert!(
            normalize_config(&cfg)
                .unwrap_err()
                .contains("mask_token_id")
        );
    }
    let mut cfg = published_config();
    cfg["mask_token_id"] = json!(131071);
    assert!(normalize_config(&cfg).is_ok());

    let mut cfg = published_config();
    cfg["dlm_paradigm"] = json!("block");
    assert!(normalize_config(&cfg).unwrap_err().contains("dlm_paradigm"));
    cfg["dlm_paradigm"] = json!("autoregressive");
    assert!(normalize_config(&cfg).is_ok());

    for key in ["attention_bias", "mlp_bias"] {
        let mut cfg = published_config();
        cfg[key] = json!(true);
        assert!(normalize_config(&cfg).unwrap_err().contains(key));
        cfg.as_object_mut().unwrap().remove(key);
        assert!(normalize_config(&cfg).is_ok());
    }

    let mut cfg = published_config();
    cfg["default_generation_mode"] = json!("linear_speculative");
    assert!(normalize_config(&cfg).is_ok());
    cfg["default_generation_mode"] = json!("speculative");
    assert!(
        normalize_config(&cfg)
            .unwrap_err()
            .contains("generation mode")
    );
}

#[test]
fn eos_token_id_accepts_int_list_and_default() {
    let mut cfg = published_config();
    cfg["eos_token_id"] = json!([11, 2]);
    assert_eq!(
        normalize_config(&cfg).unwrap().1.eos_token_ids(),
        vec![11, 2]
    );
    cfg["eos_token_id"] = json!([]);
    assert!(normalize_config(&cfg).unwrap().1.eos_token_ids().is_empty());
    cfg.as_object_mut().unwrap().remove("eos_token_id");
    assert_eq!(normalize_config(&cfg).unwrap().1.eos_token_ids(), vec![11]);
}

#[test]
fn checkpoint_and_mlx_vlm_keys_map_to_ministral3_names() {
    let mut w = WeightMap::new();
    for key in [
        "encoder.embed_tokens.weight",
        "encoder.layers.0.self_attn.q_proj.weight",
        "encoder.norm.weight",
        "diffusion_head.weight",
        "language_model.model.layers.1.mlp.up_proj.scales",
        "language_model.diffusion_head.biases",
    ] {
        w.insert(key.to_string(), mlxcel_core::ones(&[1], dtype::FLOAT32));
    }
    let mut keys: Vec<String> = sanitize_weight_keys(w).into_keys().collect();
    keys.sort();
    assert_eq!(
        keys,
        vec![
            "lm_head.biases",
            "lm_head.weight",
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.1.mlp.up_proj.scales",
            "model.norm.weight",
        ]
    );
}

#[test]
fn generation_mode_names() {
    for name in ["ar", "AR", " autoregressive "] {
        assert_eq!(NldGenerationMode::parse(name), Ok(NldGenerationMode::Ar));
    }
    for name in ["diffusion", "block-diffusion", "block_diffusion"] {
        assert_eq!(
            NldGenerationMode::parse(name),
            Ok(NldGenerationMode::Diffusion)
        );
    }
    for name in ["linear_speculative", "linear_spec", "Linear-Speculative"] {
        assert_eq!(
            NldGenerationMode::parse(name),
            Ok(NldGenerationMode::LinearSpeculative)
        );
    }
    assert!(NldGenerationMode::parse("").is_err());
    assert!(NldGenerationMode::parse("blocks").is_err());
}

// -------------------------------------------------------------------------
// Pure block-loop helpers
// -------------------------------------------------------------------------

#[test]
fn block_lengths_cover_the_budget_with_a_short_tail() {
    assert_eq!(block_lengths(0, 32).len(), 0);
    assert_eq!(block_lengths(1, 32).collect::<Vec<_>>(), vec![1]);
    assert_eq!(block_lengths(31, 32).collect::<Vec<_>>(), vec![31]);
    assert_eq!(block_lengths(32, 32).collect::<Vec<_>>(), vec![32]);
    assert_eq!(block_lengths(33, 32).collect::<Vec<_>>(), vec![32, 1]);
    assert_eq!(block_lengths(96, 32).collect::<Vec<_>>(), vec![32, 32, 32]);
    assert_eq!(block_lengths(3, 1).collect::<Vec<_>>(), vec![1, 1, 1]);
    // A zero block length is clamped (the engine rejects it before this).
    assert_eq!(block_lengths(2, 0).collect::<Vec<_>>(), vec![1, 1]);
    // Linear in the budget, no quadratic work.
    let long = block_lengths(1 << 20, 32);
    assert_eq!(long.len(), 1 << 15);
    assert_eq!(long.sum::<usize>(), 1 << 20);
    // Lazy: an absurd explicit budget allocates nothing up front.
    let mut huge = block_lengths(usize::MAX, 32);
    assert_eq!(huge.len(), usize::MAX.div_ceil(32));
    assert_eq!(huge.next(), Some(32));
}

#[test]
fn denoise_steps_are_clamped_to_the_block() {
    assert_eq!(denoise_step_count(32, 32), 32);
    assert_eq!(denoise_step_count(8, 32), 8);
    assert_eq!(denoise_step_count(100, 5), 5);
    assert_eq!(denoise_step_count(0, 5), 1);
    assert_eq!(denoise_step_count(32, 2), 2);
    assert_eq!(denoise_step_count(32, 1), 0);
    assert_eq!(denoise_step_count(32, 0), 0);
}

#[test]
fn select_transfer_keeps_threshold_hits_plus_the_best() {
    // Forced last step or a single position: everything.
    assert_eq!(
        select_transfer(&[false, false], &[0.1, 0.2], true),
        vec![true, true]
    );
    assert_eq!(select_transfer(&[false], &[0.1], false), vec![true]);
    assert!(select_transfer(&[], &[], false).is_empty());
    // Nothing clears: only the most confident.
    assert_eq!(
        select_transfer(&[false, false, false], &[0.2, 0.5, 0.3], false),
        vec![false, true, false]
    );
    // Ties go to the first, as a stable descending sort orders them.
    assert_eq!(
        select_transfer(&[false, false, false], &[0.5, 0.5, 0.1], false),
        vec![true, false, false]
    );
    // Hits plus the best (already a hit).
    assert_eq!(
        select_transfer(&[true, false, true], &[0.95, 0.4, 0.99], false),
        vec![true, false, true]
    );
}

#[test]
fn first_eos_finds_the_earliest_stop() {
    assert_eq!(first_eos(&[5, 6, 11, 2], &[11, 2]), Some(2));
    assert_eq!(first_eos(&[11], &[11]), Some(0));
    assert_eq!(first_eos(&[1, 2, 3], &[]), None);
    assert_eq!(first_eos(&[], &[11]), None);
}

// -------------------------------------------------------------------------
// Device ops
// -------------------------------------------------------------------------

#[test]
fn eager_attention_matches_a_host_softmax_with_offset_causal_mask() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // q: [1, 2 heads, 2 queries, 2]; k/v: [1, 1 kv head, 3 keys, 2].
    let q = [0.5f32, -1.0, 1.0, 0.25, -0.5, 0.75, 0.2, 0.1];
    let k = [1.0f32, 0.0, 0.0, 1.0, 0.5, -0.5];
    let v = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let qa = mlxcel_core::from_slice_f32(&q, &[1, 2, 2, 2]);
    let ka = mlxcel_core::from_slice_f32(&k, &[1, 1, 3, 2]);
    let va = mlxcel_core::from_slice_f32(&v, &[1, 1, 3, 2]);
    let scale = 0.7;
    for causal in [false, true] {
        let out = host_f32(&eager_attention(&qa, &ka, &va, scale, causal));
        let mut want = Vec::new();
        for h in 0..2 {
            for i in 0..2 {
                let qi = &q[(h * 2 + i) * 2..(h * 2 + i) * 2 + 2];
                // Query i sits at absolute position i + 1 (3 keys, 2 queries).
                let visible = if causal { i + 2 } else { 3 };
                let s: Vec<f32> = (0..visible)
                    .map(|j| scale * (qi[0] * k[j * 2] + qi[1] * k[j * 2 + 1]))
                    .collect();
                let m = s.iter().cloned().fold(f32::MIN, f32::max);
                let e: Vec<f32> = s.iter().map(|x| (x - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for d in 0..2 {
                    want.push((0..visible).map(|j| e[j] / z * v[j * 2 + d]).sum());
                }
            }
        }
        assert!(
            max_abs_diff(&out, &want) < 1e-5,
            "causal={causal}: {out:?} vs {want:?}"
        );
    }
}

#[test]
fn process_logits_applies_temperature_top_k_and_top_p() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let logits = mlxcel_core::from_slice_f32(&[3.0, 2.0, 1.0, 0.0], &[1, 4]);
    let floor = f32::MIN;
    assert_eq!(
        host_f32(&process_logits(&logits, 2.0, 0, 1.0)),
        vec![1.5, 1.0, 0.5, 0.0]
    );
    assert_eq!(
        host_f32(&process_logits(&logits, 1.0, 2, 1.0)),
        vec![3.0, 2.0, floor, floor]
    );
    // top_k >= vocab and top_k <= 0 keep everything.
    for k in [0, 4, 9] {
        assert_eq!(
            host_f32(&process_logits(&logits, 1.0, k, 1.0)),
            vec![3.0, 2.0, 1.0, 0.0]
        );
    }
    // Probabilities 0.644, 0.237, 0.087, 0.032: p = 0.5 keeps the first,
    // p = 0.7 the first two, p = 0 still keeps the best.
    assert_eq!(
        host_f32(&process_logits(&logits, 1.0, 0, 0.5)),
        vec![3.0, floor, floor, floor]
    );
    assert_eq!(
        host_f32(&process_logits(&logits, 1.0, 0, 0.7)),
        vec![3.0, 2.0, floor, floor]
    );
    assert_eq!(
        host_f32(&process_logits(&logits, 1.0, 0, 0.0)),
        vec![3.0, floor, floor, floor]
    );
    // Unsorted input: masks follow the values, not the positions.
    let shuffled = mlxcel_core::from_slice_f32(&[1.0, 3.0, 0.0, 2.0], &[1, 4]);
    assert_eq!(
        host_f32(&process_logits(&shuffled, 1.0, 0, 0.7)),
        vec![floor, 3.0, floor, 2.0]
    );
    // bf16 logits floor at the bf16 minimum, not -inf.
    let bf = mlxcel_core::astype(&logits, dtype::BFLOAT16);
    let out = process_logits(&bf, 1.0, 1, 1.0);
    assert_eq!(mlxcel_core::array_dtype(&out), dtype::BFLOAT16);
    let host = host_f32(&out);
    assert!(host[1].is_finite() && host[1] < -3.0e38);
}

// -------------------------------------------------------------------------
// Tiny model
// -------------------------------------------------------------------------

#[test]
fn ar_path_is_the_ministral3_decoder_with_the_checkpoint_eos() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let lm = model.language_model();
    assert!(lm.eos_token_ids().is_empty());
    assert_eq!(model.eos_token_ids(), &[] as &[i32]);
    assert!(lm.supports_batching());
    // Ministral 3 keeps its own EOS when nothing overrides it.
    let (args, _) = normalize_config(&tiny_config()).unwrap();
    let plain = crate::models::ministral3::Ministral3Wrapper::new(
        crate::models::ministral3::Ministral3Model::from_weights(
            &sanitize_weight_keys(tiny_checkpoint_weights()),
            &args,
        )
        .unwrap(),
    );
    assert_eq!(plain.eos_token_ids(), vec![2]);
}

#[test]
fn eager_causal_prefill_matches_the_ar_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    // Long enough to cross the YaRN original context (4) and the Llama 4
    // scale steps (positions 4, 8, ...).
    let prompt: Vec<i32> = (0..11).map(|i| (i * 5 + 1) % TINY_VOCAB).collect();
    let ids = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);

    let lm = model.language_model();
    let mut kv = lm.make_caches();
    let want = host_f32(&lm.forward(&ids, &mut kv, None));

    let mut caches = model.make_diffusion_caches();
    let got =
        host_f32(&model.project(&model.hidden_append(&ids, &mut caches, NldAttention::Eager)));
    assert!(max_abs_diff(&got, &want) < 1e-4);
    assert!(caches.iter().all(|c| c.offset == prompt.len() as i32));

    // Two appends (prefix, then a block) equal one causal pass.
    let mut split = model.make_diffusion_caches();
    let head = mlxcel_core::from_slice_i32(&prompt[..7], &[1, 7]);
    let tail = mlxcel_core::from_slice_i32(&prompt[7..], &[1, 4]);
    let _ = model.hidden_append(&head, &mut split, NldAttention::Eager);
    let tail_logits =
        host_f32(&model.project(&model.hidden_append(&tail, &mut split, NldAttention::Eager)));
    let v = TINY_VOCAB as usize;
    assert!(max_abs_diff(&tail_logits, &want[7 * v..]) < 1e-4);
}

#[test]
fn readonly_block_is_bidirectional_and_leaves_the_cache_alone() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let prefix = mlxcel_core::from_slice_i32(&[1, 7, 9, 2, 5], &[1, 5]);
    let mut caches = model.make_diffusion_caches();
    let _ = model.hidden_append(&prefix, &mut caches, NldAttention::Eager);
    let block_ids = [6, TINY_MASK, TINY_MASK, 12];
    let block = mlxcel_core::from_slice_i32(&block_ids, &[1, 4]);

    let ro = host_f32(&model.hidden_readonly(&block, &caches, NldAttention::Eager));
    let ro_again = host_f32(&model.hidden_readonly(&block, &caches, NldAttention::Eager));
    assert_eq!(ro, ro_again);
    assert!(caches.iter().all(|c| c.offset == 5));

    // The first row sees the rest of the block only bidirectionally.
    let mut appended = model.make_diffusion_caches();
    let _ = model.hidden_append(&prefix, &mut appended, NldAttention::Eager);
    let causal = host_f32(&model.hidden_append(&block, &mut appended, NldAttention::Eager));
    let h = 8;
    assert!(max_abs_diff(&ro[..h], &causal[..h]) > 1e-3);

    // A one-position block has nothing to hide: both forwards agree.
    let one = mlxcel_core::from_slice_i32(&[6], &[1, 1]);
    let ro_one = host_f32(&model.hidden_readonly(&one, &caches, NldAttention::Eager));
    let mut appended = model.make_diffusion_caches();
    let _ = model.hidden_append(&prefix, &mut appended, NldAttention::Eager);
    let causal_one = host_f32(&model.hidden_append(&one, &mut appended, NldAttention::Eager));
    assert!(max_abs_diff(&ro_one, &causal_one) < 1e-5);
}

pub(super) fn run(
    model: &NemotronLabsDiffusionModel,
    prompt: &[i32],
    options: &NldGenerateOptions,
) -> (Vec<i32>, super::NldGenerationStats, Vec<NldStepTrace>) {
    let mut tokens = Vec::new();
    let mut trace = Vec::new();
    let stats = model
        .generate_diffusion_traced(
            prompt,
            options,
            |t| {
                tokens.push(t);
                true
            },
            |s| trace.push(s.clone()),
        )
        .unwrap();
    (tokens, stats, trace)
}

#[test]
fn block_engine_threshold_extremes_and_budget() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let prompt = [1, 4, 9, 2];
    let base = NldGenerateOptions {
        max_new_tokens: 10,
        block_length: 4,
        ..NldGenerateOptions::default()
    };

    // Threshold 0: every masked position clears on the first step.
    let (tokens, stats, trace) = run(
        &model,
        &prompt,
        &NldGenerateOptions {
            threshold: Some(0.0),
            ..base.clone()
        },
    );
    assert_eq!(tokens.len(), 10);
    assert_eq!(stats.finish_reason, NldFinishReason::Length);
    assert_eq!(stats.blocks, 3); // 4 + 4 + 2
    assert_eq!(stats.denoising_steps, 3);
    match &trace[0] {
        NldStepTrace::Denoise {
            block: 0,
            step: 0,
            canvas,
        } => assert_eq!(&canvas[1..], &[TINY_MASK; 3]),
        other => panic!("unexpected first trace {other:?}"),
    }
    // Two commits: the last block is never committed.
    let commits = trace
        .iter()
        .filter(|t| matches!(t, NldStepTrace::Commit { .. }))
        .count();
    assert_eq!(commits, 2);

    // Threshold 1: one reveal per step until the forced last step.
    let (tokens1, stats1, _) = run(
        &model,
        &prompt,
        &NldGenerateOptions {
            threshold: Some(1.0),
            ..base.clone()
        },
    );
    assert_eq!(tokens1.len(), 10);
    // Blocks of 4 reveal 3 masks over 3 steps; the tail of 2 reveals 1 in 1.
    assert_eq!(stats1.denoising_steps, 3 + 3 + 1);

    // One step per block forces everything at once.
    let (_, stats_one, _) = run(
        &model,
        &prompt,
        &NldGenerateOptions {
            threshold: Some(1.0),
            steps: Some(1),
            ..base.clone()
        },
    );
    assert_eq!(stats_one.denoising_steps, 3);

    // Block length 1 is plain autoregression: no denoising.
    let (tokens_ar, stats_ar, _) = run(
        &model,
        &prompt,
        &NldGenerateOptions {
            block_length: 1,
            ..base.clone()
        },
    );
    assert_eq!(tokens_ar.len(), 10);
    assert_eq!((stats_ar.blocks, stats_ar.denoising_steps), (10, 0));

    // Zero budget: no forward at all.
    let (tokens0, stats0, trace0) = run(
        &model,
        &prompt,
        &NldGenerateOptions {
            max_new_tokens: 0,
            ..base.clone()
        },
    );
    assert!(tokens0.is_empty() && trace0.is_empty());
    assert_eq!(
        (stats0.blocks, stats0.finish_reason),
        (0, NldFinishReason::Length)
    );

    // A run is deterministic at temperature 0.
    let (again, _, _) = run(
        &model,
        &prompt,
        &NldGenerateOptions {
            threshold: Some(0.0),
            ..base.clone()
        },
    );
    assert_eq!(again, tokens);
}

#[test]
fn block_engine_stops_at_eos_without_emitting_it() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let prompt = [1, 4, 9, 2];
    let options = NldGenerateOptions {
        max_new_tokens: 12,
        block_length: 4,
        threshold: Some(0.0),
        ..NldGenerateOptions::default()
    };
    let (tokens, _, _) = run(&model, &prompt, &options);
    assert_eq!(tokens.len(), 12);
    // Make the third generated token a stop token.
    let stop = tokens[2];
    let first = tokens.iter().position(|&t| t == stop).unwrap();
    let (stopped, stats, trace) = run(
        &model,
        &prompt,
        &NldGenerateOptions {
            extra_eos_token_ids: vec![stop],
            ..options.clone()
        },
    );
    assert_eq!(stopped, tokens[..first]);
    assert_eq!(stats.finish_reason, NldFinishReason::Stop);
    // Nothing after the block that holds the stop token.
    assert!(trace.iter().all(|t| match t {
        NldStepTrace::Denoise { block, .. }
        | NldStepTrace::Scored { block, .. }
        | NldStepTrace::Commit { block, .. } => *block <= first / 4,
    }));

    // A block that opens on EOS is not denoised.
    let opener = tokens[4];
    let first_opener = tokens.iter().position(|&t| t == opener).unwrap();
    if first_opener == 4 {
        let (cut, stats, trace) = run(
            &model,
            &prompt,
            &NldGenerateOptions {
                extra_eos_token_ids: vec![opener],
                ..options.clone()
            },
        );
        assert_eq!(cut, tokens[..4]);
        assert_eq!(stats.finish_reason, NldFinishReason::Stop);
        assert!(
            !trace
                .iter()
                .any(|t| matches!(t, NldStepTrace::Denoise { block: 1, .. }))
        );
    }
}

#[test]
fn block_engine_cancel_callback_and_input_validation() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let options = NldGenerateOptions {
        max_new_tokens: 8,
        block_length: 4,
        ..NldGenerateOptions::default()
    };

    let mut seen = 0;
    let stats = model
        .generate_diffusion_streaming(&[1, 2], &options, |_| {
            seen += 1;
            false
        })
        .unwrap();
    assert_eq!((seen, stats.finish_reason), (1, NldFinishReason::Aborted));

    let cancel = Arc::new(AtomicBool::new(true));
    let stats = model
        .generate_diffusion_streaming(
            &[1, 2],
            &NldGenerateOptions {
                cancel: Some(cancel),
                ..options.clone()
            },
            |_| panic!("cancelled before the first block finished"),
        )
        .unwrap();
    assert_eq!(stats.finish_reason, NldFinishReason::Aborted);

    let err = |prompt: &[i32], o: NldGenerateOptions| {
        model
            .generate_diffusion_streaming(prompt, &o, |_| true)
            .unwrap_err()
    };
    assert!(err(&[], options.clone()).contains("prompt"));
    assert!(err(&[TINY_VOCAB], options.clone()).contains("out of range"));
    assert!(err(&[-1], options.clone()).contains("out of range"));
    assert!(
        err(
            &[1],
            NldGenerateOptions {
                block_length: 0,
                ..options.clone()
            }
        )
        .contains("block length")
    );
    for t in [-0.1, 1.5, f32::NAN] {
        assert!(
            err(
                &[1],
                NldGenerateOptions {
                    threshold: Some(t),
                    ..options.clone()
                }
            )
            .contains("threshold")
        );
    }
}

#[test]
fn long_prompt_prefills_in_chunks_like_one_pass() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let n = super::PREFILL_CHUNK + 37;
    let prompt: Vec<i32> = (0..n as i32).map(|i| (i * 7 + 1) % TINY_VOCAB).collect();
    let ids = mlxcel_core::from_slice_i32(&prompt, &[1, n as i32]);
    let mut one = model.make_diffusion_caches();
    let whole = host_f32(&model.hidden_append(&ids, &mut one, NldAttention::Eager));
    let mut chunked = model.make_diffusion_caches();
    let mut last = Vec::new();
    for chunk in prompt.chunks(super::PREFILL_CHUNK) {
        let c = mlxcel_core::from_slice_i32(chunk, &[1, chunk.len() as i32]);
        last = host_f32(&model.hidden_append(&c, &mut chunked, NldAttention::Eager));
    }
    let h = 8;
    assert!(max_abs_diff(&last[last.len() - h..], &whole[whole.len() - h..]) < 1e-4);
    assert!(chunked.iter().all(|c| c.offset == n as i32));
}

// -------------------------------------------------------------------------
// Real checkpoint (`#[ignore]`)
// -------------------------------------------------------------------------

/// Recorded mlx-vlm output for `nvidia/Nemotron-Labs-Diffusion-3B`.
const REFERENCE_FIXTURE: &str = include_str!("testdata/mlx_vlm_reference.json");

fn fixture() -> Value {
    serde_json::from_str(REFERENCE_FIXTURE).expect("fixture is JSON")
}

pub(super) fn ids(v: &Value) -> Vec<i32> {
    v.as_array()
        .expect("token list")
        .iter()
        .map(|t| t.as_i64().expect("token id") as i32)
        .collect()
}

/// mlx-vlm's choices on the bf16 checkpoint can be told apart from
/// mlxcel's only where the bf16 rounding of two implementations can tip
/// them. The confidence is `exp(logit - logsumexp)` in bf16, so for logits
/// in [16, 32) it only takes the levels `exp(-0.125 k)` (1.0, 0.8828,
/// 0.7773, ...), and the threshold `bf16(0.9)` sits between the first two.
/// The comparison below asserts:
///
/// - Greedy AR: the generated tokens equal mlx-vlm's up to the first step
///   whose reference top-1/top-2 logit margin is at most 0.25 (two bf16 ulps
///   at the logits' magnitude), and the teacher-forced argmax equals the
///   reference token at every step with a larger margin.
/// - Block diffusion, teacher-forced: the prompt prefill and every reference
///   block commit are replayed, and the token the head picks after each one
///   must equal the reference's opening token of the next block (or have a
///   margin of at most 0.25). Every reference denoising step is replayed from
///   the reference's own canvas and prefix:
///   - each masked position's chosen token equals the reference's, unless
///     its top-1/top-2 margin is at most 0.25;
///   - the confidence keeps the logits' dtype;
///   - each masked position's confidence is at most two levels (0.25 in log
///     space, plus bf16 rounding of the `exp`) from the reference's, at
///     least [`MIN_EXACT_CONFIDENCE_FRACTION`] of them are exactly equal,
///     each case has at most [`MAX_DIFFERING_CONFIDENCES`] unequal ones,
///     and no more of them lie off the `exp(-0.125 k)` levels than the
///     reference's do (plus 5% and 5). Exact equality is the exception, not
///     the rule: a logit or `logsumexp` one bf16 ulp (0.125) away moves the
///     confidence a level, and the two implementations' logits differ by a
///     few hundredths, so most positions land one level up or down, about
///     as often either way. A confidence computed in f32 fails the dtype
///     check; one computed in f32 and rounded back to bf16 leaves the
///     levels and fails the other three;
///   - the revealed positions equal the reference's next canvas, except for
///     reveals whose two confidences straddle the threshold or that come
///     from the most-confident pick with the confidences involved within
///     0.25 in log space, and each case has at most
///     [`MAX_DIFFERING_REVEALS`] of those.
/// - Prefill chunking: a prompt longer than [`super::PREFILL_CHUNK`] is
///   prefilled in chunks and in one pass, and the head's next token must
///   agree (or have a margin of at most 0.25).
///
/// The free-running diffusion tokens are reported, not asserted: one tipped
/// reveal changes every later step. Set `MLXCEL_NLD_MODEL` to the checkpoint
/// directory. With `MLXCEL_NLD_DUMP_DIR` set, each case also writes the
/// teacher-forced AR logits (rows `P-1 ..`, raw f32, `ar_logits_<case>.f32`),
/// the free-running block trace (`diff_trace_<case>.json`) and a summary
/// (`report.json`).
#[test]
#[ignore = "real-model parity test; needs MLXCEL_NLD_MODEL (nvidia/Nemotron-Labs-Diffusion-3B)"]
fn real_model_matches_mlx_vlm_ar_and_block_diffusion() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = std::env::var("MLXCEL_NLD_MODEL").expect("MLXCEL_NLD_MODEL");
    let dump = std::env::var("MLXCEL_NLD_DUMP_DIR").ok();
    let model = NemotronLabsDiffusionModel::load(&dir).unwrap();
    let fixture = fixture();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    let mask = model.mask_token_id;
    let greedy = NldGenerateOptions::default();
    let cut = mlxcel_core::item_f32(&mlxcel_core::astype(
        &mlxcel_core::full_f32(&[], super::options::DEFAULT_THRESHOLD, dtype::BFLOAT16),
        dtype::FLOAT32,
    ));
    const TIE: f32 = 0.25;
    // Two bf16 confidence levels in log space, plus the bf16 rounding of
    // `exp` (a relative 2^-8 at most).
    const CONFIDENCE_GAP: f32 = 0.25 + 1.0 / 128.0;
    assert_eq!(cases.len(), MAX_DIFFERING_REVEALS.len());
    assert_eq!(cases.len(), MAX_DIFFERING_CONFIDENCES.len());
    let (mut all_conf_compared, mut all_conf_exact) = (0usize, 0usize);
    let mut failures = Vec::new();
    let mut reports = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        let prompt = ids(&case["prompt_ids"]);
        let want_ar = ids(&case["ar_tokens"]);
        let margins: Vec<f32> = case["ar_margins"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m.as_f64().unwrap() as f32)
            .collect();
        let lm = model.language_model();

        // Greedy AR through the engine-facing LanguageModel.
        let mut kv = lm.make_caches();
        let mut input = prompt.clone();
        let mut got_ar = Vec::new();
        while got_ar.len() < want_ar.len() {
            let x = mlxcel_core::from_slice_i32(&input, &[1, input.len() as i32]);
            let logits = lm.forward(&x, &mut kv, None);
            let shape = mlxcel_core::array_shape(&logits);
            let last = mlxcel_core::slice(&logits, &[0, shape[1] - 1, 0], &[1, shape[1], shape[2]]);
            let token = mlxcel_core::item_i32(&mlxcel_core::astype(
                &mlxcel_core::argmax(&last, -1, false),
                dtype::INT32,
            ));
            got_ar.push(token);
            input = vec![token];
        }
        let first_tie = margins
            .iter()
            .position(|&m| m <= TIE)
            .unwrap_or(want_ar.len());
        let ar_equal_prefix = got_ar
            .iter()
            .zip(&want_ar)
            .take_while(|(a, b)| a == b)
            .count();
        if ar_equal_prefix < first_tie {
            failures.push(format!(
                "case {i}: AR tokens differ at step {ar_equal_prefix}, before the first reference near-tie at {first_tie}"
            ));
        }

        // Teacher-forced AR argmax.
        let mut kv = lm.make_caches();
        let mut all = prompt.clone();
        all.extend_from_slice(&want_ar);
        let x = mlxcel_core::from_slice_i32(&all, &[1, all.len() as i32]);
        let logits = lm.forward(&x, &mut kv, None);
        let p = prompt.len() as i32;
        let rows = mlxcel_core::slice(
            &logits,
            &[0, p - 1, 0],
            &[1, p - 1 + want_ar.len() as i32, model.vocab_size],
        );
        let tf_argmax = {
            let a = mlxcel_core::astype(&mlxcel_core::argmax(&rows, -1, false), dtype::INT32);
            mlxcel_core::eval(&a);
            mlxcel_core::array_to_raw_bytes(&a)
                .chunks_exact(4)
                .map(|b| i32::from_ne_bytes(b.try_into().unwrap()))
                .collect::<Vec<i32>>()
        };
        let tf_equal = tf_argmax
            .iter()
            .zip(&want_ar)
            .filter(|(a, b)| a == b)
            .count();
        for (k, (&g, &w)) in tf_argmax.iter().zip(&want_ar).enumerate() {
            if g != w && margins[k] > TIE {
                failures.push(format!(
                    "case {i}: teacher-forced argmax {g} != {w} at step {k}, reference margin {}",
                    margins[k]
                ));
            }
        }
        if let Some(out) = &dump {
            let bytes: Vec<u8> = host_f32(&rows)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            std::fs::write(format!("{out}/ar_logits_{i}.f32"), bytes).unwrap();
        }

        // Block diffusion, teacher-forced on the reference's canvases.
        let events = case["diff_trace"].as_array().unwrap();
        let want_diff = ids(&case["diff_tokens"]);
        let mut caches = model.make_diffusion_caches();
        let x = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
        let prefill = model.hidden_append(&x, &mut caches, NldAttention::Eager);
        // The head's pick after the prefill or a commit, with its margin and
        // the block it must open.
        let mut opener = Some((head_pick(&model, &prefill, &greedy), 0usize));
        let (mut openers, mut openers_equal, mut opener_ties) = (0usize, 0usize, 0usize);
        let (mut steps, mut steps_equal, mut positions) = (0usize, 0usize, 0usize);
        let (mut token_ties, mut reveal_straddles, mut best_picks) = (0usize, 0usize, 0usize);
        let (mut conf_compared, mut conf_exact, mut conf_max_gap) = (0usize, 0usize, 0.0f32);
        let (mut conf_higher, mut conf_two_levels) = (0usize, 0usize);
        let (mut conf_off_grid, mut ref_off_grid) = (0usize, 0usize);
        let mut step_in_block = 0usize;
        for (k, ev) in events.iter().enumerate() {
            let canvas = ids(&ev["canvas"]);
            let block = ev["block"].as_u64().unwrap() as usize;
            if let Some(((token, margin), opens)) = opener.take() {
                assert_eq!(
                    block, opens,
                    "case {i} event {k}: reference trace skips a block"
                );
                openers += 1;
                if token == canvas[0] {
                    openers_equal += 1;
                } else if margin <= TIE {
                    opener_ties += 1;
                } else {
                    failures.push(format!(
                        "case {i}: block {block} opens with {token}, reference {} (margin {margin})",
                        canvas[0]
                    ));
                }
            }
            if ev["kind"] == "commit" {
                let c = mlxcel_core::from_slice_i32(&canvas, &[1, canvas.len() as i32]);
                let committed = model.hidden_append(&c, &mut caches, NldAttention::Eager);
                opener = Some((head_pick(&model, &committed, &greedy), block + 1));
                step_in_block = 0;
                continue;
            }
            let len = canvas.len();
            let force = step_in_block + 1 == len.min(32);
            step_in_block += 1;
            let after: Vec<i32> = match events.get(k + 1) {
                Some(next) if next["block"].as_u64().unwrap() as usize == block => {
                    ids(&next["canvas"])
                }
                _ => want_diff[(block * 32).min(want_diff.len())..]
                    .iter()
                    .take(len)
                    .copied()
                    .collect(),
            };
            let masked: Vec<i32> = (0..len)
                .filter(|&j| canvas[j] == mask)
                .map(|j| j as i32)
                .collect();
            let c = mlxcel_core::from_slice_i32(&canvas, &[1, len as i32]);
            let hidden = model.hidden_readonly(&c, &caches, NldAttention::Eager);
            let index = mlxcel_core::from_slice_i32(&masked, &[masked.len() as i32]);
            let logits = model.project(&mlxcel_core::take(&hidden, &index, 1));
            let need_conf = !force && masked.len() > 1;
            let (tok, conf) = model.choose(&logits, &greedy, need_conf);
            let tok = {
                let a = mlxcel_core::astype(&tok, dtype::INT32);
                mlxcel_core::eval(&a);
                mlxcel_core::array_to_raw_bytes(&a)
                    .chunks_exact(4)
                    .map(|b| i32::from_ne_bytes(b.try_into().unwrap()))
                    .collect::<Vec<i32>>()
            };
            let top2 = host_f32(&mlxcel_core::topk(&logits, 2, -1));
            if let Some(c) = &conf {
                assert_eq!(
                    mlxcel_core::array_dtype(c),
                    mlxcel_core::array_dtype(&logits),
                    "case {i} event {k}: the confidence must stay in the logits' dtype"
                );
            }
            let conf = conf.map(|c| host_f32(&c));
            let transfer = match &conf {
                Some(c) => {
                    let keep: Vec<bool> = c.iter().map(|&v| v >= cut).collect();
                    select_transfer(&keep, c, false)
                }
                None => vec![true; masked.len()],
            };
            let ref_conf: Option<Vec<f32>> = ev["confidence"]
                .as_array()
                .map(|a| a.iter().map(|v| v.as_f64().unwrap() as f32).collect());
            let log_gap = |a: f32, b: f32| (a.ln() - b.ln()).abs();
            if let Some(ref_tok) = ev["tokens"].as_array() {
                let ref_tok: Vec<i32> =
                    ref_tok.iter().map(|t| t.as_i64().unwrap() as i32).collect();
                assert_eq!(ref_tok.len(), masked.len(), "case {i} event {k}");
                for (m, (&g, &w)) in tok.iter().zip(&ref_tok).enumerate() {
                    let margin = (top2[2 * m] - top2[2 * m + 1]).abs();
                    if g != w && margin > TIE {
                        failures.push(format!(
                            "case {i} event {k}: masked position {} chose {g}, reference {w} (margin {margin})",
                            masked[m]
                        ));
                    }
                }
            }
            match (&conf, &ref_conf) {
                (Some(ours), Some(theirs)) => {
                    assert_eq!(theirs.len(), ours.len(), "case {i} event {k}");
                    for (m, (&cm, &cr)) in ours.iter().zip(theirs).enumerate() {
                        conf_compared += 1;
                        let off_grid = |c: f32| {
                            let l = -c.ln() / 0.125;
                            (l - l.round()).abs() * 0.125 > 1.0 / 128.0
                        };
                        conf_off_grid += usize::from(off_grid(cm));
                        ref_off_grid += usize::from(off_grid(cr));
                        if cm == cr {
                            conf_exact += 1;
                            continue;
                        }
                        let gap = log_gap(cm, cr);
                        conf_max_gap = conf_max_gap.max(gap);
                        if cm > cr {
                            conf_higher += 1;
                        }
                        if gap > 0.125 + 1.0 / 128.0 {
                            conf_two_levels += 1;
                        }
                        if gap > CONFIDENCE_GAP {
                            failures.push(format!(
                                "case {i} event {k}: masked position {} confidence {cm} vs {cr}, more than two bf16 levels apart",
                                masked[m]
                            ));
                        }
                    }
                }
                (None, None) => {}
                _ => failures.push(format!(
                    "case {i} event {k}: confidence computed on one side only"
                )),
            }
            steps += 1;
            let mut equal = true;
            for (m, &pos) in masked.iter().enumerate() {
                let pos = pos as usize;
                if pos >= after.len() {
                    continue;
                }
                positions += 1;
                let ref_revealed = after[pos] != mask;
                let ours = if transfer[m] { tok[m] } else { mask };
                if ours == after[pos] {
                    continue;
                }
                equal = false;
                let margin = (top2[2 * m] - top2[2 * m + 1]).abs();
                if transfer[m] && ref_revealed {
                    if margin <= TIE {
                        token_ties += 1;
                        continue;
                    }
                    failures.push(format!(
                        "case {i} event {k}: position {pos} token {} != {} with margin {margin}",
                        tok[m], after[pos]
                    ));
                    continue;
                }
                let (cm, cr) = match (&conf, &ref_conf) {
                    (Some(a), Some(b)) => (a[m], b[m]),
                    _ => {
                        failures.push(format!(
                            "case {i} event {k}: position {pos} reveal differs on a compare-free step"
                        ));
                        continue;
                    }
                };
                if (cm >= cut) != (cr >= cut) && log_gap(cm, cr) <= TIE {
                    reveal_straddles += 1;
                } else if cm < cut && cr < cut {
                    let best_m = conf.as_ref().unwrap().iter().cloned().fold(0.0, f32::max);
                    let best_r = ref_conf
                        .as_ref()
                        .unwrap()
                        .iter()
                        .cloned()
                        .fold(0.0, f32::max);
                    // We revealed it and the reference did not: the reference's
                    // confidence here must be near its own best, and the
                    // other way round.
                    let close = if transfer[m] {
                        log_gap(best_r, cr) <= TIE
                    } else {
                        log_gap(best_m, cm) <= TIE
                    };
                    if close {
                        best_picks += 1;
                    } else {
                        failures.push(format!(
                            "case {i} event {k}: position {pos} most-confident pick differs (ours {cm} of {best_m}, reference {cr} of {best_r})"
                        ));
                    }
                } else {
                    failures.push(format!(
                        "case {i} event {k}: position {pos} reveal differs with confidence {cm} vs {cr}"
                    ));
                }
            }
            if equal {
                steps_equal += 1;
            }
        }
        let conf_differ = conf_compared - conf_exact;
        if conf_differ > MAX_DIFFERING_CONFIDENCES[i] {
            failures.push(format!(
                "case {i}: {conf_differ} of {conf_compared} confidences differ from the reference (cap {})",
                MAX_DIFFERING_CONFIDENCES[i]
            ));
        }
        if reveal_straddles + best_picks > MAX_DIFFERING_REVEALS[i] {
            failures.push(format!(
                "case {i}: {} reveals differ from the reference (cap {})",
                reveal_straddles + best_picks,
                MAX_DIFFERING_REVEALS[i]
            ));
        }
        if conf_off_grid > ref_off_grid + ref_off_grid / 20 + 5 {
            failures.push(format!(
                "case {i}: {conf_off_grid} confidences lie off the exp(-0.125 k) levels, the reference {ref_off_grid}"
            ));
        }
        all_conf_compared += conf_compared;
        all_conf_exact += conf_exact;

        // Free-running block diffusion with the dispatcher's defaults.
        let options = NldGenerateOptions {
            max_new_tokens: case["diff_max_tokens"].as_u64().unwrap() as usize,
            ..NldGenerateOptions::default()
        };
        let (tokens, stats, trace) = run(&model, &prompt, &options);
        let want_cut: Vec<i32> = match first_eos(&want_diff, model.eos_token_ids()) {
            Some(end) => want_diff[..end].to_vec(),
            None => want_diff.clone(),
        };
        let free_equal_prefix = tokens
            .iter()
            .zip(&want_cut)
            .take_while(|(a, b)| a == b)
            .count();
        let report = json!({
            "case": i,
            "ar_tokens": want_ar.len(),
            "ar_equal_prefix": ar_equal_prefix,
            "ar_first_reference_tie": first_tie,
            "ar_teacher_forced_argmax_equal": tf_equal,
            "diff_block_openers": openers,
            "diff_block_openers_equal": openers_equal,
            "diff_block_opener_near_ties": opener_ties,
            "diff_confidences_compared": conf_compared,
            "diff_confidences_exact": conf_exact,
            "diff_confidence_max_log_gap": conf_max_gap,
            "diff_confidences_ours_higher": conf_higher,
            "diff_confidences_two_levels_apart": conf_two_levels,
            "diff_confidences_off_level_grid": conf_off_grid,
            "diff_reference_confidences_off_level_grid": ref_off_grid,
            "diff_teacher_forced_steps": steps,
            "diff_teacher_forced_steps_equal": steps_equal,
            "diff_teacher_forced_positions": positions,
            "diff_token_near_ties": token_ties,
            "diff_reveal_threshold_straddles": reveal_straddles,
            "diff_most_confident_picks": best_picks,
            "diff_free_tokens": tokens.len(),
            "diff_free_reference_tokens": want_cut.len(),
            "diff_free_equal_prefix": free_equal_prefix,
            "diff_free_identical": tokens == want_cut,
            "diff_free_denoising_steps": stats.denoising_steps,
        });
        eprintln!("{report}");
        reports.push(report);
        if let Some(out) = &dump {
            let events: Vec<Value> = trace
                .iter()
                .map(|t| match t {
                    NldStepTrace::Denoise {
                        block,
                        step,
                        canvas,
                    } => json!({"kind": "denoise", "block": block, "step": step, "canvas": canvas}),
                    NldStepTrace::Scored {
                        block,
                        step,
                        positions,
                        tokens,
                        confidence,
                    } => json!({"kind": "scored", "block": block, "step": step,
                        "positions": positions, "tokens": tokens, "confidence": confidence}),
                    NldStepTrace::Commit { block, canvas } => {
                        json!({"kind": "commit", "block": block, "canvas": canvas})
                    }
                })
                .collect();
            std::fs::write(
                format!("{out}/diff_trace_{i}.json"),
                serde_json::to_string(&json!({"tokens": tokens, "trace": events})).unwrap(),
            )
            .unwrap();
        }
    }
    let exact_fraction = all_conf_exact as f64 / all_conf_compared.max(1) as f64;
    eprintln!(
        "confidences exactly equal to the reference: {all_conf_exact} of {all_conf_compared} ({exact_fraction:.4})"
    );
    if all_conf_compared == 0 || exact_fraction < MIN_EXACT_CONFIDENCE_FRACTION {
        failures.push(format!(
            "only {all_conf_exact} of {all_conf_compared} confidences equal the reference's bf16 values (need {MIN_EXACT_CONFIDENCE_FRACTION})"
        ));
    }

    // A prompt longer than one prefill chunk: chunked against one pass.
    let mut long = Vec::new();
    while long.len() <= super::PREFILL_CHUNK + 100 {
        for case in cases {
            long.extend(ids(&case["prompt_ids"]));
        }
    }
    let mut one = model.make_diffusion_caches();
    let x = mlxcel_core::from_slice_i32(&long, &[1, long.len() as i32]);
    let whole = model.hidden_append(&x, &mut one, NldAttention::Eager);
    let (whole_token, whole_margin) = head_pick(&model, &whole, &greedy);
    let whole_last = host_f32(&last_row_logits(&model, &whole));
    let mut chunked = model.make_diffusion_caches();
    let mut last = None;
    for chunk in long.chunks(super::PREFILL_CHUNK) {
        let c = mlxcel_core::from_slice_i32(chunk, &[1, chunk.len() as i32]);
        last = Some(model.hidden_append(&c, &mut chunked, NldAttention::Eager));
    }
    let last = last.unwrap();
    let (chunk_token, _) = head_pick(&model, &last, &greedy);
    let chunk_diff = max_abs_diff(&host_f32(&last_row_logits(&model, &last)), &whole_last);
    let long_report = json!({
        "prompt_tokens": long.len(),
        "chunks": long.len().div_ceil(super::PREFILL_CHUNK),
        "next_token_one_pass": whole_token,
        "next_token_chunked": chunk_token,
        "one_pass_margin": whole_margin,
        "last_row_logits_max_abs_diff": chunk_diff,
    });
    eprintln!("{long_report}");
    if chunk_token != whole_token && whole_margin > TIE {
        failures.push(format!(
            "chunked prefill of {} tokens picks {chunk_token}, one pass {whole_token} (margin {whole_margin})",
            long.len()
        ));
    }
    if let Some(out) = &dump {
        std::fs::write(
            format!("{out}/report.json"),
            serde_json::to_string_pretty(&json!({
                "cases": reports,
                "confidences_compared": all_conf_compared,
                "confidences_exact": all_conf_exact,
                "long_prompt": long_report,
            }))
            .unwrap(),
        )
        .unwrap();
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

// Bounds for `real_model_matches_mlx_vlm_ar_and_block_diffusion`, from the
// measured run on NVIDIA GB10 (CUDA, bf16) with headroom. Measured: 269 of
// 2,399 confidences exactly equal (11.2%); unequal per case 15 / 680 / 665 /
// 770; off the `exp(-0.125 k)` grid per case 1 / 259 / 291 / 214 against the
// reference's 2 / 250 / 282 / 210; differing reveals per case 1 / 5 / 7 / 16.
// A confidence computed in f32 and rounded back to bf16 measured 78 of 2,399
// exactly equal (3.3%), unequal 32 / 757 / 695 / 837, off the grid 22 / 664 /
// 615 / 728, and differing reveals 2 / 18 / 11 / 28.

/// The smallest fraction of teacher-forced confidences that must equal the
/// reference's bf16 value exactly.
const MIN_EXACT_CONFIDENCE_FRACTION: f64 = 0.07;
/// Per-case caps on the teacher-forced confidences that differ from the
/// reference's: the measured count plus 2% of the compared positions (at
/// least 5).
const MAX_DIFFERING_CONFIDENCES: [usize; 4] = [20, 696, 679, 787];
/// Per-case caps on the teacher-forced reveals that differ from the
/// reference's (threshold straddles plus most-confident picks).
const MAX_DIFFERING_REVEALS: [usize; 4] = [3, 8, 10, 20];

/// Logits `[1, 1, vocab]` of the last row of `hidden` `[1, L, hidden]`.
/// Teacher-forced parity of the samplers, `ar_weight` and self-speculative
/// decoding with mlx-vlm (#3792). The body and its contract are
/// [`super::tests_real_followups::teacher_forced_followups`]; the test sits
/// here so the `tests::real_model` filter runs it with the test above.
///
/// Both fixtures were recorded with `MLX_ENABLE_TF32=0` on the mlx-vlm side,
/// where it changes the reference's output. These tests gave the same
/// tallies with the variable at 0 and unset.
#[test]
#[ignore = "real-model parity test; needs MLXCEL_NLD_MODEL (nvidia/Nemotron-Labs-Diffusion-3B)"]
fn real_model_followups_match_mlx_vlm_teacher_forced() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    super::tests_real_followups::teacher_forced_followups();
}

pub(super) fn last_row_logits(
    model: &NemotronLabsDiffusionModel,
    hidden: &MlxArray,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(hidden);
    let last = mlxcel_core::slice(hidden, &[0, shape[1] - 1, 0], &[1, shape[1], shape[2]]);
    model.project(&last)
}

/// The token the block engine's head picks after `hidden` (its next-token
/// rule), with the top-1/top-2 logit margin there.
pub(super) fn head_pick(
    model: &NemotronLabsDiffusionModel,
    hidden: &MlxArray,
    options: &NldGenerateOptions,
) -> (i32, f32) {
    let logits = last_row_logits(model, hidden);
    let (token, _) = model.choose(&logits, options, false);
    let token = mlxcel_core::item_i32(&token);
    let top2 = host_f32(&mlxcel_core::topk(&logits, 2, -1));
    (token, (top2[0] - top2[1]).abs())
}
