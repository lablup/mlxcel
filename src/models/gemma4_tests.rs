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

//! Unit tests for Gemma 4 configuration parsing and RoPE handling.
//!
//! These tests lock in the behavior described in GitHub
//!
//! 1. Real Gemma 4 checkpoints declare `rope_type: "proportional"` on every
//!    `full_attention` layer and `rope_type: "default"` on every
//!    `sliding_attention` layer.
//! 2. Under `rope_type: "proportional"`, RoPE exponents MUST be normalized by
//!    the full head dimension (not the rotated-only slice) — matching the
//!    upstream `mlx_vlm.models.gemma4.rope_utils.ProportionalRoPE` semantics.
//! 3. Under `rope_type: "default"` (sliding-attention layers), mlxcel keeps
//!    the historical `nn.RoPE(head_dim * partial_rotary_factor)` path.

use super::gemma4::{ModelArgs, QuantizationParams, RopeParameters, TextConfig};

fn parse_text_config(json: serde_json::Value) -> TextConfig {
    serde_json::from_value(json).expect("TextConfig must deserialize")
}

/// Tiny 3-layer Gemma 4 wrapper that carries a per-layer input table
/// (`hidden_size_per_layer_input == 2`), for the Gemma 4 VLM / Unified
/// per-layer-input projection-order tests (#4273 item 3).
pub(crate) fn build_per_layer_fixture_wrapper() -> super::Gemma4Wrapper {
    cache_isolation::build_per_layer_fixture_wrapper()
}

/// Re-export the tiny synthetic 1-layer Gemma 4 wrapper builder so sibling
/// test modules (e.g. `gemma4_mtp_target_tests`) can drive the *real*
/// speculative forward against a hermetic in-process model instead of
/// requiring 31B checkpoints. The fixture is a single `sliding_attention`
/// layer (hidden=4, vocab=8, `sliding_window=8`), exactly the model used by
/// the cache-isolation tests below.
pub(crate) fn build_synthetic_wrapper() -> super::Gemma4Wrapper {
    cache_isolation::build_wrapper()
}

/// Like [`build_synthetic_wrapper`] but lets the caller pick the single layer's
/// attention family (`"sliding_attention"` or `"full_attention"`). The
/// full-attention variant is the one that exercises the *unbounded* KVCache
/// verify-round left-padding mask (the sliding fixture alone cannot, since it
/// only ever drives the windowed mask path).
pub(crate) fn build_synthetic_wrapper_with_layer(layer_type: &str) -> super::Gemma4Wrapper {
    cache_isolation::build_wrapper_with_layer(layer_type)
}

/// Like [`build_synthetic_wrapper`], but its greedy reply depends on the prompt:
/// after token `t` it repeats token `4 + t % 4`, so the rows of a window can be
/// told apart (issue #4453).
pub(crate) fn build_synthetic_wrapper_with_distinct_replies() -> super::Gemma4Wrapper {
    cache_isolation::build_wrapper_with_distinct_replies()
}

/// Like [`build_synthetic_wrapper_with_layer`] with the checkpoint's
/// `use_bidirectional_attention` field set to `mode` (`None` leaves it
/// absent). Used by the Gemma 4 VLM bidirectional image-attention tests
/// (issue #4273 item 2).
pub(crate) fn build_synthetic_wrapper_with_bidirectional(
    layer_type: &str,
    mode: Option<&str>,
) -> super::Gemma4Wrapper {
    cache_isolation::build_wrapper_with_bidirectional(layer_type, mode)
}

/// The four-layer fixture of the KV-shared tail tests: sliding, full, then a
/// KV-shared sliding and full pair, with `sliding_window = 8`. Used by the
/// ring checkpoint parity test (issue #3255).
pub(crate) fn build_synthetic_kv_shared_wrapper() -> super::Gemma4Wrapper {
    kv_shared_tail_trim::build_wrapper()
}

/// Like [`build_synthetic_kv_shared_wrapper`] with a caller-selected sliding
/// window (e.g., 32 for the paged sliding-window prompt-cache tests, #3256).
pub(crate) fn build_synthetic_kv_shared_wrapper_with_window(window: usize) -> super::Gemma4Wrapper {
    kv_shared_tail_trim::build_wrapper_with_window(window)
}

/// Tiny weights with 31B capability metadata, for dispatch-only tests.
/// Never run inference through this fixture: its dimensions intentionally
/// describe the production capability without allocating production weights.
pub(crate) fn build_synthetic_wrapper_for_linear_mtp_only() -> super::Gemma4Wrapper {
    cache_isolation::build_linear_mtp_dispatch_wrapper()
}

// -----------------------------------------------------------------
// per-`SequenceId` cache isolation tests for `Gemma4Wrapper`.
//
// These tests build a tiny synthetic Gemma 4 model (1 layer, hidden=4,
// vocab=8, sliding-attention only) and verify that
// `Gemma4Wrapper::forward_with_sequence_id` resolves to a distinct
// per-sequence `Vec<Cache>` so a mixed-length batch cannot leak cache
// state across rows. This is the runtime fix — the
// per-row dispatch helper added only routes correctly if
// the underlying wrapper isolates cache state per `SequenceId`.
//
// The fixture is duplicated from
// `distributed::tensor_parallel::llama_runtime_tests` (`make_test_gemma4_args`
// / `make_test_gemma4_weight_map`) so the two test surfaces stay
// independent — they're both small synthetic configs, not a real
// checkpoint, and divergence between the two would be caught by the
// shared logits comparison test
// (`tensor_parallel_gemma4_matches_full_model_logits`).
mod cache_isolation {
    use crate::models::gemma4::{ModelArgs, RopeParameters as Gemma4RopeParameters};
    use crate::models::{Gemma4Model, Gemma4Wrapper};
    use mlxcel_core::cache::{SequenceId, SequenceStateBackend, SequenceStateLayout};
    use mlxcel_core::generate::LanguageModel;
    use mlxcel_core::weights::WeightMap;
    use std::collections::HashMap;

    pub(super) fn make_test_gemma4_args_with_layer(layer_type: &str) -> ModelArgs {
        let mut rope_parameters: HashMap<String, Gemma4RopeParameters> = HashMap::new();
        rope_parameters.insert(
            "sliding_attention".to_string(),
            Gemma4RopeParameters {
                rope_theta: 10_000.0,
                partial_rotary_factor: 1.0,
                rope_type: "default".to_string(),
            },
        );
        rope_parameters.insert(
            "full_attention".to_string(),
            Gemma4RopeParameters {
                rope_theta: 10_000.0,
                partial_rotary_factor: 1.0,
                rope_type: "default".to_string(),
            },
        );

        ModelArgs {
            model_type: "gemma4".to_string(),
            text_config: serde_json::json!({
                "model_type": "gemma4_text",
                "hidden_size": 4,
                "num_hidden_layers": 1,
                "intermediate_size": 8,
                "num_attention_heads": 2,
                "head_dim": 2,
                "rms_norm_eps": 1e-6,
                "vocab_size": 8,
                "vocab_size_per_layer_input": 0,
                "num_key_value_heads": 1,
                "num_global_key_value_heads": null,
                "num_kv_shared_layers": 0,
                "hidden_size_per_layer_input": 0,
                "rope_traditional": false,
                "rope_parameters": rope_parameters,
                "sliding_window": 8,
                "sliding_window_pattern": 1,
                "max_position_embeddings": 4096,
                "attention_k_eq_v": false,
                "final_logit_softcapping": null,
                "use_double_wide_mlp": false,
                "enable_moe_block": false,
                "num_experts": null,
                "top_k_experts": null,
                "moe_intermediate_size": null,
                "layer_types": [layer_type],
                "quantization": null
            }),
            eos_token_id: Some(serde_json::json!([1])),
            quantization: None,
            quantization_config: None,
        }
    }

    fn insert_tensor(weights: &mut WeightMap, name: &str, values: &[f32], shape: &[i32]) {
        weights.insert(name.to_string(), mlxcel_core::from_slice_f32(values, shape));
    }

    fn seq_values(len: usize, start: f32, step: f32) -> Vec<f32> {
        (0..len).map(|idx| start + idx as f32 * step).collect()
    }

    fn make_test_gemma4_weight_map() -> WeightMap {
        let mut weights = HashMap::new();
        insert_tensor(
            &mut weights,
            "language_model.model.embed_tokens.weight",
            &seq_values(32, 0.0, 0.1),
            &[8, 4],
        );
        insert_tensor(
            &mut weights,
            "language_model.model.layers.0.self_attn.q_proj.weight",
            &[
                0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5, 0.3, 0.4, 0.5, 0.6, 0.4, 0.5, 0.6, 0.7,
            ],
            &[4, 4],
        );
        insert_tensor(
            &mut weights,
            "language_model.model.layers.0.self_attn.k_proj.weight",
            &[0.7, 0.6, 0.5, 0.4, 0.6, 0.5, 0.4, 0.3],
            &[2, 4],
        );
        insert_tensor(
            &mut weights,
            "language_model.model.layers.0.self_attn.v_proj.weight",
            &[0.05, 0.10, 0.15, 0.20, 0.10, 0.15, 0.20, 0.25],
            &[2, 4],
        );
        insert_tensor(
            &mut weights,
            "language_model.model.layers.0.self_attn.o_proj.weight",
            &[
                0.20, 0.10, 0.30, 0.40, 0.10, 0.30, 0.20, 0.40, 0.40, 0.30, 0.10, 0.20, 0.30, 0.40,
                0.20, 0.10,
            ],
            &[4, 4],
        );
        insert_tensor(
            &mut weights,
            "language_model.model.layers.0.self_attn.q_norm.weight",
            &[1.0, 1.0],
            &[2],
        );
        insert_tensor(
            &mut weights,
            "language_model.model.layers.0.self_attn.k_norm.weight",
            &[1.0, 1.0],
            &[2],
        );
        insert_tensor(
            &mut weights,
            "language_model.model.layers.0.mlp.gate_proj.weight",
            &seq_values(32, 0.01, 0.01),
            &[8, 4],
        );
        insert_tensor(
            &mut weights,
            "language_model.model.layers.0.mlp.up_proj.weight",
            &seq_values(32, 0.02, 0.01),
            &[8, 4],
        );
        insert_tensor(
            &mut weights,
            "language_model.model.layers.0.mlp.down_proj.weight",
            &seq_values(32, 0.03, 0.01),
            &[4, 8],
        );
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            insert_tensor(
                &mut weights,
                &format!("language_model.model.layers.0.{norm}.weight"),
                &[1.0, 1.0, 1.0, 1.0],
                &[4],
            );
        }
        insert_tensor(
            &mut weights,
            "language_model.model.layers.0.layer_scalar",
            &[1.0],
            &[1],
        );
        insert_tensor(
            &mut weights,
            "language_model.model.norm.weight",
            &[1.0, 1.0, 1.0, 1.0],
            &[4],
        );
        weights
    }

    pub(super) fn build_wrapper() -> Gemma4Wrapper {
        build_wrapper_with_layer("sliding_attention")
    }

    pub(super) fn build_wrapper_with_bidirectional(
        layer_type: &str,
        mode: Option<&str>,
    ) -> Gemma4Wrapper {
        let mut args = make_test_gemma4_args_with_layer(layer_type);
        if let Some(mode) = mode {
            args.text_config["use_bidirectional_attention"] = serde_json::json!(mode);
        }
        let weights = make_test_gemma4_weight_map();
        Gemma4Wrapper::new(Gemma4Model::from_weights(&weights, &args).unwrap())
    }

    /// Tokens `t` and `4 + t` embed along axis `t`, the second twice as far, and
    /// both far enough that the layer (at most 4 along any axis) cannot turn the
    /// hidden state away from it.
    pub(super) fn build_wrapper_with_distinct_replies() -> Gemma4Wrapper {
        let mut table = [0.0; 32];
        for token in 0..8 {
            table[token * 4 + token % 4] = if token < 4 { 8.0 } else { 16.0 };
        }
        let mut weights = make_test_gemma4_weight_map();
        let name = "language_model.model.embed_tokens.weight";
        insert_tensor(&mut weights, name, &table, &[8, 4]);
        let args = make_test_gemma4_args_with_layer("sliding_attention");
        Gemma4Wrapper::new(Gemma4Model::from_weights(&weights, &args).unwrap())
    }

    pub(super) fn build_wrapper_with_layer(layer_type: &str) -> Gemma4Wrapper {
        let args = make_test_gemma4_args_with_layer(layer_type);
        let weights = make_test_gemma4_weight_map();
        Gemma4Wrapper::new(Gemma4Model::from_weights(&weights, &args).unwrap())
    }

    /// Tiny 3-layer Gemma 4 fixture with a per-layer input table
    /// (`hidden_size_per_layer_input == 2`). Shared with the VLM/Unified
    /// per-layer-input projection-order tests (#4273 item 3).
    pub(crate) fn build_per_layer_fixture_wrapper() -> Gemma4Wrapper {
        build_native_batch_wrapper()
    }

    pub(super) fn build_linear_mtp_dispatch_wrapper() -> Gemma4Wrapper {
        let args = make_test_gemma4_args_with_layer("sliding_attention");
        let weights = make_test_gemma4_weight_map();
        let mut model = Gemma4Model::from_weights(&weights, &args).unwrap();
        model.config.num_attention_heads = 32;
        model.config.num_key_value_heads = 16;
        model.config.num_global_key_value_heads = Some(4);
        model.config.head_dim = 256;
        model.config.global_head_dim = Some(512);
        Gemma4Wrapper::new(model)
    }

    fn make_native_batch_args() -> ModelArgs {
        ModelArgs {
            model_type: "gemma4".to_string(),
            text_config: serde_json::json!({
                "model_type": "gemma4_text",
                "hidden_size": 4,
                "num_hidden_layers": 3,
                "intermediate_size": 8,
                "num_attention_heads": 2,
                "head_dim": 2,
                "rms_norm_eps": 1e-6,
                "vocab_size": 8,
                "vocab_size_per_layer_input": 8,
                "num_key_value_heads": 1,
                "num_global_key_value_heads": null,
                "num_kv_shared_layers": 1,
                "hidden_size_per_layer_input": 2,
                "rope_traditional": false,
                "rope_parameters": {
                    "sliding_attention": {
                        "rope_theta": 10_000.0,
                        "partial_rotary_factor": 1.0,
                        "rope_type": "default"
                    },
                    "full_attention": {
                        "rope_theta": 10_000.0,
                        "partial_rotary_factor": 1.0,
                        "rope_type": "proportional"
                    }
                },
                "sliding_window": 8,
                "sliding_window_pattern": 2,
                "max_position_embeddings": 4096,
                "attention_k_eq_v": false,
                "final_logit_softcapping": null,
                "use_double_wide_mlp": false,
                "enable_moe_block": true,
                "num_experts": 2,
                "top_k_experts": 1,
                "moe_intermediate_size": 3,
                "layer_types": [
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention"
                ],
                "quantization": null
            }),
            eos_token_id: Some(serde_json::json!([1])),
            quantization: None,
            quantization_config: None,
        }
    }

    fn insert_shaped(weights: &mut WeightMap, name: &str, shape: &[i32], start: f32) {
        let len = shape.iter().map(|&dim| dim as usize).product();
        insert_tensor(weights, name, &seq_values(len, start, 0.003), shape);
    }

    fn make_native_batch_weights() -> WeightMap {
        let mut weights = HashMap::new();
        insert_shaped(
            &mut weights,
            "language_model.model.embed_tokens.weight",
            &[8, 4],
            0.01,
        );
        insert_shaped(
            &mut weights,
            "language_model.model.embed_tokens_per_layer.weight",
            &[8, 6],
            0.02,
        );
        insert_shaped(
            &mut weights,
            "language_model.model.per_layer_model_projection.weight",
            &[6, 4],
            0.03,
        );
        insert_tensor(
            &mut weights,
            "language_model.model.per_layer_projection_norm.weight",
            &[1.0, 1.0],
            &[2],
        );

        for layer in 0..3 {
            let prefix = format!("language_model.model.layers.{layer}");
            insert_shaped(
                &mut weights,
                &format!("{prefix}.self_attn.q_proj.weight"),
                &[4, 4],
                0.04 + layer as f32 * 0.01,
            );
            if layer < 2 {
                insert_shaped(
                    &mut weights,
                    &format!("{prefix}.self_attn.k_proj.weight"),
                    &[2, 4],
                    0.05 + layer as f32 * 0.01,
                );
                insert_shaped(
                    &mut weights,
                    &format!("{prefix}.self_attn.v_proj.weight"),
                    &[2, 4],
                    0.06 + layer as f32 * 0.01,
                );
                insert_tensor(
                    &mut weights,
                    &format!("{prefix}.self_attn.k_norm.weight"),
                    &[1.0, 1.0],
                    &[2],
                );
            }
            insert_shaped(
                &mut weights,
                &format!("{prefix}.self_attn.o_proj.weight"),
                &[4, 4],
                0.07 + layer as f32 * 0.01,
            );
            insert_tensor(
                &mut weights,
                &format!("{prefix}.self_attn.q_norm.weight"),
                &[1.0, 1.0],
                &[2],
            );

            for (projection, shape, start) in [
                ("gate_proj", [8, 4], 0.08),
                ("up_proj", [8, 4], 0.09),
                ("down_proj", [4, 8], 0.10),
            ] {
                insert_shaped(
                    &mut weights,
                    &format!("{prefix}.mlp.{projection}.weight"),
                    &shape,
                    start + layer as f32 * 0.01,
                );
            }
            for norm in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
                "post_feedforward_layernorm_1",
                "pre_feedforward_layernorm_2",
                "post_feedforward_layernorm_2",
                "post_per_layer_input_norm",
            ] {
                insert_tensor(
                    &mut weights,
                    &format!("{prefix}.{norm}.weight"),
                    &[1.0, 1.0, 1.0, 1.0],
                    &[4],
                );
            }
            insert_shaped(
                &mut weights,
                &format!("{prefix}.per_layer_input_gate.weight"),
                &[2, 4],
                0.11 + layer as f32 * 0.01,
            );
            insert_shaped(
                &mut weights,
                &format!("{prefix}.per_layer_projection.weight"),
                &[4, 2],
                0.12 + layer as f32 * 0.01,
            );
            insert_tensor(
                &mut weights,
                &format!("{prefix}.layer_scalar"),
                &[1.0],
                &[1],
            );

            insert_tensor(
                &mut weights,
                &format!("{prefix}.router.scale"),
                &[1.0, 1.0, 1.0, 1.0],
                &[4],
            );
            insert_shaped(
                &mut weights,
                &format!("{prefix}.router.proj.weight"),
                &[2, 4],
                0.13 + layer as f32 * 0.01,
            );
            insert_tensor(
                &mut weights,
                &format!("{prefix}.router.per_expert_scale"),
                &[1.0, 0.9],
                &[2],
            );
            for (projection, shape, start) in [
                ("gate_proj", [2, 3, 4], 0.14),
                ("up_proj", [2, 3, 4], 0.15),
                ("down_proj", [2, 4, 3], 0.16),
            ] {
                insert_shaped(
                    &mut weights,
                    &format!("{prefix}.experts.switch_glu.{projection}.weight"),
                    &shape,
                    start + layer as f32 * 0.01,
                );
            }
        }
        insert_tensor(
            &mut weights,
            "language_model.model.norm.weight",
            &[1.0, 1.0, 1.0, 1.0],
            &[4],
        );
        weights
    }

    fn build_native_batch_wrapper() -> Gemma4Wrapper {
        let args = make_native_batch_args();
        Gemma4Wrapper::new(
            Gemma4Model::from_weights(&make_native_batch_weights(), &args)
                .expect("native batch fixture must load"),
        )
    }

    fn array_to_vec_f32(arr: &mlxcel_core::MlxArray) -> Vec<f32> {
        let arr_f32 = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&arr_f32);
        let bytes = mlxcel_core::array_to_raw_bytes(&arr_f32);
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Repro for the #674 parity battery: a cache-level chunked prefill
    /// (consecutive multi-token forwards continuing from the model-owned
    /// caches) must produce the same final-position logits as one
    /// single-pass prefill, for both layer families, including chunks that
    /// EXCEED the sliding window (the real-model shape is chunk 2048 over
    /// window 1024; `window` = 4 with `chunk` = 8 reproduces that ratio).
    #[test]
    fn gemma4_chunked_prefill_matches_single_pass() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        for (layer_type, window) in [
            ("sliding_attention", 8),
            ("sliding_attention", 4),
            ("full_attention", 8),
        ] {
            let build = || {
                let mut args = make_test_gemma4_args_with_layer(layer_type);
                args.text_config["sliding_window"] = serde_json::json!(window);
                let weights = make_test_gemma4_weight_map();
                Gemma4Wrapper::new(Gemma4Model::from_weights(&weights, &args).unwrap())
            };
            let prompt: Vec<i32> = (0..24).map(|i| i % 7).collect();

            let single = build();
            let mut caches = single.make_caches();
            let input = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
            let s_logits = single.forward_last_logits(&input, &mut caches, None, prompt.len() - 1);
            let s_vals = array_to_vec_f32(s_logits.as_ref().unwrap());

            let chunked = build();
            let mut caches = chunked.make_caches();
            let mut c_logits = None;
            for piece in prompt.chunks(8) {
                let input = mlxcel_core::from_slice_i32(piece, &[1, piece.len() as i32]);
                let logits =
                    chunked.forward_last_logits(&input, &mut caches, None, piece.len() - 1);
                mlxcel_core::eval(&logits);
                c_logits = Some(logits);
            }
            let c_vals = array_to_vec_f32(c_logits.unwrap().as_ref().unwrap());

            assert!(
                c_vals.iter().all(|v| v.is_finite()),
                "{layer_type} window={window}: chunked prefill produced non-finite logits: {c_vals:?}"
            );
            let max_diff = s_vals
                .iter()
                .zip(&c_vals)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "{layer_type} window={window}: chunked prefill diverged from single-pass \
                 (max diff {max_diff}); single={s_vals:?} chunked={c_vals:?}"
            );
        }
    }

    /// Issue #1972: every `forward_last_logits*` entry point projects only the
    /// sampled row, and that row equals the same row of the full forward, at
    /// the last and an interior position, for both attention families. Each
    /// call gets a fresh wrapper because the wrapper owns its caches.
    #[test]
    fn gemma4_last_logits_match_the_sliced_full_forward() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        for layer_type in ["sliding_attention", "full_attention"] {
            let prompt: Vec<i32> = (0..12).map(|i| (i * 3) % 7).collect();
            let ids = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
            for pos in [prompt.len() - 1, prompt.len() / 2] {
                let row = |logits: &mlxcel_core::MlxArray| {
                    let shape = mlxcel_core::array_shape(logits);
                    let r = mlxcel_core::slice(
                        logits,
                        &[0, pos as i32, 0],
                        &[1, pos as i32 + 1, shape[2]],
                    );
                    array_to_vec_f32(r.as_ref().unwrap())
                };
                let max_diff = |a: &[f32], b: &[f32]| {
                    assert_eq!(a.len(), b.len(), "{layer_type} pos {pos}: shape mismatch");
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max)
                };

                let model = build_wrapper_with_layer(layer_type);
                let mut caches = model.make_caches();
                let want = row(model.forward(&ids, &mut caches, None).as_ref().unwrap());

                let model = build_wrapper_with_layer(layer_type);
                let mut caches = model.make_caches();
                let plain = model.forward_last_logits(&ids, &mut caches, None, pos);
                assert_eq!(mlxcel_core::array_shape(&plain)[1], 1);
                let d = max_diff(&array_to_vec_f32(plain.as_ref().unwrap()), &want);
                assert!(d < 1e-4, "{layer_type} plain at {pos}: max |diff| {d}");

                let model =
                    crate::models::pooled_model::Pooled::new(build_wrapper_with_layer(layer_type));
                let mut caches = model.make_caches();
                let seq = model.forward_last_logits_with_sequence_id(
                    &ids,
                    Some(SequenceId::from_raw(21)),
                    &mut caches,
                    None,
                    pos,
                );
                let d = max_diff(&array_to_vec_f32(seq.as_ref().unwrap()), &want);
                assert!(
                    d < 1e-4,
                    "{layer_type} sequence id at {pos}: max |diff| {d}"
                );

                let model = build_wrapper_with_layer(layer_type);
                let mut caches = model.make_caches();
                let embeds = model.embed_tokens(&ids).unwrap();
                let want_emb = row(model
                    .forward_with_embeddings(&ids, Some(&embeds), &mut caches, None)
                    .as_ref()
                    .unwrap());
                let model =
                    crate::models::pooled_model::Pooled::new(build_wrapper_with_layer(layer_type));
                let mut caches = model.make_caches();
                let emb = model.forward_last_logits_with_embeddings_and_sequence_id(
                    &ids,
                    Some(&embeds),
                    Some(SequenceId::from_raw(22)),
                    &mut caches,
                    None,
                    pos,
                );
                let d = max_diff(&array_to_vec_f32(emb.as_ref().unwrap()), &want_emb);
                assert!(d < 1e-4, "{layer_type} embeddings at {pos}: max |diff| {d}");
            }
        }
    }

    /// Issue #885 end-to-end parity: chunked prefill that feeds the server's
    /// chunk-local, offset-0 `create_padded_prefill_mask` on every CONTINUATION
    /// chunk (exactly what the scheduler passes for a model-owned-cache batching
    /// model, whose dummy cache view reports offset 0) must still match single-
    /// pass prefill. Before the fix that too-short caller mask was reused for
    /// both attention families and discarded by `trim_mask_to_keys`, dropping
    /// the causal / sliding-window alignment and collapsing sliding-window
    /// output into reserved `<unused...>` tokens. The fix rebuilds each family's
    /// mask from its cache's live window, so the pathological caller mask no
    /// longer corrupts attention. `window` = 4 with `chunk` = 8 reproduces the
    /// real-model over-window ratio (chunk 2048 over window 1024).
    #[test]
    fn gemma4_chunked_prefill_with_server_caller_mask_matches_single_pass() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        for (layer_type, window) in [
            ("sliding_attention", 4),
            ("sliding_attention", 8),
            ("full_attention", 8),
        ] {
            let build = || {
                let mut args = make_test_gemma4_args_with_layer(layer_type);
                args.text_config["sliding_window"] = serde_json::json!(window);
                let weights = make_test_gemma4_weight_map();
                Gemma4Wrapper::new(Gemma4Model::from_weights(&weights, &args).unwrap())
            };
            let prompt: Vec<i32> = (0..24).map(|i| i % 7).collect();

            let single = build();
            let mut caches = single.make_caches();
            let input = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
            let s_logits = single.forward_last_logits(&input, &mut caches, None, prompt.len() - 1);
            let s_vals = array_to_vec_f32(s_logits.as_ref().unwrap());

            let chunked = build();
            let mut caches = chunked.make_caches();
            let mut c_logits = None;
            for (chunk_idx, piece) in prompt.chunks(8).enumerate() {
                let input = mlxcel_core::from_slice_i32(piece, &[1, piece.len() as i32]);
                // Chunk 0 is a cold prefill (offset 0); continuation chunks get
                // the server's offset-0 chunk-local mask that triggered #885.
                let caller_mask = (chunk_idx > 0).then(|| {
                    mlxcel_core::utils::create_padded_prefill_mask(
                        piece.len() as i32,
                        piece.len() as i32,
                        0,
                    )
                });
                let mask_ref = caller_mask.as_ref().map(|m| m.as_ref().unwrap());
                let logits =
                    chunked.forward_last_logits(&input, &mut caches, mask_ref, piece.len() - 1);
                mlxcel_core::eval(&logits);
                c_logits = Some(logits);
            }
            let c_vals = array_to_vec_f32(c_logits.unwrap().as_ref().unwrap());

            assert!(
                c_vals.iter().all(|v| v.is_finite()),
                "{layer_type} window={window}: chunked prefill with the server caller mask \
                 produced non-finite logits: {c_vals:?}"
            );
            let max_diff = s_vals
                .iter()
                .zip(&c_vals)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "{layer_type} window={window}: chunked prefill with the server caller mask \
                 diverged from single-pass (max diff {max_diff}); single={s_vals:?} \
                 chunked={c_vals:?}"
            );
        }
    }

    /// `Gemma4Wrapper` must declare `supports_batching == true`
    /// so the server scheduler actually drives the batched-decode dispatch
    /// path that calls `forward_with_sequence_id` per row.
    #[test]
    fn gemma4_wrapper_supports_batching() {
        let wrapper = build_wrapper();
        assert!(
            wrapper.supports_batching(),
            "Gemma4Wrapper must support batching after (server batched decode \
             requires per-`SequenceId` cache isolation, which the wrapper now provides via \
             ModelOwnedSequenceState<Cache>)"
        );
    }

    /// `Gemma4Wrapper` must declare a `ModelOwned` sequence
    /// state layout so the cache pool allocates a placeholder
    /// (empty `Vec<KVCache>`) per sequence and the wrapper itself owns
    /// the real `Vec<Cache>` keyed on `SequenceId`. A `DenseKvCache`
    /// layout would crash because Gemma 4's sliding-window
    /// `RotatingKVCache` cannot be wired to scheduler-managed `KVCache`
    /// slices.
    #[test]
    fn gemma4_wrapper_uses_scheduler_owned_sequence_state_layout() {
        let wrapper = build_wrapper();
        let layout = wrapper.sequence_state_layout();
        assert_eq!(
            layout.backend,
            SequenceStateBackend::SchedulerOwned,
            "Gemma4Wrapper layout backend must be SchedulerOwned, got {:?}",
            layout.backend
        );
        let expected = SequenceStateLayout::scheduler_owned(1);
        assert_eq!(
            layout.backend, expected.backend,
            "layout helper must emit a SchedulerOwned descriptor"
        );
        assert!(
            wrapper.make_caches().is_empty(),
            "Gemma4Wrapper::make_caches() must return an empty Vec for SchedulerOwned layout"
        );
    }

    /// per-`SequenceId` cache isolation. Two sequences with
    /// distinct `SequenceId`s must produce row-correct logits even when
    /// driven through the same wrapper instance back-to-back.
    ///
    /// Prior to the wrapper held a single `RefCell<Vec<Cache>>`
    /// shared across every call, so seq B's first decode step would
    /// inherit seq A's KV state and produce wrong logits. After the
    /// fix, each `SequenceId` resolves to its own slot in
    /// `ModelOwnedSequenceState<Cache>` and the two rows behave
    /// independently.
    ///
    /// We assert this by:
    /// 1. Prefilling seq A (offset 0 → 2) and seq B (offset 0 → 2)
    ///    independently with different prompts.
    /// 2. Running one decode step on seq A, then one on seq B.
    /// 3. Comparing seq A's *re-run* logits (in a fresh wrapper, single
    ///    sequence, identical prompt + decode token) against the seq A
    ///    logits computed in step 2. They must match within tolerance —
    ///    if seq B's prefill leaked into seq A's cache, the logits in
    ///    step 2 would be polluted.
    #[test]
    #[ignore = "requires serial MLX execution"]
    fn gemma4_per_sequence_cache_isolation_no_cross_contamination() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        use crate::models::pooled_model::Pooled;

        // ---- Reference (single-sequence) run for seq A only. ----
        let reference = Pooled::new(build_wrapper());
        let seq_a_ref = SequenceId::from_raw(700);
        reference.prepare_sequence_state(seq_a_ref);

        // Prefill seq A: tokens [3, 4]
        let prefill_a = mlxcel_core::from_slice_i32(&[3, 4], &[1, 2]);
        let _ = reference.forward_with_sequence_id(&prefill_a, Some(seq_a_ref), &mut [], None);

        // Decode step: token [5]
        let decode_a = mlxcel_core::from_slice_i32(&[5], &[1, 1]);
        let logits_a_reference =
            reference.forward_with_sequence_id(&decode_a, Some(seq_a_ref), &mut [], None);
        let logits_a_reference_vec = array_to_vec_f32(logits_a_reference.as_ref().unwrap());

        // ---- Mixed-batch wrapper running BOTH seq A and seq B. ----
        let mixed = Pooled::new(build_wrapper());
        let seq_a = SequenceId::from_raw(701);
        let seq_b = SequenceId::from_raw(702);
        mixed.prepare_sequence_state(seq_a);
        mixed.prepare_sequence_state(seq_b);

        // Prefill seq A: tokens [3, 4]
        let prefill_a_mixed = mlxcel_core::from_slice_i32(&[3, 4], &[1, 2]);
        let _ = mixed.forward_with_sequence_id(&prefill_a_mixed, Some(seq_a), &mut [], None);

        // Prefill seq B: longer/different tokens [1, 2, 6]
        // explicitly requires the case where the two prompts differ in
        // length. If cache state leaks, seq A's offset would be stomped.
        let prefill_b_mixed = mlxcel_core::from_slice_i32(&[1, 2, 6], &[1, 3]);
        let _ = mixed.forward_with_sequence_id(&prefill_b_mixed, Some(seq_b), &mut [], None);

        // Now interleave decode: seq A decodes one step, seq B decodes
        // one step. The order does not matter — what matters is that
        // seq A's logits are unaffected by seq B's prior prefill.
        let decode_a_mixed = mlxcel_core::from_slice_i32(&[5], &[1, 1]);
        let logits_a_mixed =
            mixed.forward_with_sequence_id(&decode_a_mixed, Some(seq_a), &mut [], None);
        let decode_b_mixed = mlxcel_core::from_slice_i32(&[7], &[1, 1]);
        let _logits_b_mixed =
            mixed.forward_with_sequence_id(&decode_b_mixed, Some(seq_b), &mut [], None);

        let logits_a_mixed_vec = array_to_vec_f32(logits_a_mixed.as_ref().unwrap());

        assert_eq!(
            logits_a_reference_vec.len(),
            logits_a_mixed_vec.len(),
            "logits length must match between reference and mixed runs"
        );
        for (i, (&got, &want)) in logits_a_mixed_vec
            .iter()
            .zip(logits_a_reference_vec.iter())
            .enumerate()
        {
            let abs_err = (got - want).abs();
            let rel_err = abs_err / want.abs().max(1.0);
            assert!(
                abs_err < 1e-3 || rel_err < 1e-3,
                "logit[{i}] differs: mixed={got} vs reference={want} \
                 (abs={abs_err}, rel={rel_err}); seq B prefill must not leak \
                 into seq A's per-sequence cache slot"
            );
        }

        // Cleanup so the per-sequence map does not hold the cache state.
        mixed.release_sequence_state_by_id(seq_a);
        mixed.release_sequence_state_by_id(seq_b);
        reference.release_sequence_state_by_id(seq_a_ref);
    }

    /// The conditional fallback for prefill/masked wrapper calls preserves
    /// the established mixed-length per-row result.
    ///
    /// The serving single-token route is covered separately by the native
    /// batching regression below; this test pins the shared helper that VLM
    /// and Unified wrappers still use when native decode is ineligible.
    #[test]
    #[ignore = "requires serial MLX execution"]
    fn gemma4_mixed_length_batched_decode_matches_unbatched_baseline() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        use crate::models::pooled_model::Pooled;
        use crate::multimodal::batched_dispatch::forward_batched_with_seq_ids_dispatch;

        // ---- Unbatched baselines for two distinct sequences. ----
        let baseline = Pooled::new(build_wrapper());
        let seq_a = SequenceId::from_raw(900);
        let seq_b = SequenceId::from_raw(901);
        baseline.prepare_sequence_state(seq_a);
        baseline.prepare_sequence_state(seq_b);

        // Different-length prompts: the explicit reproducer.
        let prompt_a = mlxcel_core::from_slice_i32(&[3, 4], &[1, 2]);
        let prompt_b = mlxcel_core::from_slice_i32(&[1, 2, 6], &[1, 3]);
        let _ = baseline.forward_with_sequence_id(&prompt_a, Some(seq_a), &mut [], None);
        let _ = baseline.forward_with_sequence_id(&prompt_b, Some(seq_b), &mut [], None);

        // Decode one token per sequence under the baseline (sequential).
        let decode_a = mlxcel_core::from_slice_i32(&[5], &[1, 1]);
        let decode_b = mlxcel_core::from_slice_i32(&[7], &[1, 1]);
        let baseline_a = baseline.forward_with_sequence_id(&decode_a, Some(seq_a), &mut [], None);
        let baseline_b = baseline.forward_with_sequence_id(&decode_b, Some(seq_b), &mut [], None);
        let baseline_a_vec = array_to_vec_f32(baseline_a.as_ref().unwrap());
        let baseline_b_vec = array_to_vec_f32(baseline_b.as_ref().unwrap());

        // ---- Batched run via the per-row dispatch helper. ----
        let batched = Pooled::new(build_wrapper());
        let seq_a_b = SequenceId::from_raw(910);
        let seq_b_b = SequenceId::from_raw(911);
        batched.prepare_sequence_state(seq_a_b);
        batched.prepare_sequence_state(seq_b_b);

        // Prefill is still per-sequence — the batched-prefill path is
        // gated on `supports_batched_prefill` (false for Gemma 4) so the
        // scheduler walks each sequence individually first.
        let _ = batched.forward_with_sequence_id(&prompt_a, Some(seq_a_b), &mut [], None);
        let _ = batched.forward_with_sequence_id(&prompt_b, Some(seq_b_b), &mut [], None);

        // Drive the fallback directly. Gemma 4 VLM/Unified wrappers select it
        // for prefill, masks and pending multimodal per-layer inputs.
        let decode_batched = mlxcel_core::from_slice_i32(&[5, 7], &[2, 1]);
        let mut row_a_caches: Vec<mlxcel_core::layers::KVCache> = Vec::new();
        let mut row_b_caches: Vec<mlxcel_core::layers::KVCache> = Vec::new();
        let mut batch_caches: Vec<&mut [mlxcel_core::layers::KVCache]> =
            vec![row_a_caches.as_mut_slice(), row_b_caches.as_mut_slice()];
        let seq_ids = [seq_a_b, seq_b_b];
        let logits_batched = forward_batched_with_seq_ids_dispatch(
            &batched,
            &decode_batched,
            Some(&seq_ids),
            batch_caches.as_mut_slice(),
            None,
        );
        let shape = mlxcel_core::array_shape(&logits_batched);
        assert_eq!(
            shape,
            vec![2, 1, 8],
            "batched decode logits must be shape [B=2, T=1, V=8]"
        );

        // Slice out per-row logits and compare to the per-sequence baseline.
        let row_a = mlxcel_core::slice(&logits_batched, &[0, 0, 0], &[1, 1, 8]);
        let row_b = mlxcel_core::slice(&logits_batched, &[1, 0, 0], &[2, 1, 8]);
        let row_a_vec = array_to_vec_f32(row_a.as_ref().unwrap());
        let row_b_vec = array_to_vec_f32(row_b.as_ref().unwrap());

        for (i, (&got, &want)) in row_a_vec.iter().zip(baseline_a_vec.iter()).enumerate() {
            let abs_err = (got - want).abs();
            let rel_err = abs_err / want.abs().max(1.0);
            assert!(
                abs_err < 1e-3 || rel_err < 1e-3,
                "row A logit[{i}] differs: batched={got} vs unbatched={want} \
                 (abs={abs_err}, rel={rel_err}) — acceptance criterion 1 \
                 violated"
            );
        }
        for (i, (&got, &want)) in row_b_vec.iter().zip(baseline_b_vec.iter()).enumerate() {
            let abs_err = (got - want).abs();
            let rel_err = abs_err / want.abs().max(1.0);
            assert!(
                abs_err < 1e-3 || rel_err < 1e-3,
                "row B logit[{i}] differs: batched={got} vs unbatched={want} \
                 (abs={abs_err}, rel={rel_err}) — acceptance criterion 1 \
                 violated"
            );
        }

        baseline.release_sequence_state_by_id(seq_a);
        baseline.release_sequence_state_by_id(seq_b);
        batched.release_sequence_state_by_id(seq_a_b);
        batched.release_sequence_state_by_id(seq_b_b);
    }

    /// Native decode keeps the complete transformer graph batched while
    /// preserving row-local mixed caches and RoPE offsets. This one fixture
    /// covers sliding, proportional full, KV-shared, MoE, and per-layer-input
    /// layers; the longest row also rolls past the sliding window.
    #[test]
    #[ignore = "requires serial MLX execution"]
    fn gemma4_native_batched_decode_covers_mixed_layers_single_and_empty() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let model = crate::models::pooled_model::Pooled::new(build_native_batch_wrapper());
        assert_eq!(
            model.batched_decode_kind(),
            mlxcel_core::generate::BatchedDecodeKind::Native
        );
        crate::models::batched_decode_harness::assert_batched_decode_matches_sequential_with_ids(
            &model,
            &[&[1, 2], &[3, 4, 5, 6, 7], &[1, 2, 3, 4, 5, 6, 7, 1, 2, 3]],
            &[3, 6, 4],
            2e-3,
        );
        crate::models::batched_decode_harness::assert_single_row_batch_is_single_sequence_forward_with_ids(
            &model,
            &[1, 2, 3, 4],
            5,
        );
        crate::models::batched_decode_harness::assert_empty_batch_returns_empty_logits(&model);
    }

    /// Anonymous model-owned rows retain the historical serial fallback on
    /// one internal cache stack. This is intentionally not the independent
    /// identified-row contract exercised by the native regression above.
    #[test]
    #[ignore = "requires serial MLX execution"]
    fn gemma4_anonymous_multi_row_preserves_legacy_fallback_sequence() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let actual = build_native_batch_wrapper();
        let expected = build_native_batch_wrapper();
        let prompt = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
        let actual_prefill = actual.forward(&prompt, &mut [], None);
        let expected_prefill = expected.forward(&prompt, &mut [], None);
        mlxcel_core::eval(&actual_prefill);
        mlxcel_core::eval(&expected_prefill);

        let batched_tokens = mlxcel_core::from_slice_i32(&[3, 4], &[2, 1]);
        let mut row_a = Vec::new();
        let mut row_b = Vec::new();
        let mut rows = [row_a.as_mut_slice(), row_b.as_mut_slice()];
        let actual_logits = actual.forward_batched(&batched_tokens, &mut rows, None);

        let token_a = mlxcel_core::from_slice_i32(&[3], &[1, 1]);
        let token_b = mlxcel_core::from_slice_i32(&[4], &[1, 1]);
        let expected_a = expected.forward(&token_a, &mut [], None);
        let expected_b = expected.forward(&token_b, &mut [], None);
        let expected_logits = mlxcel_core::concatenate(&expected_a, &expected_b, 0);

        assert!(mlxcel_core::item_bool(&mlxcel_core::allclose(
            &actual_logits,
            &expected_logits,
            0.0,
            0.0,
        )));
    }

    /// `release_sequence_state_by_id` must drop the per-sequence cache
    /// slot. After release, `forward_with_sequence_id` for the same
    /// `SequenceId` must behave as if it were a fresh sequence (cache
    /// offset 0 — i.e. a re-prefill).
    ///
    /// This guards the scheduler's cleanup path
    /// (`scheduler.rs::release_sequence_caches`) which calls
    /// `release_sequence_state_by_id` after a sequence finishes.
    #[test]
    #[ignore = "requires serial MLX execution"]
    fn gemma4_release_sequence_state_drops_cached_state() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let wrapper = crate::models::pooled_model::Pooled::new(build_wrapper());
        let seq_id = SequenceId::from_raw(800);
        wrapper.prepare_sequence_state(seq_id);

        // Prefill some tokens to populate the per-seq cache slot.
        let prefill = mlxcel_core::from_slice_i32(&[3, 4, 5], &[1, 3]);
        let _ = wrapper.forward_with_sequence_id(&prefill, Some(seq_id), &mut [], None);

        // Capture decode logits BEFORE release.
        let decode = mlxcel_core::from_slice_i32(&[6], &[1, 1]);
        let logits_before = wrapper.forward_with_sequence_id(&decode, Some(seq_id), &mut [], None);
        let logits_before_vec = array_to_vec_f32(logits_before.as_ref().unwrap());

        // Release the slot.
        wrapper.release_sequence_state_by_id(seq_id);

        // Re-running the SAME prefill + decode under the same SequenceId
        // (now stale) must produce identical logits to a brand-new
        // prefill+decode in a fresh wrapper, since the slot was dropped.
        wrapper.prepare_sequence_state(seq_id);
        let _ = wrapper.forward_with_sequence_id(&prefill, Some(seq_id), &mut [], None);
        let logits_after = wrapper.forward_with_sequence_id(&decode, Some(seq_id), &mut [], None);
        let logits_after_vec = array_to_vec_f32(logits_after.as_ref().unwrap());

        assert_eq!(
            logits_before_vec.len(),
            logits_after_vec.len(),
            "logits length must match across release+reprefill"
        );
        for (i, (&before, &after)) in logits_before_vec
            .iter()
            .zip(logits_after_vec.iter())
            .enumerate()
        {
            let abs_err = (before - after).abs();
            let rel_err = abs_err / before.abs().max(1.0);
            assert!(
                abs_err < 1e-3 || rel_err < 1e-3,
                "logit[{i}] differs after release+reprefill: before={before} vs after={after} \
                 (abs={abs_err}, rel={rel_err}); release_sequence_state_by_id must drop \
                 per-seq cache state cleanly"
            );
        }

        wrapper.release_sequence_state_by_id(seq_id);
    }
}

/// Minimal text_config mirroring the Gemma 4 E2B real checkpoint
/// (trimmed to fields relevant for RoPE / layer-type dispatch).
fn real_gemma4_e2b_text_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "gemma4_text",
        "hidden_size": 1536,
        "num_hidden_layers": 35,
        "intermediate_size": 6144,
        "num_attention_heads": 8,
        "head_dim": 256,
        "global_head_dim": 512,
        "rms_norm_eps": 1e-6,
        "vocab_size": 262144,
        "vocab_size_per_layer_input": 262144,
        "num_key_value_heads": 1,
        "num_kv_shared_layers": 20,
        "hidden_size_per_layer_input": 256,
        "sliding_window": 512,
        "max_position_embeddings": 131072,
        "use_double_wide_mlp": true,
        "rope_parameters": {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1_000_000.0,
                "rope_type": "proportional"
            },
            "sliding_attention": {
                "rope_theta": 10_000.0,
                "rope_type": "default"
            }
        },
        // Real layer pattern from the checkpoint — 4 sliding then 1 full, repeated.
        "layer_types": [
            "sliding_attention", "sliding_attention", "sliding_attention",
            "sliding_attention", "full_attention",
            "sliding_attention", "sliding_attention", "sliding_attention",
            "sliding_attention", "full_attention",
            "sliding_attention", "sliding_attention", "sliding_attention",
            "sliding_attention", "full_attention",
            "sliding_attention", "sliding_attention", "sliding_attention",
            "sliding_attention", "full_attention",
            "sliding_attention", "sliding_attention", "sliding_attention",
            "sliding_attention", "full_attention",
            "sliding_attention", "sliding_attention", "sliding_attention",
            "sliding_attention", "full_attention",
            "sliding_attention", "sliding_attention", "sliding_attention",
            "sliding_attention", "full_attention"
        ]
    })
}

#[test]
fn gemma4_config_parses_real_checkpoint_rope_parameters() {
    // The primary regression target for make sure we can in fact
    // read `rope_type` out of the real checkpoint config without erroring,
    // and that both per-layer-type entries deserialize correctly.
    let cfg = parse_text_config(real_gemma4_e2b_text_config());

    let full = cfg
        .rope_parameters
        .get("full_attention")
        .expect("full_attention rope params must be present");
    assert_eq!(full.rope_type, "proportional");
    assert!((full.partial_rotary_factor - 0.25).abs() < 1e-6);
    assert!((full.rope_theta - 1_000_000.0).abs() < 1e-3);

    let sliding = cfg
        .rope_parameters
        .get("sliding_attention")
        .expect("sliding_attention rope params must be present");
    assert_eq!(sliding.rope_type, "default");
    // Sliding entries in the real checkpoint omit `partial_rotary_factor`;
    // the serde default should be 1.0.
    assert!((sliding.partial_rotary_factor - 1.0).abs() < 1e-6);
    assert!((sliding.rope_theta - 10_000.0).abs() < 1e-3);
}

#[test]
fn gemma4_text_only_overrides_resolve_under_the_adopted_prefix() {
    // A text-only mlx-lm export (issue #2996) keys its mixed-bit overrides by
    // `model.layers.N...`; its weights are renamed under `language_model.`
    // before the model asks for `language_model.model.layers.N...`.
    let args: ModelArgs = serde_json::from_value(serde_json::json!({
        "model_type": "gemma4_text",
        "text_config": real_gemma4_e2b_text_config(),
        "eos_token_id": [1],
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "model.layers.0.mlp.down_proj": {
                "group_size": 64,
                "bits": 8
            },
            "language_model.model.layers.1.mlp.down_proj": {
                "group_size": 32,
                "bits": 6
            },
            "model.layers.1.mlp.down_proj": {
                "group_size": 64,
                "bits": 8
            }
        }
    }))
    .expect("ModelArgs must deserialize root quantization overrides");

    let cfg = args.text_args();

    assert_eq!(
        cfg.quant_params_for("language_model.model.layers.0.mlp.down_proj"),
        QuantizationParams {
            group_size: 64,
            bits: 8
        },
        "a text-only override must reach the renamed module"
    );
    assert_eq!(
        cfg.quant_params_for("language_model.model.layers.1.mlp.down_proj"),
        QuantizationParams {
            group_size: 32,
            bits: 6
        },
        "the exact multimodal key wins over the text-only one"
    );
    assert_eq!(
        cfg.quant_params_for("language_model.model.layers.0.mlp.up_proj"),
        QuantizationParams {
            group_size: 64,
            bits: 4
        },
        "modules without overrides keep the root default"
    );
}

#[test]
fn gemma4_root_quantization_preserves_per_module_overrides() {
    let args: ModelArgs = serde_json::from_value(serde_json::json!({
        "model_type": "gemma4",
        "text_config": real_gemma4_e2b_text_config(),
        "eos_token_id": [1],
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "language_model.model.layers.0.mlp.gate_proj": {
                "group_size": 32,
                "bits": 4
            },
            "language_model.model.layers.0.mlp.down_proj": {
                "group_size": 64,
                "bits": 8
            }
        }
    }))
    .expect("ModelArgs must deserialize root quantization overrides");

    let cfg = args.text_args();

    assert_eq!(
        cfg.quant_params_for("language_model.model.layers.0.mlp.gate_proj"),
        QuantizationParams {
            group_size: 32,
            bits: 4
        },
        "explicit gs32 module override must be passed to the loader instead of \
         being mis-inferred from tensor shapes"
    );
    assert_eq!(
        cfg.quant_params_for("language_model.model.layers.0.mlp.down_proj"),
        QuantizationParams {
            group_size: 64,
            bits: 8
        },
        "mixed 8-bit down_proj override must survive root->text config promotion"
    );
    assert_eq!(
        cfg.quant_params_for("language_model.model.layers.0.mlp.up_proj"),
        QuantizationParams {
            group_size: 64,
            bits: 4
        },
        "modules without overrides must retain the root default"
    );
}

#[test]
fn gemma4_rope_parameters_rope_type_defaults_when_absent() {
    // Older / simpler configs that omit `rope_type` entirely must still
    // deserialize and default to "default".
    let params: RopeParameters = serde_json::from_value(serde_json::json!({
        "rope_theta": 10_000.0,
        "partial_rotary_factor": 1.0
    }))
    .expect("RopeParameters must deserialize without rope_type");
    assert_eq!(params.rope_type, "default");
}

#[test]
fn gemma4_proportional_rope_freqs_match_python_semantics() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Lock in the numerical semantics Case A:
    //
    //   freqs[i] = base^(2 * i / head_dim)   for i in [0, rope_angles)
    //
    // with rope_angles = int(partial_rotary_factor * head_dim / 2), followed
    // by an `inf` tail that disables rotation for the remaining pairs. The
    // denominator is the FULL head_dim — this is what distinguishes
    // "proportional" RoPE from the default `nn.RoPE(rope_dims)` form.
    //
    // If this test regresses, it means the RoPE frequencies diverged from
    // upstream `mlx_vlm.models.gemma4.rope_utils.ProportionalRoPE`, which
    // is exactly the hazard that motivated.
    let head_dim = 256_i32;
    let prf = 0.25_f32;
    let base = 1_000_000.0_f32;
    let factor = 1.0_f32;

    let freqs = mlxcel_core::rope_proportional::compute_proportional_rope_freqs(
        head_dim, prf, base, factor,
    )
    .expect("freqs must exist for prf=0.25");
    mlxcel_core::eval(&freqs);

    // For head_dim=256 and prf=0.25, rope_angles = 32, but upstream pads the
    // table to head_dim/2 with `inf`.
    assert_eq!(
        mlxcel_core::array_shape(&freqs),
        vec![128],
        "freqs length must equal head_dim / 2"
    );

    // Pull the values back to host and spot-check a handful of entries.
    let freqs_f32 = mlxcel_core::astype(&freqs, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&freqs_f32);
    let freq_bytes = mlxcel_core::array_to_raw_bytes(&freqs_f32);
    assert_eq!(freq_bytes.len(), 128 * 4);
    let freq_values: Vec<f32> = freq_bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    assert_eq!(freq_values.len(), 128);

    for (i, &got) in freq_values.iter().take(32).enumerate() {
        let expected = base.powf((2 * i) as f32 / head_dim as f32);
        let rel = (got - expected).abs() / expected.max(1.0);
        assert!(
            rel < 1e-4,
            "freqs[{i}] expected {expected}, got {got} (rel err {rel})"
        );
    }
    for (i, &got) in freq_values.iter().enumerate().skip(32) {
        assert!(
            got.is_infinite() && got.is_sign_positive(),
            "freqs[{i}] must be +inf"
        );
    }

    // Sanity: the second-to-last entry is noticeably smaller than
    // `base^(rotated_dims/head_dim)` in the default (non-proportional) form.
    // If mlxcel regressed to the default form, exponents would be normalized
    // by `rope_dims = 64` instead of `head_dim = 256`, giving
    //     default[i=15] = base^(30/64)  ≈ 1148
    //     proportional[i=15] = base^(30/256) ≈ 14.7
    // i.e. a ~78x larger value — a regression would be immediately obvious.
    let default_formula = base.powf(30.0 / 64.0);
    assert!(
        freq_values[15] < default_formula / 10.0,
        "freqs[15]={}, should be far smaller than default-RoPE formula ({}); \
         likely regression to non-proportional semantics",
        freq_values[15],
        default_formula,
    );
}

// -----------------------------------------------------------------
// Exact-prefix snapshot prompt-cache support for Gemma 4's model-owned
// heterogeneous caches.
mod snapshot_prompt_cache {
    use crate::models::gemma4::Cache;
    use mlxcel_core::cache::SequenceId;
    use mlxcel_core::generate::{LanguageModel, ModelStateSnapshot};
    use mlxcel_core::layers::{KVCache, RotatingKVCache};

    fn token(value: f32) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
        mlxcel_core::from_slice_f32(&[value], &[1, 1, 1, 1])
    }

    fn to_vec_f32(arr: &mlxcel_core::MlxArray) -> Vec<f32> {
        let arr_f32 = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&arr_f32);
        mlxcel_core::array_to_raw_bytes(&arr_f32)
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn gemma4_snapshot_restores_standard_kv_cache() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let mut source = Cache::Standard(KVCache::new());
        if let Cache::Standard(cache) = &mut source {
            let keys = mlxcel_core::from_slice_f32(&[1.0, 2.0, 3.0], &[1, 1, 3, 1]);
            let values = mlxcel_core::from_slice_f32(&[10.0, 20.0, 30.0], &[1, 1, 3, 1]);
            cache.update_and_fetch(keys, values);
            assert_eq!(cache.seq_len(), 3);
        }

        let mut snapshot = ModelStateSnapshot::new("gemma4", 3);
        source
            .snapshot_into(&mut snapshot, "layer0")
            .expect("standard cache snapshot must succeed");

        let mut restored = Cache::Standard(KVCache::new());
        restored
            .restore_from(&snapshot, "layer0")
            .expect("standard cache restore must succeed");

        let Cache::Standard(restored_cache) = &restored else {
            unreachable!()
        };
        assert_eq!(restored_cache.offset, 3);
        assert_eq!(restored_cache.seq_len(), 3);
        let keys = restored_cache.keys.as_ref().unwrap();
        let values = restored_cache.values.as_ref().unwrap();
        assert!(mlxcel_core::array_shape(keys)[2] >= 3);
        assert!(mlxcel_core::array_shape(values)[2] >= 3);
        let live_keys = mlxcel_core::slice(keys, &[0, 0, 0, 0], &[1, 1, 3, 1]);
        let live_values = mlxcel_core::slice(values, &[0, 0, 0, 0], &[1, 1, 3, 1]);
        assert_eq!(to_vec_f32(live_keys.as_ref().unwrap()), vec![1.0, 2.0, 3.0]);
        assert_eq!(
            to_vec_f32(live_values.as_ref().unwrap()),
            vec![10.0, 20.0, 30.0]
        );
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn gemma4_snapshot_restores_rotating_ring_metadata() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let mut source = Cache::Rotating(RotatingKVCache::new(4));
        if let Cache::Rotating(cache) = &mut source {
            for i in 0..6 {
                cache.update_and_fetch(token(i as f32), token((i * 10) as f32));
            }
            assert_eq!(cache.offset, 6);
            assert_eq!(cache.visible_len(), 4);
            assert_eq!(cache.logical_start(), 2);
            assert_eq!(cache.buffer_write_idx(), 2);
        }

        let mut snapshot = ModelStateSnapshot::new("gemma4", 6);
        source
            .snapshot_into(&mut snapshot, "layer0")
            .expect("rotating cache snapshot must succeed");

        let mut restored = Cache::Rotating(RotatingKVCache::new(4));
        restored
            .restore_from(&snapshot, "layer0")
            .expect("rotating cache restore must succeed");

        let Cache::Rotating(restored_cache) = &restored else {
            unreachable!()
        };
        assert_eq!(restored_cache.offset, 6);
        assert_eq!(restored_cache.visible_len(), 4);
        assert_eq!(restored_cache.logical_start(), 2);
        assert_eq!(restored_cache.buffer_write_idx(), 2);

        let (source_k, source_v) = match &mut source {
            Cache::Rotating(cache) => cache.update_and_fetch(token(6.0), token(60.0)),
            _ => unreachable!(),
        };
        let (restored_k, restored_v) = match &mut restored {
            Cache::Rotating(cache) => cache.update_and_fetch(token(6.0), token(60.0)),
            _ => unreachable!(),
        };
        assert_eq!(
            mlxcel_core::array_shape(&source_k),
            mlxcel_core::array_shape(&restored_k)
        );
        assert_eq!(
            mlxcel_core::array_shape(&source_v),
            mlxcel_core::array_shape(&restored_v)
        );
        assert_eq!(
            to_vec_f32(source_k.as_ref().unwrap()),
            to_vec_f32(restored_k.as_ref().unwrap())
        );
        assert_eq!(
            to_vec_f32(source_v.as_ref().unwrap()),
            to_vec_f32(restored_v.as_ref().unwrap())
        );
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn gemma4_snapshot_reuse_restores_decode_logits() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        use crate::models::pooled_model::Pooled;

        let source = Pooled::new(super::build_synthetic_wrapper().without_paged_sliding());
        assert!(source.supports_snapshot_reuse());
        let seq_a = SequenceId::from_raw(910);
        source.prepare_sequence_state(seq_a);
        let prompt = mlxcel_core::from_slice_i32(&[1, 2, 3], &[1, 3]);
        let _ = source.forward_with_sequence_id(&prompt, Some(seq_a), &mut [], None);
        let snapshot = source
            .snapshot_sequence_state(seq_a, 3)
            .expect("Gemma 4 wrapper must donate a non-empty snapshot");

        let restored = Pooled::new(super::build_synthetic_wrapper().without_paged_sliding());
        let seq_b = SequenceId::from_raw(911);
        restored.prepare_sequence_state(seq_b);
        restored
            .restore_sequence_state(seq_b, &snapshot)
            .expect("Gemma 4 wrapper must restore its own snapshot");

        let decode = mlxcel_core::from_slice_i32(&[4], &[1, 1]);
        let logits_source = source.forward_with_sequence_id(&decode, Some(seq_a), &mut [], None);
        let logits_restored =
            restored.forward_with_sequence_id(&decode, Some(seq_b), &mut [], None);
        let source_vec = to_vec_f32(logits_source.as_ref().unwrap());
        let restored_vec = to_vec_f32(logits_restored.as_ref().unwrap());
        assert_eq!(source_vec.len(), restored_vec.len());
        for (i, (&got, &want)) in restored_vec.iter().zip(source_vec.iter()).enumerate() {
            let abs = (got - want).abs();
            let rel = abs / want.abs().max(1.0);
            assert!(
                abs < 1e-3 || rel < 1e-3,
                "logit[{i}] differs after Gemma 4 snapshot restore: restored={got}, source={want}, abs={abs}, rel={rel}"
            );
        }
    }

    // -- partial (truncating) restore, issue #1145 ------------------------
    //
    // The fixture is one sliding-attention layer with sliding_window = 8, so
    // a prefill under 8 tokens leaves the ring unwrapped and a prefill past it
    // does not. That is the whole decision boundary in miniature.

    fn prefill(
        wrapper: &crate::models::pooled_model::Pooled<super::super::Gemma4Wrapper>,
        seq: SequenceId,
        ids: &[i32],
    ) {
        wrapper.prepare_sequence_state(seq);
        let prompt = mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32]);
        let _ = wrapper.forward_with_sequence_id(&prompt, Some(seq), &mut [], None);
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn gemma31b_buffered_mtp_cache_cannot_donate_prompt_snapshot() {
        use crate::models::pooled_model::Pooled;

        let source = Pooled::new(super::build_synthetic_wrapper().without_paged_sliding());
        let seq = SequenceId::from_raw(919);
        prefill(&source, seq, &[1, 2, 3, 4, 5]);
        let snapshot = source.snapshot_sequence_state(seq, 5).unwrap();

        // Populate the dispatch-only geometry fixture from a valid tiny-model
        // snapshot. No forward call uses its synthetic head configuration.
        let wrapper = Pooled::new(
            super::build_synthetic_wrapper_for_linear_mtp_only().without_paged_sliding(),
        );
        wrapper.restore_sequence_state(seq, &snapshot).unwrap();
        assert!(wrapper.mtp_requires_linear_singleton());
        assert!(wrapper.snapshot_sequence_state(seq, 5).is_some());

        wrapper.with_layer_state_mut(seq, |state| {
            wrapper.enable_mtp_rotating_cache_buffer(Some(state), 4);
        });
        assert!(wrapper.snapshot_sequence_state(seq, 5).is_none());
        let offset =
            wrapper.with_layer_state_mut(seq, |state| wrapper.sequence_kv_offset(Some(state)));
        assert_eq!(offset, 5);
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn gemma4_reports_truncatable_only_while_the_sliding_layer_is_unwrapped() {
        let wrapper = crate::models::pooled_model::Pooled::new(
            super::build_synthetic_wrapper().without_paged_sliding(),
        );

        let unwrapped = SequenceId::from_raw(920);
        prefill(&wrapper, unwrapped, &[1, 2, 3, 4, 5]);
        let snap = wrapper
            .snapshot_sequence_state(unwrapped, 5)
            .expect("snapshot");
        assert!(wrapper.snapshot_truncatable_to(&snap, 3));
        assert!(
            wrapper.snapshot_truncatable_to(&snap, 5),
            "no-op truncation"
        );
        assert!(
            !wrapper.snapshot_truncatable_to(&snap, 6),
            "cannot invent tokens the snapshot never held"
        );

        // Past the sliding window the ring has dropped its oldest entries, so
        // the prefix a truncation would need is simply gone.
        let wrapped = SequenceId::from_raw(921);
        prefill(&wrapper, wrapped, &[1, 2, 3, 4, 5, 6, 7, 1, 2, 3]);
        let wrapped_snap = wrapper
            .snapshot_sequence_state(wrapped, 10)
            .expect("snapshot");
        assert!(
            !wrapper.snapshot_truncatable_to(&wrapped_snap, 5),
            "a wrapped sliding layer must decline"
        );
        assert!(
            wrapper
                .restore_sequence_state_truncated(SequenceId::from_raw(922), &wrapped_snap, 5)
                .is_err(),
            "the restore re-checks rather than trusting the caller"
        );
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn gemma4_full_attention_layers_truncate_past_the_sliding_window() {
        // Full-attention layers keep every token, so the window bound that
        // constrains sliding layers does not apply to them.
        let wrapper = crate::models::pooled_model::Pooled::new(
            super::build_synthetic_wrapper_with_layer("full_attention"),
        );
        let seq = SequenceId::from_raw(930);
        prefill(&wrapper, seq, &[1, 2, 3, 4, 5, 6, 7, 1, 2, 3]);
        let snap = wrapper.snapshot_sequence_state(seq, 10).expect("snapshot");
        assert!(wrapper.snapshot_truncatable_to(&snap, 4));
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn gemma4_truncation_tolerates_layers_that_stored_nothing() {
        // KV-shared layers compute only Q and borrow K/V from an earlier
        // layer, so they never populate their own cache: `snapshot_into`
        // skips them and `restore_from` leaves them fresh. Truncation has to
        // treat that as a no-op. gemma-4-e2b-it-4bit hits this on layer 15,
        // and a single-layer synthetic fixture cannot reach it, so the case
        // is pinned directly on the cache type.
        let empty_rotating = Cache::Rotating(RotatingKVCache::new(8));
        assert!(!empty_rotating.is_populated());
        let mut empty_rotating = empty_rotating;
        empty_rotating
            .truncate_to(34)
            .expect("an unpopulated rotating layer truncates to a no-op");

        let mut empty_standard = Cache::Standard(KVCache::new());
        assert!(!empty_standard.is_populated());
        empty_standard
            .truncate_to(34)
            .expect("an unpopulated standard layer truncates to a no-op");

        // A populated layer still rejects a target past what it holds.
        let mut populated = Cache::Standard(KVCache::new());
        if let Cache::Standard(cache) = &mut populated {
            let keys = mlxcel_core::from_slice_f32(&[1.0, 2.0], &[1, 1, 2, 1]);
            let values = mlxcel_core::from_slice_f32(&[10.0, 20.0], &[1, 1, 2, 1]);
            cache.update_and_fetch(keys, values);
        }
        assert!(populated.is_populated());
        assert!(
            populated.truncate_to(34).is_err(),
            "an empty-layer no-op must not become a blanket bypass"
        );
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn gemma4_truncated_restore_matches_a_cold_prefill_of_the_same_prefix() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        use crate::models::pooled_model::Pooled;

        // The correctness bar for issue #1145: adopting a snapshot truncated
        // to N tokens must decode identically to having only ever prefilled
        // those N tokens. Anything less makes the optimization a correctness
        // bug that only shows up as degraded output.
        let source = Pooled::new(super::build_synthetic_wrapper().without_paged_sliding());
        let seq_full = SequenceId::from_raw(940);
        prefill(&source, seq_full, &[1, 2, 3, 4, 5]);
        let snap = source
            .snapshot_sequence_state(seq_full, 5)
            .expect("snapshot");

        let adopted = Pooled::new(super::build_synthetic_wrapper().without_paged_sliding());
        let seq_adopted = SequenceId::from_raw(941);
        adopted.prepare_sequence_state(seq_adopted);
        adopted
            .restore_sequence_state_truncated(seq_adopted, &snap, 3)
            .expect("truncating restore must succeed for an unwrapped ring");

        let control = Pooled::new(super::build_synthetic_wrapper().without_paged_sliding());
        let seq_control = SequenceId::from_raw(942);
        prefill(&control, seq_control, &[1, 2, 3]);

        let decode = mlxcel_core::from_slice_i32(&[6], &[1, 1]);
        let adopted_logits =
            adopted.forward_with_sequence_id(&decode, Some(seq_adopted), &mut [], None);
        let control_logits =
            control.forward_with_sequence_id(&decode, Some(seq_control), &mut [], None);
        let got = to_vec_f32(adopted_logits.as_ref().unwrap());
        let want = to_vec_f32(control_logits.as_ref().unwrap());
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            let abs = (g - w).abs();
            let rel = abs / w.abs().max(1.0);
            assert!(
                abs < 1e-3 || rel < 1e-3,
                "logit[{i}] differs between an adopted truncated prefix and a cold prefill of the same prefix: adopted={g}, cold={w}, abs={abs}, rel={rel}"
            );
        }
    }
}

// -----------------------------------------------------------------
// Gemma 4 MTP target hooks — `rollback_speculative_cache`
// + sink-aware forward.
//
// The tests below cover the cache-rewind primitives in isolation
// (`RotatingKVCache::trim` + `Cache::zero_partial_accept_tail`) and
// then exercise the sink path end-to-end through the synthetic
// 1-layer Gemma 4 fixture defined in the `cache_isolation` sub-module
// above (the same fixture's batching tests use). The
// sink-path test is gated on serial MLX execution because the
// fixture's forward pass touches the global MLX runtime.
mod mtp_hooks {
    use crate::models::gemma4::Cache;
    use mlxcel_core::layers::{KVCache, RotatingKVCache};

    /// `RotatingKVCache::trim(n)` must rewind both the monotonic
    /// `offset` and the internal write index (`buffer_write_idx`)
    /// — Python's `trim` rewinds both `self.offset` and `self._idx`.
    /// Without rewinding `_idx`, a subsequent `update_and_fetch` would
    /// overwrite the WRONG buffer slot after rollback.
    #[test]
    fn rotating_kv_cache_trim_rewinds_offset_and_idx() {
        let mut cache = RotatingKVCache::new(32);
        // Prefill 4 tokens via single-token updates (each goes through
        // `update_in_place`, advancing `offset` and `idx` by 1 apiece).
        let val = |x: f32| mlxcel_core::from_slice_f32(&[x], &[1, 1, 1, 1]);
        cache.update_and_fetch(val(1.0), val(10.0));
        cache.update_and_fetch(val(2.0), val(20.0));
        cache.update_and_fetch(val(3.0), val(30.0));
        cache.update_and_fetch(val(4.0), val(40.0));
        assert_eq!(cache.offset, 4);
        assert_eq!(cache.buffer_write_idx(), 4);

        // Trim the last 3 tokens (mirrors a verify pass where only 1
        // of 4 speculated tokens was accepted: trim = block_size - n =
        // 4 - 1 = 3).
        let n_trimmed = cache.trim(3);
        assert_eq!(n_trimmed, 3);
        assert_eq!(cache.offset, 1);
        assert_eq!(
            cache.buffer_write_idx(),
            1,
            "trim must rewind buffer_write_idx so the next update overwrites the correct slot"
        );

        // Trim more than what's live: clamps to the live window.
        let n_trimmed = cache.trim(10);
        assert_eq!(n_trimmed, 1);
        assert_eq!(cache.offset, 0);
        assert_eq!(cache.buffer_write_idx(), 0);

        // Trim on an empty cache: no-op.
        let n_trimmed = cache.trim(5);
        assert_eq!(n_trimmed, 0);
        assert_eq!(cache.offset, 0);
        assert_eq!(cache.buffer_write_idx(), 0);

        // Negative / zero argument: no-op (matches `if n <= 0` guard).
        let mut cache2 = RotatingKVCache::new(32);
        cache2.update_and_fetch(val(1.0), val(10.0));
        cache2.update_and_fetch(val(2.0), val(20.0));
        let pre_offset = cache2.offset;
        let pre_idx = cache2.buffer_write_idx();
        assert_eq!(cache2.trim(0), 0);
        assert_eq!(cache2.trim(-3), 0);
        assert_eq!(cache2.offset, pre_offset);
        assert_eq!(cache2.buffer_write_idx(), pre_idx);
    }

    /// Read the dense scalar at index `[b, h, t, d]` from a 4-D MLX
    /// array, casting to f32. The cache buffers in the tests below
    /// live in fp16 (the default `KVCacheMode::Fp16` path); fetching
    /// through f32 is the cheapest way to verify per-cell content
    /// without depending on bf16/f16 binary representations.
    fn at(arr: &mlxcel_core::MlxArray, indices: &[i32; 4]) -> f32 {
        let stops = [
            indices[0] + 1,
            indices[1] + 1,
            indices[2] + 1,
            indices[3] + 1,
        ];
        let cell = mlxcel_core::slice(arr, indices, &stops);
        let cell_f32 = mlxcel_core::astype(&cell, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::item_f32(&cell_f32)
    }

    /// Build a [B, H=1, max_size, D=1] rotating cache primed with
    /// monotonically increasing values per row so we can detect which
    /// cells got zeroed. Row 0 uses positive values (1..=max_size);
    /// row 1 uses negative values (-1..=-max_size). The distinct sign
    /// per row makes assertions readable.
    ///
    /// Strategy: drive `update_and_fetch` with junk values `write_idx`
    /// times so the internal `idx` advances to the desired write
    /// position (and the rotating-cache state machine is in a known
    /// good state), then overwrite the now-allocated `keys` / `values`
    /// buffers with our primed content. `idx == offset` while the
    /// buffer hasn't wrapped (the common rollback regime), which is
    /// what every Gemma 4 MTP rollback call hits.
    fn build_primed_rotating_cache(max_size: i32, write_idx: i32, batch: i32) -> RotatingKVCache {
        let total = (batch * max_size) as usize;
        let mut k_vals: Vec<f32> = Vec::with_capacity(total);
        let mut v_vals: Vec<f32> = Vec::with_capacity(total);
        for bi in 0..batch {
            for t in 0..max_size {
                let sign: f32 = if bi == 0 { 1.0 } else { -1.0 };
                k_vals.push(sign * (t as f32 + 1.0));
                v_vals.push(sign * 10.0 * (t as f32 + 1.0));
            }
        }
        let shape = [batch, 1, max_size, 1];

        let mut warmed = RotatingKVCache::new(max_size);
        let val = |x: f32| {
            let v: Vec<f32> = vec![x; batch as usize];
            mlxcel_core::from_slice_f32(&v, &[batch, 1, 1, 1])
        };
        for _ in 0..write_idx {
            warmed.update_and_fetch(val(0.0), val(0.0));
        }
        warmed.keys = Some(mlxcel_core::from_slice_f32(&k_vals, &shape));
        warmed.values = Some(mlxcel_core::from_slice_f32(&v_vals, &shape));
        debug_assert_eq!(warmed.offset, write_idx);
        debug_assert_eq!(warmed.buffer_write_idx(), write_idx);
        warmed
    }

    /// Per-row tail-zero must zero ONLY rows whose accept count is
    /// below `max(accepted)`. With block_size = 4, accepted = [3, 1]:
    /// max_a = 3, n = 4, verify_start = kv_len - 4 = 0, ve = [4, 2].
    /// Row 0: start = 0 + 4 = 4 == kv_len -> no zero (full-accept).
    /// Row 1: start = 0 + 2 = 2 < 4 -> zero positions [2, 4) in row 1.
    #[test]
    #[ignore = "requires serial MLX execution"]
    fn cache_zero_partial_accept_tail_zeros_only_partial_rows_in_rotating() {
        let warmed = build_primed_rotating_cache(
            /*max_size=*/ 8, /*write_idx=*/ 4, /*batch=*/ 2,
        );
        let mut cache = Cache::Rotating(warmed);
        let valid_ends = vec![4i32, 2i32];
        cache
            .zero_partial_accept_tail(&valid_ends, /*block_size=*/ 4)
            .expect("zero_partial_accept_tail must succeed on well-formed input");

        let rotating = match &cache {
            Cache::Rotating(c) => c,
            _ => unreachable!(),
        };
        let keys = rotating.keys.as_ref().unwrap();
        let values = rotating.values.as_ref().unwrap();

        // Row 0: untouched — original values at positions 0..4 are
        // 1.0, 2.0, 3.0, 4.0 in keys (positive sign).
        for t in 0..4 {
            let k = at(keys, &[0, 0, t, 0]);
            let v = at(values, &[0, 0, t, 0]);
            assert!(
                (k - (t as f32 + 1.0)).abs() < 1e-3,
                "row 0 K[{t}] must be unchanged, got {k}, expected {}",
                t as f32 + 1.0
            );
            assert!(
                (v - 10.0 * (t as f32 + 1.0)).abs() < 1e-3,
                "row 0 V[{t}] must be unchanged, got {v}"
            );
        }
        // Row 1: positions 0..2 untouched (still negative-signed),
        // positions 2..4 zeroed.
        for t in 0..2 {
            let k = at(keys, &[1, 0, t, 0]);
            let v = at(values, &[1, 0, t, 0]);
            assert!(
                (k - (-(t as f32 + 1.0))).abs() < 1e-3,
                "row 1 K[{t}] must be unchanged (pre-verify), got {k}"
            );
            assert!(
                (v - (-10.0 * (t as f32 + 1.0))).abs() < 1e-3,
                "row 1 V[{t}] must be unchanged (pre-verify), got {v}"
            );
        }
        for t in 2..4 {
            let k = at(keys, &[1, 0, t, 0]);
            let v = at(values, &[1, 0, t, 0]);
            assert!(
                k.abs() < 1e-3,
                "row 1 K[{t}] must be zeroed (partial-accept tail), got {k}"
            );
            assert!(
                v.abs() < 1e-3,
                "row 1 V[{t}] must be zeroed (partial-accept tail), got {v}"
            );
        }
    }

    /// `Cache::Standard` (dense `KVCache`) must be a no-op for
    /// `zero_partial_accept_tail` — Python's hook gates per-row
    /// zeroing on `hasattr(c, "_idx")`, which only `RotatingKVCache`
    /// exposes. The dense cache's monotonic trim is sufficient on its
    /// own because subsequent decode steps overwrite the trimmed
    /// slots.
    #[test]
    fn cache_zero_partial_accept_tail_is_no_op_for_standard_kv() {
        let mut cache = Cache::Standard(KVCache::new());
        // Empty standard cache: still a no-op (no err).
        let valid_ends = vec![1i32, 2i32];
        cache
            .zero_partial_accept_tail(&valid_ends, 4)
            .expect("Standard cache must accept zero_partial_accept_tail as a no-op");
    }

    /// Sink-aware forward must populate `hidden_sink` (last-layer
    /// pre-norm) and `shared_kv_sink["sliding_attention"]` (the only
    /// attention type in the synthetic 1-layer fixture). Asserts on
    /// shapes only — the synthetic weights are not tuned for any
    /// specific output value, but the shape contract is what the MTP
    /// drafter binds against.
    #[test]
    #[ignore = "requires serial MLX execution"]
    fn gemma4_speculative_sinks_populates_hidden_and_shared_kv() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        use super::cache_isolation::build_wrapper;
        use crate::models::Gemma4SpeculativeSinks;
        use mlxcel_core::generate::LanguageModel;

        let wrapper = build_wrapper();
        let mut layer_state = wrapper.make_layer_state().expect("layer state");

        let mut sinks = Gemma4SpeculativeSinks::with_hidden_and_shared_kv();

        // Prefill 3 tokens so the sliding-attention KV cache has 3
        // entries to expose to the sink.
        let prefill = mlxcel_core::from_slice_i32(&[3, 4, 5], &[1, 3]);
        let logits = wrapper.forward_with_speculative_sinks(
            &prefill,
            /*input_embeddings=*/ None,
            /*per_layer_inputs=*/ None,
            /*mask=*/ None,
            Some(&mut layer_state),
            /*capture_layer_ids=*/ None,
            Some(&mut sinks),
            /*per_row_valid_end=*/ None,
        );
        mlxcel_core::eval(&logits);

        // Logits shape: [B=1, L=3, vocab=8].
        let logit_shape = mlxcel_core::array_shape(&logits);
        assert_eq!(logit_shape, vec![1, 3, 8]);

        // Hidden sink: last-layer pre-norm, [B=1, L=3, hidden=4].
        let hidden = sinks
            .hidden_sink
            .as_ref()
            .expect("hidden_sink must be Some when with_hidden_and_shared_kv");
        assert_eq!(
            hidden.len(),
            1,
            "with no capture_layer_ids, exactly one hidden capture (last layer pre-norm) is expected"
        );
        assert_eq!(mlxcel_core::array_shape(&hidden[0]), vec![1, 3, 4]);

        // Shared K/V sink: sliding-attention only (the synthetic
        // fixture has 0 full-attention layers).
        let kv = sinks
            .shared_kv_sink
            .as_ref()
            .expect("shared_kv_sink must be Some when with_hidden_and_shared_kv");
        let (k, v) = kv
            .get("sliding_attention")
            .expect("sliding_attention K/V slab must be captured");
        // Rotating cache buffer shape: [B=1, num_kv_heads=1, sliding_window=8, head_dim=2].
        let k_shape = mlxcel_core::array_shape(k);
        let v_shape = mlxcel_core::array_shape(v);
        assert_eq!(k_shape[0], 1, "shared-K batch must be 1");
        assert_eq!(k_shape[1], 1, "shared-K num_kv_heads must be 1");
        assert_eq!(k_shape[3], 2, "shared-K head_dim must be 2");
        assert_eq!(v_shape, k_shape, "shared-V shape must match shared-K");
        assert!(
            !kv.contains_key("full_attention"),
            "fixture has zero full_attention layers, so the full_attention entry must be absent"
        );
    }
}

#[test]
fn linear_singleton_geometry_and_long_probe_are_limited_to_measured_backends() {
    let args = cache_isolation::make_test_gemma4_args_with_layer("sliding_attention");
    let mut config = parse_text_config(args.text_config);
    config.sliding_window = 1024;
    // `metal_only` is the 26B A4B geometry, measured on Metal alone (#3418).
    for (heads, kv, global_kv, dim, global_dim, always, gated, metal_only) in [
        (32, 16, 4, 256, 512, true, false, false), // unchanged 31B on every backend
        (16, 8, 1, 256, 512, false, true, false),  // 12B only on supported backend policy
        (16, 8, 2, 256, 512, false, false, true),  // 26B A4B only on measured Metal
        (32, 8, 2, 256, 512, false, false, false),
        (16, 8, 1, 128, 512, false, false, false),
        (32, 16, 4, 128, 512, false, false, false),
        (32, 16, 4, 256, 256, false, false, false),
    ] {
        config.num_attention_heads = heads;
        config.num_key_value_heads = kv;
        config.num_global_key_value_heads = Some(global_kv);
        config.head_dim = dim;
        config.global_head_dim = Some(global_dim);
        for (cuda, metal, gpu, supported) in [
            (false, false, false, false), // CPU-only
            (false, false, true, false),  // ROCm / other GPU backend
            (false, true, false, false),  // CPU selected on a Metal host
            (false, true, true, true),    // measured Metal execution
            (true, false, false, true),   // preserve the original CUDA condition
            (true, false, true, true),    // CUDA GPU
        ] {
            assert_eq!(
                config.mtp_requires_linear_singleton_on(cuda, metal, gpu),
                always || (gated && supported) || (metal_only && metal && gpu),
                "heads={heads}, kv={kv}, global_kv={global_kv}, cuda={cuda}, metal={metal}, gpu={gpu}"
            );
        }
        let metal_gpu = mlxcel_core::metal_is_available() && mlxcel_core::default_device_is_gpu();
        let supported = mlxcel_core::cuda_is_available() || metal_gpu;
        let expected = always || (gated && supported) || (metal_only && metal_gpu);
        assert_eq!(config.mtp_requires_linear_singleton(), expected);
        assert_eq!(
            config.mtp_probe_prompt_lengths(),
            if expected {
                vec![8, 8, 8, 1056]
            } else {
                vec![8, 8, 8]
            }
        );
    }
}

/// Issue #2410: trim the KV-shared tail to the sampled row in prefill.
///
/// The fixture is a 4-layer checkpoint whose last two layers borrow K/V
/// (`num_kv_shared_layers = 2`): layer 2 reads the sliding slab layer 0
/// stored and layer 3 reads the full-attention slab layer 1 stored. Per-layer
/// inputs are enabled so the trim's per-layer slice is covered too.
mod kv_shared_tail_trim {
    use crate::models::gemma4::{ModelArgs, RopeParameters as Gemma4RopeParameters};
    use crate::models::{Gemma4Model, Gemma4SpeculativeSinks, Gemma4Wrapper};
    use mlxcel_core::generate::LanguageModel;
    use mlxcel_core::weights::WeightMap;
    use std::collections::HashMap;

    const HIDDEN: i32 = 4;
    const VOCAB: i32 = 8;
    const PER_LAYER: i32 = 2;
    const LAYERS: usize = 4;

    fn args_with_window(window: usize) -> ModelArgs {
        let mut rope_parameters: HashMap<String, Gemma4RopeParameters> = HashMap::new();
        rope_parameters.insert(
            "sliding_attention".to_string(),
            Gemma4RopeParameters {
                rope_theta: 10_000.0,
                partial_rotary_factor: 1.0,
                rope_type: "default".to_string(),
            },
        );
        rope_parameters.insert(
            "full_attention".to_string(),
            Gemma4RopeParameters {
                rope_theta: 10_000.0,
                partial_rotary_factor: 1.0,
                rope_type: "default".to_string(),
            },
        );

        ModelArgs {
            model_type: "gemma4".to_string(),
            text_config: serde_json::json!({
                "model_type": "gemma4_text",
                "hidden_size": HIDDEN,
                "num_hidden_layers": LAYERS,
                "intermediate_size": 8,
                "num_attention_heads": 2,
                "head_dim": 2,
                "rms_norm_eps": 1e-6,
                "vocab_size": VOCAB,
                "vocab_size_per_layer_input": 8,
                "num_key_value_heads": 1,
                "num_global_key_value_heads": null,
                "num_kv_shared_layers": 2,
                "hidden_size_per_layer_input": PER_LAYER,
                "rope_traditional": false,
                "rope_parameters": rope_parameters,
                "sliding_window": window,
                "sliding_window_pattern": 2,
                "max_position_embeddings": 4096,
                "attention_k_eq_v": false,
                "final_logit_softcapping": null,
                "use_double_wide_mlp": false,
                "enable_moe_block": false,
                "num_experts": null,
                "top_k_experts": null,
                "moe_intermediate_size": null,
                "layer_types": [
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                    "full_attention"
                ],
                "quantization": null
            }),
            eos_token_id: Some(serde_json::json!([1])),
            quantization: None,
            quantization_config: None,
        }
    }

    fn put(weights: &mut WeightMap, name: &str, values: &[f32], shape: &[i32]) {
        weights.insert(name.to_string(), mlxcel_core::from_slice_f32(values, shape));
    }

    /// Deterministic pseudo-random weights (LCG). A linear ramp would make
    /// every key vector near-parallel inside this 2-D head, and attention would
    /// then be insensitive to RoPE positions; a broken trim could pass the
    /// parity test unnoticed.
    fn pseudo_random(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 33) as u32) as f32 / 4_294_967_296.0;
                (unit - 0.5) * 2.0 * scale
            })
            .collect()
    }

    fn put_random(weights: &mut WeightMap, name: &str, shape: &[i32], seed: u64, scale: f32) {
        let len: i32 = shape.iter().product();
        put(
            weights,
            name,
            &pseudo_random(len as usize, seed, scale),
            shape,
        );
    }

    fn weights() -> WeightMap {
        let mut weights = HashMap::new();
        put_random(
            &mut weights,
            "language_model.model.embed_tokens.weight",
            &[VOCAB, HIDDEN],
            1,
            0.6,
        );
        put_random(
            &mut weights,
            "language_model.model.embed_tokens_per_layer.weight",
            &[VOCAB, LAYERS as i32 * PER_LAYER],
            2,
            0.6,
        );
        put_random(
            &mut weights,
            "language_model.model.per_layer_model_projection.weight",
            &[LAYERS as i32 * PER_LAYER, HIDDEN],
            3,
            0.6,
        );
        put(
            &mut weights,
            "language_model.model.per_layer_projection_norm.weight",
            &[1.0, 1.0],
            &[PER_LAYER],
        );

        for layer in 0..LAYERS {
            let prefix = format!("language_model.model.layers.{layer}");
            let seed = 10 + layer as u64 * 100;
            put_random(
                &mut weights,
                &format!("{prefix}.self_attn.q_proj.weight"),
                &[4, HIDDEN],
                seed,
                0.8,
            );
            if layer < LAYERS - 2 {
                put_random(
                    &mut weights,
                    &format!("{prefix}.self_attn.k_proj.weight"),
                    &[2, HIDDEN],
                    seed + 1,
                    0.8,
                );
                put_random(
                    &mut weights,
                    &format!("{prefix}.self_attn.v_proj.weight"),
                    &[2, HIDDEN],
                    seed + 2,
                    0.8,
                );
                put(
                    &mut weights,
                    &format!("{prefix}.self_attn.k_norm.weight"),
                    &[1.0, 1.0],
                    &[2],
                );
            }
            put(
                &mut weights,
                &format!("{prefix}.self_attn.q_norm.weight"),
                &[1.0, 1.0],
                &[2],
            );
            put_random(
                &mut weights,
                &format!("{prefix}.self_attn.o_proj.weight"),
                &[HIDDEN, HIDDEN],
                seed + 3,
                0.8,
            );
            for (index, (projection, shape)) in [
                ("gate_proj", [8, HIDDEN]),
                ("up_proj", [8, HIDDEN]),
                ("down_proj", [HIDDEN, 8]),
            ]
            .into_iter()
            .enumerate()
            {
                put_random(
                    &mut weights,
                    &format!("{prefix}.mlp.{projection}.weight"),
                    &shape,
                    seed + 4 + index as u64,
                    0.5,
                );
            }
            for norm in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                put(
                    &mut weights,
                    &format!("{prefix}.{norm}.weight"),
                    &[1.0; HIDDEN as usize],
                    &[HIDDEN],
                );
            }
            put(
                &mut weights,
                &format!("{prefix}.layer_scalar"),
                &[1.0],
                &[1],
            );
            put_random(
                &mut weights,
                &format!("{prefix}.per_layer_input_gate.weight"),
                &[PER_LAYER, HIDDEN],
                seed + 7,
                0.5,
            );
            put_random(
                &mut weights,
                &format!("{prefix}.per_layer_projection.weight"),
                &[HIDDEN, PER_LAYER],
                seed + 8,
                0.5,
            );
            put(
                &mut weights,
                &format!("{prefix}.post_per_layer_input_norm.weight"),
                &[1.0; HIDDEN as usize],
                &[HIDDEN],
            );
        }
        put(
            &mut weights,
            "language_model.model.norm.weight",
            &[1.0; HIDDEN as usize],
            &[HIDDEN],
        );
        weights
    }

    fn build_model_with_window(window: usize) -> Gemma4Model {
        Gemma4Model::from_weights(&weights(), &args_with_window(window))
            .expect("kv-shared tail fixture must load")
    }

    fn build_model() -> Gemma4Model {
        build_model_with_window(8)
    }

    pub(super) fn build_wrapper() -> Gemma4Wrapper {
        Gemma4Wrapper::new(build_model())
    }

    pub(super) fn build_wrapper_with_window(window: usize) -> Gemma4Wrapper {
        Gemma4Wrapper::new(build_model_with_window(window))
    }

    fn array_to_vec_f32(arr: &mlxcel_core::MlxArray) -> Vec<f32> {
        let arr_f32 = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&arr_f32);
        mlxcel_core::array_to_raw_bytes(&arr_f32)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Full-width reference row: prefill `prefix` (if any), forward `chunk` at
    /// its natural width, then take row `row` of the logits.
    fn full_row(prefix: &[i32], chunk: &[i32], row: usize) -> Vec<f32> {
        let model = build_wrapper();
        let mut caches = model.make_caches();
        if !prefix.is_empty() {
            let ids = mlxcel_core::from_slice_i32(prefix, &[1, prefix.len() as i32]);
            mlxcel_core::eval(&model.forward(&ids, &mut caches, None));
        }
        let ids = mlxcel_core::from_slice_i32(chunk, &[1, chunk.len() as i32]);
        let logits = model.forward(&ids, &mut caches, None);
        let shape = mlxcel_core::array_shape(&logits);
        let row_arr =
            mlxcel_core::slice(&logits, &[0, row as i32, 0], &[1, row as i32 + 1, shape[2]]);
        array_to_vec_f32(row_arr.as_ref().unwrap())
    }

    /// The single sampled row through `forward_last_logits`.
    fn last_row(prefix: &[i32], chunk: &[i32], row: usize) -> Vec<f32> {
        let model = build_wrapper();
        let mut caches = model.make_caches();
        if !prefix.is_empty() {
            let ids = mlxcel_core::from_slice_i32(prefix, &[1, prefix.len() as i32]);
            mlxcel_core::eval(&model.forward(&ids, &mut caches, None));
        }
        let ids = mlxcel_core::from_slice_i32(chunk, &[1, chunk.len() as i32]);
        let logits = model.forward_last_logits(&ids, &mut caches, None, row);
        assert_eq!(
            mlxcel_core::array_shape(&logits),
            vec![1, 1, VOCAB],
            "forward_last_logits must project a single row"
        );
        array_to_vec_f32(logits.as_ref().unwrap())
    }

    /// Width of the hidden state the tail hands back for the same geometry.
    /// `1` proves the trim engaged; a silent fallback would report the chunk
    /// width and make the numeric comparison vacuous.
    fn trimmed_hidden_width(prefix: &[i32], chunk: &[i32], row: usize) -> i32 {
        let model = build_model();
        let mut caches = model.make_caches();
        if !prefix.is_empty() {
            let ids = mlxcel_core::from_slice_i32(prefix, &[1, prefix.len() as i32]);
            let warm = model.text_model.forward_with_speculative_sinks(
                &ids,
                None,
                &mut caches,
                None,
                None,
                None,
                None,
                false,
                None,
                None,
                None,
                None,
            );
            mlxcel_core::eval(&warm);
        }
        let ids = mlxcel_core::from_slice_i32(chunk, &[1, chunk.len() as i32]);
        let hidden = model.text_model.forward_with_speculative_sinks(
            &ids,
            None,
            &mut caches,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
            None,
            Some(row),
        );
        mlxcel_core::array_shape(&hidden)[1]
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "logit width mismatch");
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn gemma4_kv_shared_tail_trim_matches_full_width_rows() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // 12 tokens, three geometries:
        // - a 6-token cold prefill, entirely inside the sliding window, so
        //   both families have no plain mask and the trim rebuilds both rows;
        // - a 12-token cold prefill, past the window, so the sliding mask is
        //   sliced while the full-attention row is rebuilt;
        // - a warm 4-token prefix plus an 8-token chunk (4 + 8 > 8), the same
        //   mix with a non-zero cache offset.
        let prompt: Vec<i32> = (0..12).map(|i| (i * 5 + 1) % VOCAB).collect();
        for (prefix_len, chunk_len, rows) in [
            (0usize, 6usize, [5usize, 2usize]),
            (0, 12, [11, 5]),
            (4, 8, [7, 2]),
        ] {
            let prefix = &prompt[..prefix_len];
            let chunk = &prompt[prefix_len..prefix_len + chunk_len];
            for row in rows {
                assert_eq!(
                    trimmed_hidden_width(prefix, chunk, row),
                    1,
                    "prefix_len={prefix_len} chunk_len={chunk_len} row={row}: the \
                     KV-shared tail did not trim, so the comparison below is vacuous"
                );
                let want = full_row(prefix, chunk, row);
                let got = last_row(prefix, chunk, row);
                let diff = max_abs_diff(&want, &got);
                // The issue's bound is the f16 tolerance (2e-2); this fixture
                // is f32 and the trim reproduces the row exactly, so hold it
                // to 1e-4. A wrong RoPE offset or mask row moves these logits
                // by ~4e-4, which the f16 bound would not catch.
                assert!(
                    diff < 1e-4,
                    "prefix_len={prefix_len} chunk_len={chunk_len} row={row}: trimmed \
                     tail diverged from the full-width forward by {diff}; \
                     want={want:?} got={got:?}"
                );
            }
        }
    }

    #[test]
    fn gemma4_kv_shared_tail_trim_narrows_the_hidden_state() {
        let prompt: Vec<i32> = (0..12).map(|i| (i * 5 + 1) % VOCAB).collect();
        let ids = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);

        for (keep_row, expected_width) in [(Some(5usize), 1i32), (None, 12)] {
            let model = build_model();
            let mut caches = model.make_caches();
            let hidden = model.text_model.forward_with_speculative_sinks(
                &ids,
                None,
                &mut caches,
                None,
                None,
                None,
                None,
                false,
                None,
                None,
                None,
                keep_row,
            );
            assert_eq!(
                mlxcel_core::array_shape(&hidden),
                vec![1, expected_width, HIDDEN],
                "keep_row={keep_row:?} hidden width"
            );
        }
    }

    #[test]
    fn gemma4_kv_shared_tail_trim_skipped_when_capturing_layers() {
        let prompt: Vec<i32> = (0..12).map(|i| (i * 5 + 1) % VOCAB).collect();
        let ids = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
        // Both the last row (which the plain one-row path could serve) and an
        // interior row must keep full width: the capture consumers expect it.
        for keep_row in [11usize, 5] {
            let model = build_model();
            let mut caches = model.make_caches();
            let mut sinks = Gemma4SpeculativeSinks {
                hidden_sink: Some(Vec::new()),
                shared_kv_sink: None,
                tree_positions: None,
                mtp_verify: false,
                row_verify_inexact: false,
                capture_probe: false,
            };
            let hidden = model.text_model.forward_with_speculative_sinks(
                &ids,
                None,
                &mut caches,
                None,
                None,
                Some(&[2]),
                Some(&mut sinks),
                false,
                None,
                None,
                None,
                Some(keep_row),
            );
            assert_eq!(
                mlxcel_core::array_shape(&hidden),
                vec![1, 12, HIDDEN],
                "keep_row={keep_row}: capture_layer_ids must keep the full width"
            );
            let captured = sinks
                .hidden_sink
                .as_ref()
                .expect("hidden sink requested")
                .first()
                .expect("layer 2 capture requested");
            assert_eq!(
                mlxcel_core::array_shape(captured),
                vec![1, 12, HIDDEN],
                "keep_row={keep_row}: captured layer 2 hidden state must keep the full width"
            );
        }
    }
}

/// The KV-shared tail counts from `num_hidden_layers`, so a `layer_types` list
/// of another length is refused before it can move the tail (#4254).
#[test]
fn a_layer_types_list_of_another_length_is_refused() {
    let short = per_layer_model_args(serde_json::json!({"num_hidden_layers": 7}));
    let err = short.validate_text_config().unwrap_err();
    assert!(
        err.contains("`layer_types` has 6 entries for `num_hidden_layers = 7`"),
        "{err}"
    );
    let long = per_layer_model_args(serde_json::json!({"num_hidden_layers": 5}));
    assert!(long.validate_text_config().is_err());
}

// `per_layer_config` (#3215): transformers 5.15+ writes the full-attention
// shapes there instead of `global_head_dim` / `num_global_key_value_heads`.
// Ports of `TestGemma4PerLayerConfig` in Blaizzy/mlx-vlm#2719.

/// Upstream's `test_kv_heads_without_k_eq_v` config: six layers in a sliding
/// pattern of 6 (layer 5 is the full-attention one), hidden 32, four heads,
/// sliding `8 x 4` KV heads, legacy global keys `16 x 2`.
fn per_layer_model_args(overrides: serde_json::Value) -> ModelArgs {
    let mut text_config = serde_json::json!({
        "model_type": "gemma4_text",
        "hidden_size": 32,
        "num_hidden_layers": 6,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "head_dim": 8,
        "global_head_dim": 16,
        "rms_norm_eps": 1e-6,
        "vocab_size": 8,
        "num_key_value_heads": 4,
        "num_global_key_value_heads": 2,
        "num_kv_shared_layers": 0,
        "rope_parameters": {
            "full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
        },
        "sliding_window": 8,
        "sliding_window_pattern": 6,
        "max_position_embeddings": 4096,
        "attention_k_eq_v": false,
        "layer_types": [
            "sliding_attention", "sliding_attention", "sliding_attention",
            "sliding_attention", "sliding_attention", "full_attention"
        ]
    });
    let object = text_config.as_object_mut().expect("text config object");
    for (key, value) in overrides.as_object().expect("overrides object") {
        if value.is_null() {
            object.remove(key);
        } else {
            object.insert(key.clone(), value.clone());
        }
    }
    ModelArgs {
        model_type: "gemma4".to_string(),
        text_config,
        eos_token_id: None,
        quantization: None,
        quantization_config: None,
    }
}

/// Attention weights for one layer with `kv_heads x head_dim` K and V
/// projections over a 32-wide hidden state and four query heads.
fn per_layer_attention_weights(head_dim: i32, kv_heads: i32) -> mlxcel_core::weights::WeightMap {
    let mut weights = mlxcel_core::weights::WeightMap::new();
    let mut put = |name: &str, shape: &[i32]| {
        let len: i32 = shape.iter().product();
        let values: Vec<f32> = (0..len).map(|i| 0.01 + (i % 13) as f32 * 0.005).collect();
        weights.insert(
            format!("attn.{name}"),
            mlxcel_core::from_slice_f32(&values, shape),
        );
    };
    put("q_proj.weight", &[4 * head_dim, 32]);
    put("k_proj.weight", &[kv_heads * head_dim, 32]);
    put("v_proj.weight", &[kv_heads * head_dim, 32]);
    put("o_proj.weight", &[32, 4 * head_dim]);
    put("q_norm.weight", &[head_dim]);
    put("k_norm.weight", &[head_dim]);
    weights
}

/// Build layer `layer_idx`'s attention from weights whose K and V projections
/// are `(kv_heads * head_dim, 32)`, check the geometry the config resolved,
/// and run it, so a config that resolved a different shape than the weights
/// carry cannot pass.
fn assert_layer_attention(config: &TextConfig, layer_idx: usize, head_dim: i32, kv_heads: i32) {
    use super::gemma4::Attention;

    let weights = per_layer_attention_weights(head_dim, kv_heads);
    let attention =
        Attention::from_weights(&weights, config, layer_idx, "attn").expect("attention builds");
    assert_eq!(
        (attention.head_dim, attention.n_kv_heads),
        (head_dim, kv_heads),
        "layer {layer_idx} geometry"
    );

    let hidden: Vec<f32> = (0..3 * 32).map(|i| (i % 7) as f32 * 0.1 - 0.3).collect();
    let hidden = mlxcel_core::from_slice_f32(&hidden, &[1, 3, 32]);
    let mut cache = mlxcel_core::layers::KVCache::new();
    let (out, _) = attention.forward(&hidden, None, &mut cache, None, None, None);
    mlxcel_core::eval(&out);
    assert_eq!(mlxcel_core::array_shape(&out), vec![1, 3, 32]);
}

#[test]
fn kv_heads_without_k_eq_v_follow_per_layer_config() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // `per_layer_config` present, `attention_k_eq_v` off: the full-attention
    // layer takes the entry's two KV heads, with `(2 * 16, 32)` K/V
    // projections. The legacy global keys are absent, as transformers 5.15+
    // writes the config.
    let config = per_layer_model_args(serde_json::json!({
        "global_head_dim": null,
        "num_global_key_value_heads": null,
        "per_layer_config": {"05": {"head_dim": 16, "num_key_value_heads": 2}}
    }))
    .text_args();
    assert_eq!(
        (config.global_head_dim, config.num_global_key_value_heads),
        (Some(16), Some(2))
    );
    assert_layer_attention(&config, 5, 16, 2);
    // Sliding layers never change.
    assert_layer_attention(&config, 0, 8, 4);

    // Without `per_layer_config` and without `attention_k_eq_v`, the full
    // layer keeps the base KV-head count even though the legacy key says 2.
    let legacy = per_layer_model_args(serde_json::json!({})).text_args();
    assert_layer_attention(&legacy, 5, 16, 4);
    assert_layer_attention(&legacy, 0, 8, 4);
}

#[test]
fn legacy_global_keys_unchanged() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // No `per_layer_config`: the two legacy keys are what the config wrote.
    let args = per_layer_model_args(serde_json::json!({}));
    args.validate_text_config().expect("legacy config is valid");
    let config = args.text_args();
    assert!(config.per_layer_config.is_none());
    assert_eq!(
        (config.global_head_dim, config.num_global_key_value_heads),
        (Some(16), Some(2))
    );

    // `attention_k_eq_v` selects the global KV-head count, as before.
    let k_eq_v = per_layer_model_args(serde_json::json!({"attention_k_eq_v": true})).text_args();
    assert_layer_attention(&k_eq_v, 5, 16, 2);
    assert_layer_attention(&k_eq_v, 0, 8, 4);

    // Neither legacy key: full-attention layers use the base geometry.
    let bare = per_layer_model_args(serde_json::json!({
        "global_head_dim": null,
        "num_global_key_value_heads": null
    }))
    .text_args();
    assert_eq!(
        (bare.global_head_dim, bare.num_global_key_value_heads),
        (None, None)
    );
    assert_layer_attention(&bare, 5, 8, 4);
}

#[test]
fn per_layer_config_overrides_the_legacy_keys_and_inherits_base_shapes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // An entry wins over the legacy keys it replaces.
    let config = per_layer_model_args(serde_json::json!({
        "attention_k_eq_v": true,
        "per_layer_config": {"5": {"head_dim": 24, "num_key_value_heads": 1}}
    }))
    .text_args();
    assert_eq!(
        (config.global_head_dim, config.num_global_key_value_heads),
        (Some(24), Some(1))
    );

    // `{}` inherits the base shape, not the legacy global one.
    let empty = per_layer_model_args(serde_json::json!({"per_layer_config": {}})).text_args();
    assert_eq!(
        (empty.global_head_dim, empty.num_global_key_value_heads),
        (Some(8), Some(4))
    );
    assert_layer_attention(&empty, 5, 8, 4);

    // Serializing and parsing again resolves to the same shape.
    let reparsed: TextConfig =
        serde_json::from_value(serde_json::to_value(&config).expect("serialize")).expect("reparse");
    assert_eq!(reparsed.per_layer_config, config.per_layer_config);
    let mut reapplied = reparsed;
    reapplied.apply_per_layer_config().expect("reapply");
    assert_eq!(
        (
            reapplied.global_head_dim,
            reapplied.num_global_key_value_heads
        ),
        (Some(24), Some(1))
    );
}

#[test]
fn a_per_layer_config_the_model_cannot_represent_is_a_load_error() {
    // An entry on a sliding layer: `validate_text_config` reports upstream's
    // message, and the loaders call it before `text_args` would panic.
    let args = per_layer_model_args(serde_json::json!({
        "per_layer_config": {"00": {"head_dim": 16}}
    }));
    let error = args.validate_text_config().unwrap_err();
    assert_eq!(
        error,
        "per_layer_config overrides layer 0, which is not a full-attention layer; \
         this is not supported"
    );
    let weights = mlxcel_core::weights::WeightMap::new();
    let load_error = match super::Gemma4Model::from_weights(&weights, &args) {
        Ok(_) => panic!("a rejected per_layer_config must not load"),
        Err(error) => error,
    };
    assert_eq!(load_error, error);

    let unknown = per_layer_model_args(serde_json::json!({
        "per_layer_config": {"05": {"head_dim": 16, "window": 4}}
    }));
    assert_eq!(
        unknown.validate_text_config().unwrap_err(),
        "per_layer_config has unsupported keys ['window']"
    );
}

#[test]
fn restated_per_layer_config_survives_an_edit_of_the_resolved_shape() {
    // The tensor-parallel runtime divides the KV-head counts per rank and
    // serializes the config for each rank to parse again.
    let mut config = per_layer_model_args(serde_json::json!({
        "per_layer_config": {"05": {"head_dim": 16, "num_key_value_heads": 2}}
    }))
    .text_args();
    config.num_global_key_value_heads = Some(1);
    config.num_key_value_heads = 2;
    config.restate_per_layer_config();

    let mut rank: TextConfig =
        serde_json::from_value(serde_json::to_value(&config).expect("serialize")).expect("reparse");
    rank.apply_per_layer_config().expect("reapply");
    assert_eq!(
        (rank.global_head_dim, rank.num_global_key_value_heads),
        (Some(16), Some(1))
    );
    assert_eq!(rank.num_key_value_heads, 2);

    // A config without the block stays without it.
    let mut legacy = per_layer_model_args(serde_json::json!({})).text_args();
    legacy.restate_per_layer_config();
    assert!(legacy.per_layer_config.is_none());
}

mod gemma4_layer_state_tests {
    use super::{build_synthetic_kv_shared_wrapper, build_synthetic_wrapper};
    use crate::models::gemma4::{Cache, Gemma4Wrapper};
    use crate::models::pooled_model::Pooled;
    use mlxcel_core::cache::{LayerState, LayerStateKind, SequenceId, SequenceStateBackend};
    use mlxcel_core::generate::{LanguageModel, ModelStateSnapshot};
    use mlxcel_core::{MlxArray, UniquePtr};

    const SEQ_BASE: u64 = 3_324_200;
    const DECODE_STEPS: i32 = 16;

    fn ids(range: std::ops::Range<i32>) -> Vec<i32> {
        range.map(|i| (i % 7) + 1).collect()
    }

    fn bytes(array: &MlxArray) -> Vec<u8> {
        let evaluated = mlxcel_core::contiguous(array, false);
        mlxcel_core::eval(&evaluated);
        mlxcel_core::array_to_raw_bytes(&evaluated)
    }

    fn forward(
        model: &Pooled<Gemma4Wrapper>,
        seq: SequenceId,
        tokens: &[i32],
    ) -> UniquePtr<MlxArray> {
        let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let logits = model.forward_with_sequence_id(&input, Some(seq), &mut [], None);
        mlxcel_core::eval(&logits);
        logits
    }

    fn prefill_partition(
        model: &Pooled<Gemma4Wrapper>,
        seq: SequenceId,
        tokens: &[i32],
        partition: &[usize],
    ) {
        assert_eq!(partition.iter().sum::<usize>(), tokens.len());
        model.prepare_sequence_state(seq);
        let mut start = 0;
        for &piece in partition {
            let _ = forward(model, seq, &tokens[start..start + piece]);
            start += piece;
        }
    }

    fn decode_logits(model: &Pooled<Gemma4Wrapper>, seq: SequenceId, from: i32) -> Vec<Vec<u8>> {
        ids(from..from + DECODE_STEPS)
            .into_iter()
            .map(|token| bytes(&forward(model, seq, &[token])))
            .collect()
    }

    fn assert_bit_exact(got: &[Vec<u8>], want: &[Vec<u8>], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: step count");
        for (step, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(g == w, "{what}: decode step {step} logits differ");
        }
    }

    #[test]
    fn gemma4_is_scheduler_owned_with_kv_shared_empty_layers() {
        let model = build_synthetic_kv_shared_wrapper();
        assert_eq!(
            model.sequence_state_layout().backend,
            SequenceStateBackend::SchedulerOwned
        );
        assert_eq!(
            model.layer_state_kinds(),
            Some(vec![
                LayerStateKind::sliding(8),
                LayerStateKind::Full,
                LayerStateKind::None,
                LayerStateKind::None,
            ])
        );
        let state = model.make_layer_state().expect("layer state");
        assert!(matches!(
            state.as_slice(),
            [
                LayerState::Rotating(_),
                LayerState::Kv(_),
                LayerState::Empty,
                LayerState::Empty,
            ]
        ));
        assert!(model.supports_paged_sliding_state());
        assert!(!model.supports_snapshot_reuse());
        assert_eq!(
            model.layer_state_snapshot_spec().map(|spec| spec.family),
            Some("gemma4")
        );
        let ring_model = model.without_paged_sliding();
        assert!(!ring_model.supports_paged_sliding_state());
        assert!(ring_model.supports_snapshot_reuse());
    }

    #[test]
    #[should_panic(expected = "Gemma 4 state is scheduler-owned")]
    fn a_sequence_id_on_the_kv_slice_entry_is_refused() {
        let model = build_synthetic_wrapper();
        let input = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
        let _ = model.forward_with_sequence_id(
            &input,
            Some(SequenceId::from_raw(SEQ_BASE)),
            &mut [],
            None,
        );
    }

    #[test]
    #[should_panic(expected = "Gemma 4 state is scheduler-owned")]
    fn a_sequence_id_on_the_batched_kv_slice_entry_is_refused() {
        let model = build_synthetic_wrapper();
        let input = mlxcel_core::from_slice_i32(&[1, 2], &[2, 1]);
        let seq_ids = [
            SequenceId::from_raw(SEQ_BASE),
            SequenceId::from_raw(SEQ_BASE + 1),
        ];
        let _ =
            model.forward_batched_with_ids(&input, Some(&seq_ids), &mut [&mut [], &mut []], None);
    }

    fn round_trip(case: u64, prompt_len: i32, partition: &[usize]) -> ModelStateSnapshot {
        let model = Pooled::new(build_synthetic_kv_shared_wrapper().without_paged_sliding());
        let prompt = ids(0..prompt_len);
        let (source, cold, restored) = (
            SequenceId::from_raw(SEQ_BASE + case * 10 + 1),
            SequenceId::from_raw(SEQ_BASE + case * 10 + 2),
            SequenceId::from_raw(SEQ_BASE + case * 10 + 3),
        );
        prefill_partition(&model, source, &prompt, partition);
        let snapshot = model
            .snapshot_sequence_state(source, prompt.len())
            .expect("Gemma 4 donates a snapshot");
        assert_eq!(snapshot.family(), "gemma4");
        assert_eq!(snapshot.token_len(), prompt.len());
        assert!(
            snapshot
                .tensor_names()
                .all(|name| !name.starts_with("layer2.") && !name.starts_with("layer3.")),
            "KV-shared layers must store nothing in the snapshot"
        );

        prefill_partition(&model, cold, &prompt, partition);
        let want = decode_logits(&model, cold, prompt_len);

        model
            .restore_sequence_state(restored, &snapshot)
            .expect("restore");
        let got = decode_logits(&model, restored, prompt_len);
        assert_bit_exact(
            &got,
            &want,
            &format!("prompt {prompt_len}, partition {partition:?}"),
        );
        snapshot
    }

    #[test]
    fn an_unwrapped_ring_round_trips_bit_exact() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let snapshot = round_trip(1, 6, &[4, 2]);
        let model = Pooled::new(build_synthetic_kv_shared_wrapper().without_paged_sliding());
        assert!(model.snapshot_truncatable_to(&snapshot, 4));
        assert!(model.state_checkpoint_from_snapshot(&snapshot).is_none());
    }

    #[test]
    fn a_wrapped_ring_round_trips_bit_exact() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let snapshot = round_trip(2, 16, &[10, 6]);
        let model = Pooled::new(build_synthetic_kv_shared_wrapper().without_paged_sliding());
        assert!(!model.snapshot_truncatable_to(&snapshot, 10));
        let checkpoint = model
            .state_checkpoint_from_snapshot(&snapshot)
            .expect("a wrapped ring has a checkpoint");
        assert!(
            checkpoint
                .tensor_names()
                .all(|name| name.starts_with("layer0.rotating."))
        );
    }

    fn contents(snapshot: &ModelStateSnapshot) -> Vec<(String, Vec<i32>, i32, Vec<u8>)> {
        snapshot
            .tensor_names()
            .map(|name| {
                let tensor = snapshot.tensor(name).expect("named tensor");
                (
                    name.to_string(),
                    mlxcel_core::array_shape(tensor),
                    mlxcel_core::array_dtype(tensor),
                    bytes(tensor),
                )
            })
            .collect()
    }

    #[test]
    fn a_snapshot_has_the_tensors_the_model_owned_path_wrote() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        for (case, partition) in [(0u64, &[6usize][..]), (1, &[10, 6][..])] {
            let model = Pooled::new(build_synthetic_kv_shared_wrapper().without_paged_sliding());
            let len: usize = partition.iter().sum();
            let prompt = ids(0..len as i32);
            let seq = SequenceId::from_raw(SEQ_BASE + 50 + case);
            prefill_partition(&model, seq, &prompt, partition);
            for token in ids(len as i32..len as i32 + 3) {
                let _ = forward(&model, seq, &[token]);
            }
            let got = model
                .snapshot_sequence_state(seq, len + 3)
                .expect("snapshot");

            let mut caches: Vec<Cache> = model.make_speculative_caches();
            let mut run = |tokens: &[i32]| {
                let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
                let logits = model.forward_with_speculative_sinks_explicit_cache(
                    &input,
                    None,
                    None,
                    None,
                    &mut caches,
                    None,
                    None,
                    None,
                    None,
                );
                mlxcel_core::eval(&logits);
            };
            let mut start = 0;
            for &piece in partition {
                run(&prompt[start..start + piece]);
                start += piece;
            }
            for token in ids(len as i32..len as i32 + 3) {
                run(&[token]);
            }
            let mut want = ModelStateSnapshot::new("gemma4", len + 3);
            for (idx, cache) in caches.iter().enumerate() {
                cache
                    .snapshot_into(&mut want, &format!("layer{idx}"))
                    .expect("model-owned snapshot");
            }

            assert_eq!(got.family(), want.family());
            assert_eq!(got.token_len(), want.token_len());
            let (got, want) = (contents(&got), contents(&want));
            let name_list = |c: &[(String, Vec<i32>, i32, Vec<u8>)]| -> Vec<String> {
                c.iter().map(|t| t.0.clone()).collect()
            };
            assert_eq!(
                name_list(&got),
                name_list(&want),
                "partition {partition:?}: names"
            );
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.1, w.1, "partition {partition:?}: shape of {}", g.0);
                assert_eq!(g.2, w.2, "partition {partition:?}: dtype of {}", g.0);
                assert!(g.3 == w.3, "partition {partition:?}: contents of {}", g.0);
            }
        }
    }
}
