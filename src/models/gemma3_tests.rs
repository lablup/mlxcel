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

//! Unit tests for the Gemma 3 per-layer RoPE scale (#1340).
//!
//! Gemma 3 checkpoints from 4B up declare `{"rope_type": "linear", "factor":
//! 8.0}` and it applies to the global-attention layers only. Two things are
//! pinned here, and no shape assertion or smoke prompt reaches either.
//!
//! The first is that the block is read at all. It was parsed into
//! `ModelArgs::rope_scaling` and never consumed, so every layer rotated at
//! `scale = 1.0` and the global layers saw positions eight times larger than
//! the ones they were trained on. That produces fluent text, which is why it
//! survived, and the divergence grows with position, which is why only a long
//! prompt separates the two graphs at the output.
//!
//! The second is the sliding/global split. Handing the scale to every layer is
//! as wrong as handing it to none, and it is the mistake a fix is most likely
//! to make, because both mistakes still load, still decode and still read
//! fluently. Upstream reaches `initialize_rope` with a `scaling_config` on the
//! non-sliding branch only
//! ([`mlx_lm/models/gemma3_text.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/gemma3_text.py)),
//! and mlx-vlm spells the same rule as `scaling_config=None if self.is_sliding
//! else config.rope_scaling`
//! ([`mlx_vlm/models/gemma3/language.py`](https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/gemma3/language.py)).

use super::{ModelArgs, layer_rope_params};

/// Parse a config fragment the way a `config.json` (or a VLM `text_config`)
/// delivers it. `ModelArgs` is `#[serde(default)]`, so a fragment names only
/// the keys under test and every other field takes the Gemma 3 default.
fn args(json: &str) -> ModelArgs {
    serde_json::from_str(json).unwrap_or_else(|err| panic!("config must parse: {err}\n{json}"))
}

/// Read an array of any rank back into a flat `Vec<f32>`.
fn to_vec(a: &mlxcel_core::MlxArray) -> Vec<f32> {
    let n = mlxcel_core::array_size(a);
    let flat = mlxcel_core::reshape(a, &[n as i32]);
    mlxcel_core::eval(&flat);
    (0..n)
        .map(|i| {
            let element = mlxcel_core::slice(&flat, &[i as i32], &[i as i32 + 1]);
            mlxcel_core::item_f32(&element)
        })
        .collect()
}

fn max_abs_diff(a: &mlxcel_core::MlxArray, b: &mlxcel_core::MlxArray) -> f32 {
    let (a, b) = (to_vec(a), to_vec(b));
    assert_eq!(a.len(), b.len(), "compared arrays must have equal size");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

// A mixed-bit MLP.

/// A deterministic float matrix in `[-1, 1)`.
fn seeded(shape: &[i32], seed: u64) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let len: usize = shape.iter().map(|d| *d as usize).product();
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    let data: Vec<f32> = (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        })
        .collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

/// A Gemma 3 MLP (hidden 64, intermediate 128) loaded from a weight map whose
/// gate, up and down projections are quantized at `bits`, under a config that
/// declares 4 bits for everything, the way a mixed-bit checkpoint declares it.
fn mlp_quantized_at(bits: [i32; 3]) -> super::MLP {
    let mut weights = mlxcel_core::weights::WeightMap::new();
    for ((name, shape), bits) in [
        ("gate_proj", [128, 64]),
        ("up_proj", [128, 64]),
        ("down_proj", [64, 128]),
    ]
    .into_iter()
    .zip(bits)
    {
        let dense = seeded(&shape, shape[0] as u64 + name.len() as u64);
        for (part, tensor) in [
            ("weight", mlxcel_core::quantize_weights_w(&dense, 64, bits)),
            (
                "scales",
                mlxcel_core::quantize_weights_scales(&dense, 64, bits),
            ),
            (
                "biases",
                mlxcel_core::quantize_weights_biases(&dense, 64, bits),
            ),
        ] {
            weights.insert(format!("mlp.{name}.{part}"), tensor);
        }
    }
    let declared = args(
        r#"{"hidden_size": 64, "intermediate_size": 128,
            "quantization": {"group_size": 64, "bits": 4}}"#,
    );
    super::MLP::from_weights(&weights, &declared, "mlp").expect("the MLP must load")
}

/// `down(gelu(gate(x)) * up(x))`, one projection at a time.
fn projection_by_projection(
    mlp: &super::MLP,
    x: &mlxcel_core::MlxArray,
) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let activated = mlxcel_core::compiled_geglu_approx_activation(
        &mlp.gate_proj.forward(x),
        &mlp.up_proj.forward(x),
    );
    mlp.down_proj.forward(&activated)
}

#[test]
fn a_mixed_bit_mlp_runs_each_projection_on_its_own_layout() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Layer 2 of `mlx-community/gemma-3-1b-it-DQ`: gate and down at 8 bits, up
    // at 4. The fused forward takes one layout for the three and was handed the
    // gate's, which MLX refuses for `up_proj` with an exception that crosses
    // the bridge and ends the process.
    for bits in [[8, 4, 8], [4, 8, 4], [4, 4, 8]] {
        let mlp = mlp_quantized_at(bits);
        let loaded = [&mlp.gate_proj, &mlp.up_proj, &mlp.down_proj]
            .map(|projection| projection.quantized_weight().map(|weight| weight.bits));
        assert_eq!(loaded, bits.map(Some), "the loader reads each width");

        let x = seeded(&[1, 3, 64], 7);
        let got = mlp.forward(&x);
        assert_eq!(mlxcel_core::array_shape(&got), [1, 3, 64]);
        assert_eq!(
            to_vec(&got),
            to_vec(&projection_by_projection(&mlp, &x)),
            "{bits:?}"
        );
    }
}

#[test]
fn a_uniform_mlp_keeps_the_fused_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for bits in [4, 8] {
        let mlp = mlp_quantized_at([bits; 3]);
        assert!(
            mlxcel_core::layers::fused_mlp_quantized_weights(
                &mlp.gate_proj,
                &mlp.up_proj,
                &mlp.down_proj
            )
            .is_some()
        );
        let x = seeded(&[1, 3, 64], 7);
        let difference = max_abs_diff(&mlp.forward(&x), &projection_by_projection(&mlp, &x));
        assert!(difference < 1e-3, "{bits} bits: {difference}");
    }
}

// What the block resolves to.

#[test]
fn global_rope_scale_reads_linear_factor() {
    // The block every shipped Gemma 3 checkpoint from 4B up declares.
    // `mx.fast.rope` multiplies the position by `scale`, so `linear` is
    // `1 / factor`, matching upstream's `scale = 1 / scaling_config["factor"]`.
    assert_eq!(
        args(r#"{"rope_scaling": {"rope_type": "linear", "factor": 8.0}}"#).global_rope_scale(),
        Ok(0.125)
    );

    // Absent, empty, and an explicit "default" all stay unscaled. 1B declares
    // no block at all and must keep the graph it decodes with today.
    assert_eq!(args(r#"{}"#).global_rope_scale(), Ok(1.0));
    assert_eq!(args(r#"{"rope_scaling": {}}"#).global_rope_scale(), Ok(1.0));
    assert_eq!(
        args(r#"{"rope_scaling": {"rope_type": "default"}}"#).global_rope_scale(),
        Ok(1.0)
    );

    // A scheme this path does not implement is a named load error rather than
    // a silent 1.0. The name has to reach the operator: a `yarn` block decoding
    // on an unscaled table is exactly the failure this issue is about, one
    // scheme over.
    let err = args(r#"{"rope_scaling": {"rope_type": "yarn", "factor": 40.0}}"#)
        .global_rope_scale()
        .expect_err("an unimplemented scheme must not resolve to a scale");
    assert!(
        err.contains("yarn"),
        "the error must name the scheme: {err}"
    );

    // A `linear` block with no usable factor cannot select a scale, and
    // defaulting it to 1.0 would be the same silent no-op in a different place.
    assert!(
        args(r#"{"rope_scaling": {"rope_type": "linear"}}"#)
            .global_rope_scale()
            .is_err()
    );
    assert!(
        args(r#"{"rope_scaling": {"rope_type": "linear", "factor": 0.0}}"#)
            .global_rope_scale()
            .is_err()
    );
    assert!(
        args(r#"{"rope_scaling": {"rope_type": "linear", "factor": -8.0}}"#)
            .global_rope_scale()
            .is_err()
    );
}

#[test]
fn global_rope_scale_accepts_both_spellings_of_the_type_key() {
    // The legacy `type` key, which upstream reads first.
    assert_eq!(
        args(r#"{"rope_scaling": {"type": "linear", "factor": 4.0}}"#).global_rope_scale(),
        Ok(0.25)
    );

    // A block carrying BOTH keys must parse rather than fail. This is why the
    // reader goes through the shared `RopeScalingSpec` map lookup instead of a
    // derived `#[serde(rename = "type", alias = "rope_type")]` field: serde
    // rejects a repeated field with `duplicate field`, and five checkpoints in
    // the local model set spell both (#1355 found this the hard way).
    assert_eq!(
        args(r#"{"rope_scaling": {"type": "linear", "rope_type": "linear", "factor": 2.0}}"#)
            .global_rope_scale(),
        Ok(0.5)
    );

    // A JSON null under `type` reads as absent and falls through, matching
    // upstream's `get("type") or get("rope_type", "default")`.
    assert_eq!(
        args(r#"{"rope_scaling": {"type": null, "rope_type": "linear", "factor": 8.0}}"#)
            .global_rope_scale(),
        Ok(0.125)
    );
}

#[test]
fn the_shipped_4b_text_config_resolves_to_one_eighth() {
    // Verbatim `text_config` of `mlx-community/gemma-3-4b-it-4bit`, which is the
    // checkpoint in the recommended test set. It names no `rope_theta` and no
    // `sliding_window_pattern`, so the defaults have to carry them; if either
    // default drifts, the global layers stop being the layers this scale is
    // meant for.
    let args = args(
        r#"{"hidden_size": 2560, "intermediate_size": 10240, "model_type": "gemma3_text",
            "num_hidden_layers": 34, "rope_scaling": {"factor": 8.0, "rope_type": "linear"},
            "sliding_window": 1024}"#,
    );
    assert_eq!(args.global_rope_scale(), Ok(0.125));
    assert_eq!(args.rope_theta, 1_000_000.0);
    assert_eq!(args.rope_local_base_freq, 10_000.0);
    assert_eq!(args.sliding_window_pattern, 6);
}

// Which layers the scale reaches.

#[test]
fn sliding_layers_keep_unit_scale() {
    let args = args(
        r#"{"num_hidden_layers": 12, "sliding_window_pattern": 6,
            "rope_scaling": {"rope_type": "linear", "factor": 8.0}}"#,
    );

    let mut global_layers = Vec::new();
    for layer_idx in 0..args.num_hidden_layers {
        let (is_sliding, base, scale) =
            layer_rope_params(&args, layer_idx).expect("a linear block must resolve");

        if (layer_idx + 1).is_multiple_of(args.sliding_window_pattern) {
            global_layers.push(layer_idx);
            assert!(!is_sliding, "layer {layer_idx} must be global");
            assert_eq!(base, args.rope_theta, "layer {layer_idx} base");
            assert_eq!(scale, 0.125, "layer {layer_idx} scale");
        } else {
            assert!(is_sliding, "layer {layer_idx} must be sliding");
            assert_eq!(base, args.rope_local_base_freq, "layer {layer_idx} base");
            assert_eq!(
                scale, 1.0,
                "sliding layer {layer_idx} must rotate at an unscaled position; upstream \
                 passes no scaling_config on this branch"
            );
        }
    }

    // Guard: a pattern that produced no global layer would make every
    // assertion above vacuous on the half this issue is about.
    assert_eq!(global_layers, vec![5, 11]);
}

#[test]
fn a_config_without_a_block_leaves_every_layer_unscaled() {
    // The `gemma-3-1b-it-4bit` shape. It is the control for the whole change:
    // if anything here moves, the fix is not confined to scaled configs.
    let args = args(r#"{"num_hidden_layers": 26, "sliding_window_pattern": 6}"#);
    for layer_idx in 0..args.num_hidden_layers {
        let (_, _, scale) = layer_rope_params(&args, layer_idx).expect("no block must resolve");
        assert_eq!(scale, 1.0, "layer {layer_idx}");
    }
}

#[test]
fn an_unsupported_scheme_fails_every_layer_not_just_the_global_ones() {
    // The scale is resolved before the sliding/global branch, so the load error
    // does not depend on which layer index happens to be global first. A
    // per-branch resolve would let a config whose `sliding_window_pattern`
    // exceeds `num_hidden_layers` load with an unimplemented scheme.
    let args = args(
        r#"{"num_hidden_layers": 8, "sliding_window_pattern": 6,
            "rope_scaling": {"rope_type": "llama3", "factor": 8.0}}"#,
    );
    for layer_idx in 0..args.num_hidden_layers {
        assert!(
            layer_rope_params(&args, layer_idx).is_err(),
            "layer {layer_idx} must refuse an unimplemented scheme"
        );
    }
}

// What the scale does to the rotation.

#[test]
fn global_layer_rope_matches_scaled_positions() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // `theta_{p,i} = (p * scale) * base^(-2i/head_dim)`, so with `factor = 8` a
    // global layer at cache offset 4096 must rotate exactly as an unscaled
    // layer at position 512. This is the arithmetic the whole issue reduces to,
    // and it is invisible at small offsets: at offset 8 the two graphs agree to
    // three decimals on every element, which is why a short prompt is not
    // evidence either way.
    let head_dim = 64_i32;
    let n_heads = 8_i32;
    let base = 1_000_000.0_f32;
    let scale = 0.125_f32;

    let vals: Vec<f32> = (0..(n_heads * head_dim))
        .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
        .collect();
    // [B, H, T, D], the layout the attention block hands to `fast_rope`.
    let q = mlxcel_core::from_slice_f32(&vals, &[1, n_heads, 1, head_dim]);

    let scaled_at_4096 = mlxcel_core::fast_rope(&q, head_dim, false, base, scale, 4096);
    let unscaled_at_512 = mlxcel_core::fast_rope(&q, head_dim, false, base, 1.0, 512);
    let agreement = max_abs_diff(&scaled_at_4096, &unscaled_at_512);
    assert!(
        agreement < 1e-5,
        "a 1/8 scale at offset 4096 must equal an unscaled rotation at position 512, \
         max abs diff {agreement}"
    );

    // Guard: the comparison above would also pass if `fast_rope` ignored both
    // the scale and the offset. What the model did before this change is the
    // unscaled rotation at the true offset, and that must be materially
    // different, else the fix is a no-op on the family it targets.
    let unscaled_at_4096 = mlxcel_core::fast_rope(&q, head_dim, false, base, 1.0, 4096);
    let separation = max_abs_diff(&scaled_at_4096, &unscaled_at_4096);
    assert!(
        separation > 0.1,
        "the scaled and unscaled rotations at offset 4096 must differ materially, \
         max abs diff {separation}"
    );
}

// -----------------------------------------------------------------
// Exact-prefix snapshot prompt-cache support (issue #1335).
//
// The fixture is two layers under `sliding_window_pattern = 2`, so layer 0 is
// sliding and layer 1 is global. That is the smallest model that exercises
// both `Cache` arms in one snapshot, and with `sliding_window = 8` a 24-token
// prefill leaves the sliding ring wrapped while the global layer keeps every
// token. An exact restore has to survive both at once; a truncating restore
// has to decline once the ring wraps.
pub(crate) mod snapshot_prompt_cache {
    /// Sequence-id base for this module, so the ids stay readable as
    /// "issue 1335, sequence N" without tripping the inconsistent-digit-
    /// grouping lint that `1335_01` does.
    const SEQ_BASE: u64 = 1_335_000;

    use super::super::{Gemma3Model, Gemma3Wrapper, ModelArgs};
    use crate::models::pooled_model::Pooled;
    use mlxcel_core::cache::{KVCacheMode, SequenceId};
    use mlxcel_core::generate::{LanguageModel, ModelStateSnapshot};
    use mlxcel_core::weights::WeightMap;
    use mlxcel_core::{MlxArray, UniquePtr};

    const HIDDEN: i32 = 4;
    pub(super) const VOCAB: i32 = 8;
    const INTERMEDIATE: i32 = 8;
    const HEAD_DIM: i32 = 2;
    const HEADS: i32 = 2;
    const KV_HEADS: i32 = 1;
    const LAYERS: usize = 2;

    /// Deterministic small-magnitude weights.
    ///
    /// Constant weights would make every logit identical and turn each
    /// comparison below vacuous, so the fill is seeded per tensor and varies
    /// along the flat index.
    fn tensor(shape: &[i32], seed: u64) -> UniquePtr<MlxArray> {
        let len = shape.iter().product::<i32>() as usize;
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let data: Vec<f32> = (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
                unit * 0.4 - 0.2
            })
            .collect();
        mlxcel_core::from_slice_f32(&data, shape)
    }

    fn ones(shape: &[i32]) -> UniquePtr<MlxArray> {
        let len = shape.iter().product::<i32>() as usize;
        mlxcel_core::from_slice_f32(&vec![1.0_f32; len], shape)
    }

    /// The fixture config with a caller-chosen sliding window.
    ///
    /// Most tests here want a window narrow enough that a 24-token prefill
    /// wraps the ring. One wants the opposite: a window wide enough that
    /// `RotatingKVCache`'s decode-time growth (`step = 256`) can run the
    /// physical buffer past `offset` while the ring is still linear, which is
    /// the state a restored snapshot is in when the next turn's appended
    /// tokens arrive.
    fn synthetic_args_with_window(sliding_window: i32) -> ModelArgs {
        synthetic_args_with(i64::from(sliding_window), 2)
    }

    /// The synthetic Gemma 3 model with the given window and pattern, as the
    /// load returns it (issue #2790 checks that zeros are refused).
    pub(crate) fn try_load_with(
        sliding_window: i64,
        pattern: usize,
    ) -> Result<Gemma3Model, String> {
        Gemma3Model::from_weights(
            &synthetic_weights(),
            &synthetic_args_with(sliding_window, pattern),
        )
    }

    fn synthetic_args_with(sliding_window: i64, pattern: usize) -> ModelArgs {
        super::args(&format!(
            r#"{{
                "model_type": "gemma3_text",
                "hidden_size": 4,
                "num_hidden_layers": 2,
                "intermediate_size": 8,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 2,
                "rms_norm_eps": 1e-6,
                "vocab_size": 8,
                "rope_theta": 10000.0,
                "rope_local_base_freq": 10000.0,
                "query_pre_attn_scalar": 2.0,
                "sliding_window": {sliding_window},
                "sliding_window_pattern": {pattern},
                "max_position_embeddings": 4096
            }}"#
        ))
    }

    fn synthetic_weights() -> WeightMap {
        let mut w = WeightMap::new();
        w.insert(
            "model.embed_tokens.weight".into(),
            tensor(&[VOCAB, HIDDEN], 1),
        );
        w.insert("lm_head.weight".into(), tensor(&[VOCAB, HIDDEN], 2));
        w.insert("model.norm.weight".into(), ones(&[HIDDEN]));
        for layer in 0..LAYERS {
            let seed = 100 + layer as u64 * 10;
            let attn = format!("model.layers.{layer}.self_attn");
            w.insert(
                format!("{attn}.q_proj.weight"),
                tensor(&[HEADS * HEAD_DIM, HIDDEN], seed),
            );
            w.insert(
                format!("{attn}.k_proj.weight"),
                tensor(&[KV_HEADS * HEAD_DIM, HIDDEN], seed + 1),
            );
            w.insert(
                format!("{attn}.v_proj.weight"),
                tensor(&[KV_HEADS * HEAD_DIM, HIDDEN], seed + 2),
            );
            w.insert(
                format!("{attn}.o_proj.weight"),
                tensor(&[HIDDEN, HEADS * HEAD_DIM], seed + 3),
            );
            w.insert(format!("{attn}.q_norm.weight"), ones(&[HEAD_DIM]));
            w.insert(format!("{attn}.k_norm.weight"), ones(&[HEAD_DIM]));

            let mlp = format!("model.layers.{layer}.mlp");
            w.insert(
                format!("{mlp}.gate_proj.weight"),
                tensor(&[INTERMEDIATE, HIDDEN], seed + 4),
            );
            w.insert(
                format!("{mlp}.up_proj.weight"),
                tensor(&[INTERMEDIATE, HIDDEN], seed + 5),
            );
            w.insert(
                format!("{mlp}.down_proj.weight"),
                tensor(&[HIDDEN, INTERMEDIATE], seed + 6),
            );

            for norm in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                w.insert(
                    format!("model.layers.{layer}.{norm}.weight"),
                    ones(&[HIDDEN]),
                );
            }
        }
        w
    }

    /// The fixture on the ring storage and its snapshot path (the storage
    /// a quantized configuration keeps; FP16 sequences are paged, #3256).
    pub(super) fn build_wrapper() -> Pooled<Gemma3Wrapper> {
        build_wrapper_with_window(8)
    }

    pub(crate) fn build_wrapper_with_window(sliding_window: i32) -> Pooled<Gemma3Wrapper> {
        Pooled::new(bare_wrapper(sliding_window).without_paged_sliding())
    }

    /// The fixture as the server runs it: FP16 sequences on paged blocks.
    pub(crate) fn bare_wrapper(sliding_window: i32) -> Gemma3Wrapper {
        let args = synthetic_args_with_window(sliding_window);
        let weights = synthetic_weights();
        Gemma3Wrapper::new(
            Gemma3Model::from_weights(&weights, &args).expect("synthetic Gemma 3 must load"),
        )
    }

    pub(super) fn to_vec_f32(arr: &MlxArray) -> Vec<f32> {
        let arr_f32 = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&arr_f32);
        mlxcel_core::array_to_raw_bytes(&arr_f32)
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }

    pub(super) fn ids(range: std::ops::Range<i32>) -> Vec<i32> {
        range.map(|i| i.rem_euclid(VOCAB - 1) + 1).collect()
    }

    pub(super) fn prefill(wrapper: &Pooled<Gemma3Wrapper>, seq: SequenceId, tokens: &[i32]) {
        wrapper.prepare_sequence_state(seq);
        let prompt = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let _ = wrapper.forward_with_sequence_id(&prompt, Some(seq), &mut [], None);
    }

    /// Feed a multi-token chunk to a sequence that already has state, the way
    /// the server prefills the tokens a prompt-cache hit did not cover.
    ///
    /// Deliberately not `prefill`: that one calls `prepare_sequence_state`,
    /// which throws the restored caches away and turns the append into a cold
    /// run.
    fn append_prefill(
        wrapper: &Pooled<Gemma3Wrapper>,
        seq: SequenceId,
        tokens: &[i32],
    ) -> Vec<f32> {
        let chunk = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let logits = wrapper.forward_with_sequence_id(&chunk, Some(seq), &mut [], None);
        to_vec_f32(logits.as_ref().expect("logits"))
    }

    pub(super) fn decode(wrapper: &Pooled<Gemma3Wrapper>, seq: SequenceId, token: i32) -> Vec<f32> {
        let input = mlxcel_core::from_slice_i32(&[token], &[1, 1]);
        let logits = wrapper.forward_with_sequence_id(&input, Some(seq), &mut [], None);
        to_vec_f32(logits.as_ref().expect("logits"))
    }

    pub(super) fn assert_logits_agree(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: logit count");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            let abs = (g - w).abs();
            let rel = abs / w.abs().max(1.0);
            assert!(
                abs < 1e-3 || rel < 1e-3,
                "{what}: logit[{i}] restored={g}, reference={w}, abs={abs}, rel={rel}"
            );
        }
    }

    #[test]
    fn gemma3_declares_snapshot_reuse() {
        // The ring storage takes snapshots; an FP16 paged sequence is reused
        // as a paged prompt-cache entry instead (#3256).
        assert!(build_wrapper().supports_snapshot_reuse());
        let paged = bare_wrapper(8);
        assert!(paged.supports_paged_sliding_state());
        assert!(!paged.supports_snapshot_reuse());
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn snapshot_restore_matches_cold_decode() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // 24 prefill tokens plus 8 decode steps puts the sliding layer well
        // past its 8-token window, so the ring has wrapped and the restore
        // has to reproduce the ring geometry, not just the buffer contents.
        let cold = build_wrapper();
        let seq_cold = SequenceId::from_raw(SEQ_BASE + 1);
        let prompt = ids(0..24);
        prefill(&cold, seq_cold, &prompt);
        let decoded = ids(24..32);
        for &token in &decoded {
            let _ = decode(&cold, seq_cold, token);
        }

        let snapshot = cold
            .snapshot_sequence_state(seq_cold, 32)
            .expect("Gemma 3 must donate a non-empty snapshot");
        assert_eq!(snapshot.family(), "gemma3");
        assert_eq!(snapshot.token_len(), 32);

        let restored = build_wrapper();
        let seq_restored = SequenceId::from_raw(SEQ_BASE + 2);
        restored.prepare_sequence_state(seq_restored);
        restored
            .restore_sequence_state(seq_restored, &snapshot)
            .expect("Gemma 3 must restore its own snapshot");

        for token in ids(32..36) {
            let reference = decode(&cold, seq_cold, token);
            let got = decode(&restored, seq_restored, token);
            assert_logits_agree(&got, &reference, "exact snapshot restore");
        }
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn appended_prefill_after_a_restore_matches_a_cold_run() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // The server's own shape, which single-token decode after a restore
        // does not reach: turn one prefills and decodes, the snapshot is
        // donated at the end of it, and turn two restores that snapshot and
        // prefills the APPENDED tokens as one multi-token forward.
        //
        // Only the multi-token forward builds a prefill mask, and only a cache
        // that has decoded carries `physical > offset`, so this pairing is the
        // one that exposed a mask sized from the physical buffer length rather
        // than the visible window (issue #1335). The window is wide here on
        // purpose: under the 8-token window of the other tests, the physical
        // buffer cannot outgrow `min(offset, window - 1)` and the defect hides.
        let window = 512;
        let cold = build_wrapper_with_window(window);
        let seq_cold = SequenceId::from_raw(SEQ_BASE + 9);
        prefill(&cold, seq_cold, &ids(0..6));
        for token in ids(6..10) {
            let _ = decode(&cold, seq_cold, token);
        }

        let snapshot = cold
            .snapshot_sequence_state(seq_cold, 10)
            .expect("Gemma 3 must donate a non-empty snapshot");

        let restored = build_wrapper_with_window(window);
        let seq_restored = SequenceId::from_raw(SEQ_BASE + 10);
        restored.prepare_sequence_state(seq_restored);
        restored
            .restore_sequence_state(seq_restored, &snapshot)
            .expect("Gemma 3 must restore its own snapshot");

        let appended = ids(10..13);
        let reference = append_prefill(&cold, seq_cold, &appended);
        let got = append_prefill(&restored, seq_restored, &appended);
        assert_logits_agree(&got, &reference, "appended prefill after restore");
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn truncated_restore_matches_a_cold_prefill_of_the_same_prefix() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // Under the 8-token window a 6-token prefill leaves the sliding ring
        // unwrapped, which is the whole precondition for a truncating restore.
        let source = build_wrapper();
        let seq_source = SequenceId::from_raw(SEQ_BASE + 3);
        prefill(&source, seq_source, &ids(0..6));
        let snapshot = source
            .snapshot_sequence_state(seq_source, 6)
            .expect("snapshot");
        assert!(source.snapshot_truncatable_to(&snapshot, 4));
        assert!(
            !source.snapshot_truncatable_to(&snapshot, 7),
            "cannot invent tokens the snapshot never held"
        );

        let adopted = build_wrapper();
        let seq_adopted = SequenceId::from_raw(SEQ_BASE + 4);
        adopted.prepare_sequence_state(seq_adopted);
        adopted
            .restore_sequence_state_truncated(seq_adopted, &snapshot, 4)
            .expect("truncating restore must succeed while the ring is unwrapped");

        let control = build_wrapper();
        let seq_control = SequenceId::from_raw(SEQ_BASE + 5);
        prefill(&control, seq_control, &ids(0..4));

        let next = ids(4..5)[0];
        let got = decode(&adopted, seq_adopted, next);
        let want = decode(&control, seq_control, next);
        assert_logits_agree(&got, &want, "truncated restore versus cold prefill");
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn a_wrapped_sliding_layer_declines_a_truncating_restore() {
        let wrapper = build_wrapper();
        let seq = SequenceId::from_raw(SEQ_BASE + 6);
        prefill(&wrapper, seq, &ids(0..24));
        let snapshot = wrapper.snapshot_sequence_state(seq, 24).expect("snapshot");
        assert!(
            !wrapper.snapshot_truncatable_to(&snapshot, 10),
            "a wrapped sliding ring no longer keeps logical token t at slot t"
        );
        let err = wrapper
            .restore_sequence_state_truncated(SequenceId::from_raw(SEQ_BASE + 7), &snapshot, 10)
            .expect_err("a declined truncation must not install a partial state");
        assert!(
            err.contains("cannot be truncated"),
            "unexpected error: {err}"
        );
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn a_foreign_family_snapshot_is_refused() {
        let wrapper = build_wrapper();
        let foreign = ModelStateSnapshot::new("gemma4", 4);
        let err = wrapper
            .restore_sequence_state(SequenceId::from_raw(SEQ_BASE + 8), &foreign)
            .expect_err("a Gemma 4 snapshot must not land in Gemma 3");
        assert!(err.contains("gemma4"), "unexpected error: {err}");
        assert!(!wrapper.snapshot_truncatable_to(&foreign, 2));
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn a_quantized_cache_mode_declines_the_restore() {
        // The shared serializer refuses to install an Fp16 snapshot into a
        // cache configured for a quantized mode. `kv_snapshot_tests.rs` pins
        // that check directly; this pins that Gemma 3's own wiring surfaces
        // it too, through `set_kv_cache_layer_modes` rather than the raw
        // cache constructors.
        let cold = build_wrapper();
        let seq_cold = SequenceId::from_raw(SEQ_BASE + 11);
        prefill(&cold, seq_cold, &ids(0..6));
        let snapshot = cold
            .snapshot_sequence_state(seq_cold, 6)
            .expect("Gemma 3 must donate a non-empty snapshot");

        let quantized = build_wrapper();
        quantized.set_kv_cache_layer_modes(vec![KVCacheMode::Int8; LAYERS]);
        let err = quantized
            .restore_sequence_state(SequenceId::from_raw(SEQ_BASE + 12), &snapshot)
            .expect_err("an Fp16 snapshot must not land in an Int8-configured cache");
        assert!(
            err.contains("does not match configured cache mode"),
            "unexpected error: {err}"
        );
    }

    /// Issue #1991: a multi-token forward whose mask would be plain causal
    /// runs with no mask array and MLX's maskless causal SDPA. Each prefill
    /// row must match the same position decoded one token at a time (the
    /// decode path does not change), for a fresh prefill inside the window, a
    /// continued prefill with an offset inside the window, and prefills past
    /// the 8-token window where the sliding layer keeps its mask and the
    /// global layer still goes maskless.
    #[test]
    fn prefill_rows_match_token_by_token_decode() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let vocab = VOCAB as usize;
        for (case, (warm, chunk)) in [(0usize, 6usize), (3, 4), (0, 12), (5, 6)]
            .into_iter()
            .enumerate()
        {
            let tokens = ids(0..(warm + chunk) as i32);

            let reference = build_wrapper();
            let seq_ref = SequenceId::from_raw(SEQ_BASE + 40 + case as u64);
            reference.prepare_sequence_state(seq_ref);
            let want: Vec<Vec<f32>> = tokens
                .iter()
                .map(|&t| decode(&reference, seq_ref, t))
                .collect();

            let model = build_wrapper();
            let seq = SequenceId::from_raw(SEQ_BASE + 50 + case as u64);
            model.prepare_sequence_state(seq);
            if warm > 0 {
                let _ = append_prefill(&model, seq, &tokens[..warm]);
            }
            let got = append_prefill(&model, seq, &tokens[warm..]);
            assert_eq!(got.len(), chunk * vocab, "case {case}: logits shape");
            for row in 0..chunk {
                assert_logits_agree(
                    &got[row * vocab..(row + 1) * vocab],
                    &want[warm + row],
                    &format!("warm {warm} chunk {chunk} row {row}"),
                );
            }
        }
    }
}

// -----------------------------------------------------------------
// Prefill mask width versus the keys a rotating cache actually returns
// (issue #1335).
//
// `CacheInterface::live_len` sizes the sliding prefill mask, and the mask has
// to be exactly as wide as the K/V the same forward's `update_and_fetch`
// returns. The two agree for a cache built by prefill alone, because
// `update_concat` stores precisely what it returns. They part company after a
// single decode step: `update_in_place` grows the physical buffer by `step`
// (256) tokens ahead of `offset`, and `update_concat` still concatenates only
// the visible `min(physical, offset)` prior keys onto the new ones. Reading
// the physical length back as the live length therefore built a mask wider
// than the scores, which `broadcast_shapes` rejects.
//
// Prefill-only serving never reached that state, which is why it went
// unnoticed until a prompt-cache snapshot restore was followed by the
// appended-token prefill of the next turn.
mod rotating_live_len {
    use crate::models::gemma3::CacheInterface;
    use mlxcel_core::cache::KVCacheMode;
    use mlxcel_core::layers::RotatingKVCache;
    use mlxcel_core::utils::create_sliding_window_prefill_mask;
    use mlxcel_core::{MlxArray, UniquePtr};

    const WINDOW: i32 = 512;
    const KV_HEADS: i32 = 1;
    const HEAD_DIM: i32 = 2;

    fn kv(tokens: i32) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let shape = [1, KV_HEADS, tokens, HEAD_DIM];
        let len = (KV_HEADS * tokens * HEAD_DIM) as usize;
        let keys: Vec<f32> = (0..len).map(|i| i as f32 * 0.01).collect();
        let values: Vec<f32> = (0..len).map(|i| 1.0 - i as f32 * 0.01).collect();
        (
            mlxcel_core::from_slice_f32(&keys, &shape),
            mlxcel_core::from_slice_f32(&values, &shape),
        )
    }

    fn physical_len(cache: &RotatingKVCache) -> i32 {
        cache
            .keys
            .as_ref()
            .and_then(|k| k.as_ref())
            .map(|k| mlxcel_core::array_shape(k)[2])
            .expect("fixture cache must hold keys")
    }

    #[test]
    fn live_len_matches_the_keys_a_multi_token_append_returns() {
        let mut cache = RotatingKVCache::new(WINDOW);

        // Turn one: a six-token prefill, then one decode step.
        let (k, v) = kv(6);
        cache.update_and_fetch(k, v);
        let (k, v) = kv(1);
        cache.update_and_fetch(k, v);

        // Fixture guard. Without the `step`-sized growth there is nothing for
        // this test to catch, and a future change to `RotatingKVCache`'s
        // growth policy should fail here rather than pass vacuously.
        assert!(
            physical_len(&cache) > cache.offset,
            "fixture must reach physical > offset; physical {}, offset {}",
            physical_len(&cache),
            cache.offset
        );

        // Turn two: the appended-token prefill. The mask is sized before the
        // forward, from the cache; the keys come out of it.
        let live_len = CacheInterface::live_len(&cache);
        let appended = 3;
        let mask = create_sliding_window_prefill_mask(appended, live_len, WINDOW);
        let mask_keys = *mlxcel_core::array_shape(&mask)
            .last()
            .expect("mask must be rank >= 1");

        let (k, v) = kv(appended);
        let (returned_keys, _) = cache.update_and_fetch(k, v);
        let returned = mlxcel_core::array_shape(&returned_keys)[2];

        assert_eq!(
            mask_keys, returned,
            "prefill mask key axis {mask_keys} must equal the {returned} keys the cache returned"
        );
    }

    // Turbo4Asym sliding storage (`--kv-cache-mode fp16+turbo4`, #1793).
    // Its V is quantized per token at head dims the rotation supports, so the
    // fixture uses a wider head than the FP16 one above.
    const TURBO_HEAD_DIM: i32 = 64;

    fn turbo_kv(tokens: i32) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let shape = [1, KV_HEADS, tokens, TURBO_HEAD_DIM];
        let len = (KV_HEADS * tokens * TURBO_HEAD_DIM) as usize;
        let keys: Vec<f32> = (0..len).map(|i| (i % 97) as f32 * 0.01).collect();
        let values: Vec<f32> = (0..len).map(|i| 1.0 - (i % 89) as f32 * 0.01).collect();
        (
            mlxcel_core::from_slice_f32(&keys, &shape),
            mlxcel_core::from_slice_f32(&values, &shape),
        )
    }

    /// Size the sliding mask from the cache, append, and assert the mask's
    /// key axis equals the returned keys.
    fn assert_turbo_append_matches_live_len(cache: &mut RotatingKVCache, appended: i32) {
        let live_len = CacheInterface::live_len(cache);
        let mask = create_sliding_window_prefill_mask(appended, live_len, WINDOW);
        let mask_keys = *mlxcel_core::array_shape(&mask)
            .last()
            .expect("mask must be rank >= 1");
        let (k, v) = turbo_kv(appended);
        let (returned_keys, _) = cache.update_and_fetch(k, v);
        let returned = mlxcel_core::array_shape(&returned_keys)[2];
        assert_eq!(
            mask_keys, returned,
            "turbo prefill mask key axis {mask_keys} (live_len {live_len}) must equal the \
             {returned} keys the cache returned"
        );
    }

    #[test]
    fn turbo_live_len_matches_the_keys_a_multi_token_append_returns() {
        let mut cache = RotatingKVCache::new_with_mode(WINDOW, KVCacheMode::Turbo4Asym);
        let (k, v) = turbo_kv(6);
        cache.update_and_fetch(k, v);
        let (k, v) = turbo_kv(1);
        cache.update_and_fetch(k, v);
        assert!(
            physical_len(&cache) > cache.offset,
            "fixture must reach physical > offset; physical {}, offset {}",
            physical_len(&cache),
            cache.offset
        );
        assert_turbo_append_matches_live_len(&mut cache, 3);
    }

    /// A speculative rollback (`trim`) rewinds `offset` and `idx` and leaves
    /// the draft keys in the buffer; the next verify block must not return them.
    #[test]
    fn turbo_live_len_matches_the_keys_after_a_trim_rollback() {
        let mut cache = RotatingKVCache::new_with_mode(WINDOW, KVCacheMode::Turbo4Asym);
        let (k, v) = turbo_kv(6);
        cache.update_and_fetch(k, v);
        let (k, v) = turbo_kv(1);
        cache.update_and_fetch(k, v);
        let (k, v) = turbo_kv(4);
        cache.update_and_fetch(k, v);
        assert_eq!(cache.trim(3), 3);
        assert!(
            physical_len(&cache) > cache.offset,
            "fixture must leave rolled-back keys past offset; physical {}, offset {}",
            physical_len(&cache),
            cache.offset
        );
        assert_turbo_append_matches_live_len(&mut cache, 2);
    }
}

// -----------------------------------------------------------------
// The cache-owned attention entry (issue #2172, ADR 0008 / ADR 0009).
//
// Gemma 3's attention block used to spell out `update_and_fetch` plus SDPA
// itself and, in the batched decode, pick a dense-pointer paged kernel from
// the scheduler's `DecodeBatchContext`. Both forwards now hand the projected
// Q/K/V to `Cache::attend`, which routes a global layer to `KVCache::attend`
// and a sliding layer to `RotatingKVCache::attend`. The first module pins
// that the entry runs the same ops the block ran for FP16 storage, bit for
// bit, prefill and wrapped decode alike; the second pins the batched decode
// of the synthetic model against single-row decode of the same sequences.
mod cache_attend_entry {
    use super::super::Cache;
    use mlxcel_core::cache::{KVCacheMode, KvAttention};
    use mlxcel_core::layers::{KVCache, RotatingKVCache};
    use mlxcel_core::{MlxArray, UniquePtr};

    const HEADS: i32 = 2;
    const KV_HEADS: i32 = 1;
    const DIM: i32 = 4;
    const SCALE: f32 = 0.5;

    struct Rng(u64);

    impl Rng {
        fn next_f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        }
        fn array(&mut self, shape: &[i32]) -> UniquePtr<MlxArray> {
            let n: usize = shape.iter().map(|d| *d as usize).product();
            let data: Vec<f32> = (0..n).map(|_| self.next_f32()).collect();
            let f32_arr = mlxcel_core::from_slice_f32(&data, shape);
            mlxcel_core::astype(&f32_arr, mlxcel_core::dtype::FLOAT16)
        }
        fn step(
            &mut self,
            len: i32,
        ) -> (
            UniquePtr<MlxArray>,
            UniquePtr<MlxArray>,
            UniquePtr<MlxArray>,
        ) {
            (
                self.array(&[1, HEADS, len, DIM]),
                self.array(&[1, KV_HEADS, len, DIM]),
                self.array(&[1, KV_HEADS, len, DIM]),
            )
        }
    }

    fn to_vec_f32(arr: &MlxArray) -> Vec<f32> {
        let arr_f32 = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&arr_f32);
        mlxcel_core::array_to_raw_bytes(&arr_f32)
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }

    /// What `Attention::forward` did before #2172, verbatim: `window_size` is
    /// the sliding window on a sliding layer and `0` on a global one.
    fn block_reference(
        cache: &mut Cache,
        window_size: i32,
        q: &MlxArray,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let l = mlxcel_core::array_shape(q)[2];
        let (cache_k, cache_v) = match cache {
            Cache::Standard(c) => c.update_and_fetch(k, v),
            Cache::Rotating(c) => c.update_and_fetch(k, v),
        };
        let k_len = mlxcel_core::array_shape(&cache_k)[2];
        if mask.is_none() && l > 1 && (window_size == 0 || k_len <= window_size) {
            mlxcel_core::causal_attention(q, &cache_k, &cache_v, SCALE, 0.0, 0)
        } else {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    q,
                    &cache_k,
                    &cache_v,
                    SCALE,
                    mask_ptr,
                    0.0,
                    window_size,
                )
            }
        }
    }

    fn assert_entry_matches_block(
        mut got: Cache,
        mut want: Cache,
        window_size: i32,
        prefill: i32,
        decode_steps: usize,
        label: &str,
    ) {
        let mut rng = Rng(0x0002_1727 | 1);
        let (q, k, v) = rng.step(prefill);
        let (k2, v2) = (mlxcel_core::copy(&k), mlxcel_core::copy(&v));
        let a = got.attend(&q, k, v, SCALE, None);
        let b = block_reference(&mut want, window_size, &q, k2, v2, None);
        assert_eq!(to_vec_f32(&a), to_vec_f32(&b), "{label}: prefill differs");
        for i in 0..decode_steps {
            let (q, k, v) = rng.step(1);
            let (k2, v2) = (mlxcel_core::copy(&k), mlxcel_core::copy(&v));
            let a = got.attend(&q, k, v, SCALE, None);
            let b = block_reference(&mut want, window_size, &q, k2, v2, None);
            assert_eq!(
                to_vec_f32(&a),
                to_vec_f32(&b),
                "{label}: decode {i} differs"
            );
            assert_eq!(got.offset(), want.offset(), "{label}: offset at {i}");
        }
    }

    #[test]
    fn global_fp16_layer_takes_the_route_the_block_ran() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        assert_entry_matches_block(
            Cache::Standard(KVCache::new()),
            Cache::Standard(KVCache::new()),
            0,
            5,
            4,
            "global fp16",
        );
    }

    /// Int8 storage has no dequant-first or compressed decode variant, so a
    /// global Int8 layer still runs `update_and_fetch` plus SDPA, op for op.
    #[test]
    fn global_int8_layer_takes_the_route_the_block_ran() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        assert_entry_matches_block(
            Cache::Standard(KVCache::new_with_mode(KVCacheMode::Int8)),
            Cache::Standard(KVCache::new_with_mode(KVCacheMode::Int8)),
            0,
            5,
            4,
            "global int8",
        );
    }

    /// A Turbo4Delegated global layer is one of the routes #2172 changed
    /// (ADR 0009 Consequences (2)): before, the block ran `update_and_fetch`
    /// plus SDPA; the entry now decodes through
    /// `update_and_turbo4_delegated_attention` whenever its gate is on (the
    /// default), the dequant-first compressed route ADR 0002 picked. Prefill
    /// is unchanged. This pins the decode route against a twin cache that
    /// calls that variant directly; with the gate off the entry falls back to
    /// the block's ops.
    #[test]
    fn global_turbo4_delegated_layer_decodes_through_the_delegated_route() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let delegated =
            mlxcel_core::cache::turbo::sparse_v::turbo4_delegated_compressed_attention_enabled();
        let mut got = Cache::Standard(KVCache::new_with_mode(KVCacheMode::Turbo4Delegated));
        let mut want = Cache::Standard(KVCache::new_with_mode(KVCacheMode::Turbo4Delegated));
        let mut rng = Rng(0x0002_1728 | 1);
        let (q, k, v) = rng.step(6);
        let (k2, v2) = (mlxcel_core::copy(&k), mlxcel_core::copy(&v));
        let a = got.attend(&q, k, v, SCALE, None);
        let b = block_reference(&mut want, 0, &q, k2, v2, None);
        assert_eq!(to_vec_f32(&a), to_vec_f32(&b), "prefill differs");
        for i in 0..4 {
            let (q, k, v) = rng.step(1);
            let (k2, v2) = (mlxcel_core::copy(&k), mlxcel_core::copy(&v));
            let a = got.attend(&q, k, v, SCALE, None);
            let b = match (&mut want, delegated) {
                (Cache::Standard(c), true) => {
                    c.update_and_turbo4_delegated_attention(&q, k2, v2, SCALE, None)
                }
                (want, _) => block_reference(want, 0, &q, k2, v2, None),
            };
            assert_eq!(to_vec_f32(&a), to_vec_f32(&b), "decode {i} differs");
            assert_eq!(got.offset(), want.offset(), "offset at {i}");
        }
    }

    #[test]
    fn sliding_fp16_layer_takes_the_route_the_block_ran_through_the_wrap() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let window = 6;
        assert_entry_matches_block(
            Cache::Rotating(RotatingKVCache::new(window)),
            Cache::Rotating(RotatingKVCache::new(window)),
            window,
            4,
            6,
            "sliding fp16",
        );
    }

    /// A Turbo4Asym sliding layer dequantizes on read inside
    /// `update_and_fetch`; the entry keeps that write path, so it is the same
    /// ops for quantized sliding storage as for FP16.
    #[test]
    fn sliding_turbo4_asym_layer_takes_the_route_the_block_ran() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let window = 32;
        assert_entry_matches_block(
            Cache::Rotating(RotatingKVCache::new_with_mode(
                window,
                KVCacheMode::Turbo4Asym,
            )),
            Cache::Rotating(RotatingKVCache::new_with_mode(
                window,
                KVCacheMode::Turbo4Asym,
            )),
            window,
            8,
            3,
            "sliding turbo4asym",
        );
    }
}

mod batched_decode_entry {
    use super::snapshot_prompt_cache::*;
    use mlxcel_core::cache::SequenceId;
    use mlxcel_core::generate::LanguageModel;
    use mlxcel_core::layers::KVCache;

    const SEQ_BASE: u64 = 2_172_000;

    /// Batched decode (`forward_batched_with_ids`, the entry `Engine::step`
    /// takes for `B > 1`) of two sequences whose sliding rings have wrapped
    /// agrees with single-row decode of twin sequences: the batched route
    /// projects once for the batch and attends per row through
    /// `Cache::attend`, the single-row route through the same entry.
    #[test]
    fn batched_decode_matches_single_row_decode_past_the_window() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let wrapper = build_wrapper_with_window(4);
        let vocab = VOCAB as usize;
        let prompts = [ids(0..10), ids(3..10)];
        let batched = [
            SequenceId::from_raw(SEQ_BASE + 1),
            SequenceId::from_raw(SEQ_BASE + 2),
        ];
        let single = [
            SequenceId::from_raw(SEQ_BASE + 3),
            SequenceId::from_raw(SEQ_BASE + 4),
        ];
        for row in 0..2 {
            prefill(&wrapper, batched[row], &prompts[row]);
            prefill(&wrapper, single[row], &prompts[row]);
        }

        for (step, pair) in [(1, 2), (5, 7), (3, 3)].into_iter().enumerate() {
            let want = [
                decode(&wrapper, single[0], pair.0),
                decode(&wrapper, single[1], pair.1),
            ];
            let input = mlxcel_core::from_slice_i32(&[pair.0, pair.1], &[2, 1]);
            let mut c0: Vec<KVCache> = Vec::new();
            let mut c1: Vec<KVCache> = Vec::new();
            let mut batch_caches = [c0.as_mut_slice(), c1.as_mut_slice()];
            let logits = wrapper.forward_batched_with_ids(
                &input,
                Some(&batched[..]),
                &mut batch_caches,
                None,
            );
            assert_eq!(mlxcel_core::array_shape(&logits), vec![2, 1, VOCAB]);
            let got = to_vec_f32(&logits);
            for row in 0..2 {
                assert_logits_agree(
                    &got[row * vocab..(row + 1) * vocab],
                    &want[row],
                    &format!("step {step} row {row}"),
                );
            }
        }
    }
}

#[path = "gemma3_vlm_mask_tests.rs"]
mod vlm_external_mask;

#[path = "gemma3_layer_state_tests.rs"]
mod layer_state;

// Snapshot donation and restore under a quantized KV mode table (issue #3250).
#[path = "gemma3_quantized_snapshot_tests.rs"]
mod quantized_snapshot;

#[path = "gemma3_paged_sliding_tests.rs"]
mod paged_sliding;

// A ModelOpt NVFP4 MLP: each projection carries a per-tensor scale beside its
// block scales. The fused forward has no argument for it and ran all three
// projections unscaled, with no error.
#[test]
fn a_gemma3_mlp_preserves_each_projection_global_scale() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use mlxcel_core::hardware::{QuantMode, QuantModeSupport, quant_mode_support};
    use mlxcel_core::weights::WeightMap;

    if quant_mode_support(QuantMode::Nvfp4) != QuantModeSupport::Native {
        eprintln!("skipping: this backend has no native NVFP4 kernel");
        return;
    }
    let declared = args(
        r#"{
        "hidden_size": 64, "intermediate_size": 128,
        "quantization": {"group_size": 16, "bits": 4}
    }"#,
    );
    let values: Vec<f32> = (0..128).map(|i| ((i % 13) as f32 - 6.0) * 0.03).collect();
    let x = mlxcel_core::from_slice_f32(&values, &[1, 2, 64]);
    let mut failed = Vec::new();
    for scales in [
        [1.0, 1.0, 1.0],
        [0.5, 1.0, 1.0],
        [1.0, 2.0, 1.0],
        [1.0, 1.0, 3.25],
        [0.5, 2.0, 3.25],
    ] {
        let mut weights = WeightMap::new();
        for (index, (name, out, input)) in [
            ("gate_proj", 128, 64),
            ("up_proj", 128, 64),
            ("down_proj", 64, 128),
        ]
        .into_iter()
        .enumerate()
        {
            let dense: Vec<f32> = (0..out * input)
                .map(|i| (((i * 17 + index as i32 * 23) % 101) as f32 - 50.0) * 0.002)
                .collect();
            let dense = mlxcel_core::from_slice_f32(&dense, &[out, input]);
            let packed = mlxcel_core::quantize_weights_with_mode(&dense, 16, 4, "nvfp4");
            let prefix = format!("mlp.{name}");
            weights.insert(
                format!("{prefix}.weight"),
                mlxcel_core::quantized_weights_w(&packed),
            );
            weights.insert(
                format!("{prefix}.scales"),
                mlxcel_core::quantized_weights_scales(&packed),
            );
            weights.insert(
                format!("{prefix}.global_scale"),
                mlxcel_core::from_slice_f32(&[scales[index]], &[1]),
            );
        }
        let mlp =
            super::MLP::from_weights(&weights, &declared, "mlp").expect("synthetic NVFP4 MLP");
        let gate = mlp.gate_proj.forward(&x);
        let up = mlp.up_proj.forward(&x);
        let activated = mlxcel_core::compiled_geglu_approx_activation(&gate, &up);
        let expected = mlp.down_proj.forward(&activated);
        let actual = mlp.forward(&x);
        let actual_values = to_vec(&actual);
        let expected_values = to_vec(&expected);
        assert_eq!(actual_values.len(), expected_values.len());
        assert!(!actual_values.is_empty());
        // f32::max ignores an isolated NaN; reject it explicitly so an invalid
        // calculation cannot accidentally count as numerical agreement.
        assert!(
            actual_values
                .iter()
                .chain(&expected_values)
                .all(|v| v.is_finite()),
            "non-finite output for global scales {scales:?}"
        );
        let error = actual_values
            .iter()
            .zip(&expected_values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        eprintln!("MLP global scales {scales:?}: max_abs={error:e}");
        if error > 1e-5 {
            failed.push((scales, error));
        }

        // The same numbers without `UnifiedLinear`'s own scale handling: the
        // unit-scale projections, each multiplied by its scalar on the host.
        let unit = {
            let mut unit = WeightMap::new();
            for (name, tensor) in &weights {
                let tensor = if name.ends_with(".global_scale") {
                    mlxcel_core::from_slice_f32(&[1.0], &[1])
                } else {
                    mlxcel_core::copy(tensor)
                };
                unit.insert(name.clone(), tensor);
            }
            super::MLP::from_weights(&unit, &declared, "mlp").expect("unit-scale MLP")
        };
        let times = |array: &mlxcel_core::MlxArray, factor: f32| -> Vec<f32> {
            to_vec(array).into_iter().map(|v| v * factor).collect()
        };
        let gate = mlxcel_core::from_slice_f32(
            &times(&unit.gate_proj.forward(&x), scales[0]),
            &[1, 2, 128],
        );
        let up =
            mlxcel_core::from_slice_f32(&times(&unit.up_proj.forward(&x), scales[1]), &[1, 2, 128]);
        let activated = mlxcel_core::compiled_geglu_approx_activation(&gate, &up);
        let reference = times(&unit.down_proj.forward(&activated), scales[2]);
        let largest = reference.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let off = actual_values
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        eprintln!("MLP global scales {scales:?}: host reference max_abs={off:e} of {largest:e}");
        assert!(largest > 1e-5, "a degenerate reference: {largest}");
        if off > 1e-4 * largest {
            failed.push((scales, off));
        }
    }
    assert!(failed.is_empty(), "MLP global-scale mismatches: {failed:?}");
}

#[test]
fn embedding_scale_matches_the_upstream_bf16_grid_values() {
    use super::embedding_scale;
    assert_eq!(embedding_scale(2560), 50.5);
    assert_eq!(embedding_scale(3840), 62.0);
    assert_eq!(embedding_scale(5376), 73.5);
    // The value sits on the bf16 grid, so a BFLOAT16 round trip keeps its bits.
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for hidden in [2560usize, 3840, 5376] {
        let scale = embedding_scale(hidden);
        assert_eq!(
            scale.to_bits() & 0xffff,
            0,
            "embedding_scale({hidden}) is not bf16"
        );
        let x = mlxcel_core::from_slice_f32(&[scale], &[1]);
        let bf = mlxcel_core::astype(&x, mlxcel_core::dtype::BFLOAT16);
        let back = mlxcel_core::astype(&bf, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&back);
        let round_tripped = mlxcel_core::utils::array_to_vec_f32(&back)[0];
        assert_eq!(
            round_tripped.to_bits(),
            scale.to_bits(),
            "embedding_scale({hidden}) changed across a BFLOAT16 round trip"
        );
    }
}
