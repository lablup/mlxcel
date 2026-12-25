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

use super::{ModelArgs, Phi3Attention, Phi3Model, SuRope, SuRopeTable};
use mlxcel_core::weights::WeightMap;

fn test_args() -> ModelArgs {
    serde_json::from_value(serde_json::json!({
        "model_type": "phi3",
        "hidden_size": 3072,
        "num_hidden_layers": 32,
        "intermediate_size": 8192,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-5,
        "vocab_size": 1000
    }))
    .unwrap()
}

#[test]
fn phi3_model_args_default_to_full_rotary_dims() {
    let args = test_args();
    assert_eq!(args.head_dim(), 128);
    assert_eq!(args.rope_dims(), 128);
}

#[test]
fn phi3_model_args_support_partial_rotary_factor() {
    let args: ModelArgs = serde_json::from_value(serde_json::json!({
        "model_type": "phi4mm",
        "hidden_size": 3072,
        "num_hidden_layers": 32,
        "intermediate_size": 8192,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-5,
        "vocab_size": 1000,
        "partial_rotary_factor": 0.75
    }))
    .unwrap();

    assert_eq!(args.head_dim(), 128);
    assert_eq!(args.rope_dims(), 96);
}

// LongRoPE table construction and selection (#1358).

/// Read a float32 array back into a `Vec<f32>` in row-major order.
fn to_vec(a: &mlxcel_core::MlxArray) -> Vec<f32> {
    let n = mlxcel_core::array_size(a);
    // Flatten first so the same helper reads a `[d/2]` frequency table and a
    // `[B, H, T, D]` projection.
    let flat = mlxcel_core::reshape(a, &[n as i32]);
    mlxcel_core::eval(&flat);
    (0..n)
        .map(|i| {
            let element = mlxcel_core::slice(&flat, &[i as i32], &[i as i32 + 1]);
            mlxcel_core::item_f32(&element)
        })
        .collect()
}

/// A `phi3` config with `head_dim = 8` (so `rope_dims / 2 = 4`) plus whatever
/// the caller merges into it.
fn args_with(overrides: serde_json::Value) -> ModelArgs {
    let mut config = serde_json::json!({
        "model_type": "phi3",
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rms_norm_eps": 1e-5,
        "vocab_size": 32,
        "rope_theta": 10000.0
    });
    let object = config.as_object_mut().expect("config is an object");
    for (key, value) in overrides.as_object().expect("overrides is an object") {
        object.insert(key.clone(), value.clone());
    }
    serde_json::from_value(config).expect("config parses")
}

pub(crate) fn tiny_longrope_model() -> Phi3Model {
    tiny_longrope_model_with(false)
}

/// `L = 3`. With `quantized`, every projection is a 4-bit triple, so the
/// attention takes the fused Q/K/V launcher.
pub(crate) fn tiny_longrope_model_with(quantized: bool) -> Phi3Model {
    let mut args = args_with(serde_json::json!({
        "original_max_position_embeddings": 3,
        "max_position_embeddings": 16,
        "rope_scaling": {
            "type": "longrope",
            "short_factor": [1.0, 1.0, 1.0, 1.0],
            "long_factor": [2.0, 4.0, 8.0, 16.0],
            "short_mscale": 1.0,
            "long_mscale": 1.25
        }
    }));
    let mut weights = WeightMap::new();
    let mut phase = 1usize;
    let mut filled = |shape: &[i32]| {
        phase += 5;
        let n: i32 = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| ((i as usize + phase) as f32).sin() * 0.2)
            .collect();
        mlxcel_core::from_slice_f32(&data, shape)
    };
    let ones = |shape: &[i32]| {
        let n: i32 = shape.iter().product();
        mlxcel_core::from_slice_f32(&vec![1.0; n as usize], shape)
    };
    weights.insert("model.embed_tokens.weight".into(), filled(&[32, 32]));
    weights.insert("model.norm.weight".into(), ones(&[32]));
    weights.insert("lm_head.weight".into(), filled(&[32, 32]));
    weights.insert(
        "model.layers.0.self_attn.qkv_proj.weight".into(),
        filled(&[64, 32]),
    );
    weights.insert(
        "model.layers.0.self_attn.o_proj.weight".into(),
        filled(&[32, 32]),
    );
    weights.insert(
        "model.layers.0.mlp.gate_up_proj.weight".into(),
        filled(&[128, 32]),
    );
    weights.insert(
        "model.layers.0.mlp.down_proj.weight".into(),
        filled(&[32, 64]),
    );
    weights.insert("model.layers.0.input_layernorm.weight".into(), ones(&[32]));
    weights.insert(
        "model.layers.0.post_attention_layernorm.weight".into(),
        ones(&[32]),
    );
    if quantized {
        args.quantization = Some(super::Quantization {
            group_size: 32,
            bits: 4,
        });
        quantize_projections(&mut weights, 32, 4);
    }
    Phi3Model::from_weights(&weights, &args).expect("tiny phi3 builds")
}

#[test]
fn longrope_native_batch_selects_short_and_long_tables_per_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_longrope_model();
    crate::models::batched_decode_harness::assert_batched_decode_matches_sequential(
        &model,
        &[&[1, 2], &[3, 4, 5, 6], &[7, 8, 9, 10, 11, 12]],
        &[13, 14, 15],
        1e-4,
    );
    crate::models::batched_decode_harness::assert_single_row_batch_is_single_sequence_forward(
        &model,
        &[1, 3, 5],
        7,
    );
    crate::models::batched_decode_harness::assert_empty_batch_returns_empty_logits(&model);
}

/// A `longrope` config whose short table is flat and whose long table is not,
/// with `original_max_position_embeddings = L` at the top level.
fn su_rope_with(original_max: usize, max_position: usize) -> SuRope {
    let args = args_with(serde_json::json!({
        "max_position_embeddings": max_position,
        "original_max_position_embeddings": original_max,
        "rope_scaling": {
            "type": "longrope",
            "short_factor": [1.0, 1.0, 1.0, 1.0],
            "long_factor": [2.0, 4.0, 8.0, 16.0]
        }
    }));
    SuRope::from_args(&args).expect("a longrope block builds both tables")
}

/// Whether the pass at `(offset, seq_len)` selects the long table.
fn picks_long(su: &SuRope, offset: i32, seq_len: i32) -> bool {
    std::ptr::eq(su.table_for(offset, seq_len), &su.long)
}

/// Relative RMS difference between two arrays of the same shape.
fn relative_rms(actual: &mlxcel_core::MlxArray, expected: &mlxcel_core::MlxArray) -> f32 {
    let actual = to_vec(actual);
    let expected = to_vec(expected);
    assert_eq!(actual.len(), expected.len(), "shapes must match to compare");
    let error: f32 = actual
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let magnitude: f32 = expected.iter().map(|b| b * b).sum();
    (error / magnitude.max(f32::MIN_POSITIVE)).sqrt()
}

#[test]
fn su_rope_builds_short_and_long_tables() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let su = su_rope_with(16, 128);

    // `freq_i = rope_theta ^ (2i / rope_dims)` before either factor list.
    let unscaled: Vec<f32> = (0..4)
        .map(|i| 10000f64.powf((2 * i) as f64 / 8.0) as f32)
        .collect();

    let short = to_vec(&su.short.freqs);
    let long = to_vec(&su.long.freqs);
    assert_eq!(short.len(), 4, "one entry per rotated pair");
    assert_eq!(long.len(), 4);

    for (i, want) in unscaled.iter().enumerate() {
        assert!(
            (short[i] - want).abs() <= want * 1e-5,
            "short[{i}] = {} but a flat short_factor leaves the base frequency {want}",
            short[i]
        );
    }
    for (i, factor) in [2.0f32, 4.0, 8.0, 16.0].iter().enumerate() {
        let want = unscaled[i] * factor;
        assert!(
            (long[i] - want).abs() <= want * 1e-5,
            "long[{i}] = {} but long_factor[{i}] scales the base frequency to {want}",
            long[i]
        );
    }
}

#[test]
fn su_table_switches_at_original_max() {
    let su = su_rope_with(16, 128);

    // A prefill that ends exactly at L still fits the trained context.
    assert!(!picks_long(&su, 0, 16));
    assert!(picks_long(&su, 0, 17));
    // Decode flips one step after the last trained position.
    assert!(!picks_long(&su, 15, 1));
    assert!(picks_long(&su, 16, 1));
}

#[test]
fn a_chunked_prefill_pins_one_table_for_the_whole_prompt() {
    // The shipped Phi-3.5-mini geometry, at the CLI's default prefill chunk.
    const CHUNK: i32 = mlxcel_core::generate::DEFAULT_PREFILL_CHUNK as i32;
    let su = su_rope_with(4096, 131072);

    // Without an announcement the chunk geometry alone splits one prompt across
    // both tables: chunks 1 and 2 of a 5136-token prompt end at 2048 and 4096,
    // inside the trained context, and only chunk 3 crosses it. That mixes keys
    // rotated with two tables into one KV cache, which is the defect the
    // announcement exists to prevent.
    assert!(!picks_long(&su, 0, CHUNK));
    assert!(!picks_long(&su, CHUNK, CHUNK));
    assert!(picks_long(&su, 2 * CHUNK, 1040));

    for (prompt_len, expect_long) in [(5136, true), (3000, false)] {
        let _span = mlxcel_core::prefill_span::announce(prompt_len);
        let mut offset = 0;
        while offset < prompt_len {
            let chunk_len = CHUNK.min(prompt_len - offset);
            assert_eq!(
                picks_long(&su, offset, chunk_len),
                expect_long,
                "prompt of {prompt_len}: the chunk at offset {offset} must use the same table as every other chunk"
            );
            offset += chunk_len;
        }
    }
}

/// A tail that starts at an unaligned position can be padded past the trained
/// context while the prompt still fits in it. The pads are trimmed after the
/// forward, so they must not move the tail to the long table.
#[test]
fn tile_padding_does_not_count_toward_the_table_choice() {
    let su = su_rope_with(4096, 131072);
    let prompt_len = 4090;
    let _span = mlxcel_core::prefill_span::announce(prompt_len);
    assert!(!picks_long(&su, 0, 100), "the head up to the split");
    // 3990 real tokens from position 100, padded to 4000.
    let _padding = mlxcel_core::prefill_span::announce_padding(10);
    assert!(!picks_long(&su, 100, 4000), "the padded tail");
    // Seven more real tokens are past the trained context.
    let _span = mlxcel_core::prefill_span::announce(prompt_len + 7);
    let _padding = mlxcel_core::prefill_span::announce_padding(3);
    assert!(picks_long(&su, 100, 4000));
}

#[test]
fn a_server_prefill_pins_one_table_across_the_boundary_segment_and_every_chunk() {
    // The shape the server actually runs, and the one that regressed after the
    // first fix for #1358 covered only the two chunked-prefill functions. With
    // the prompt cache on, one 5136-token prompt reaches the model as a
    // history-boundary segment (`prompt_tokens[0..boundary]`, forwarded by
    // `capture_history_boundary_snapshot`) followed by chunks of
    // `--prefill-chunk-size`, which was 512 when this was written (2048 since ADR
    // 0007; 512 is kept here as a fixed fixture). Both the segment and the
    // early chunks end below the trained context, so without the announcement
    // they take the short table while the tail takes the long one, and the
    // greedy output degenerates into repetition.
    const SERVER_CHUNK: i32 = 512;
    let su = su_rope_with(4096, 131072);
    let prompt_len = 5136;
    let boundary = 3000;

    // The un-announced geometry really does split this prompt, so the
    // assertions below are not vacuous.
    assert!(!picks_long(&su, 0, boundary));
    assert!(!picks_long(&su, boundary, SERVER_CHUNK));
    assert!(picks_long(&su, 5120, 16));

    let _span = mlxcel_core::prefill_span::announce(prompt_len);
    assert!(
        picks_long(&su, 0, boundary),
        "the history-boundary segment must resolve the prompt's table, not its own"
    );
    let mut offset = boundary;
    while offset < prompt_len {
        let chunk_len = SERVER_CHUNK.min(prompt_len - offset);
        assert!(
            picks_long(&su, offset, chunk_len),
            "the 512-token chunk at offset {offset} must use the same table as the boundary segment"
        );
        offset += chunk_len;
    }
}

/// `(long table, start position, rows)` of every call
/// [`SuRope::qkv_per_table`] makes for one pass.
fn table_calls(su: &SuRope, offset: i32, seq_len: i32) -> Vec<(bool, i32, i32)> {
    let calls = std::cell::RefCell::new(Vec::new());
    let x = mlxcel_core::from_slice_f32(&vec![0.0; seq_len as usize], &[1, seq_len, 1]);
    let (q, _, _) = su.qkv_per_table(&x, offset, |x, table, start| {
        let rows = mlxcel_core::array_shape(x)[1];
        calls
            .borrow_mut()
            .push((std::ptr::eq(table, &su.long), start, rows));
        let part = || mlxcel_core::reshape(x, &[1, 1, rows, 1]);
        (part(), part(), part())
    });
    assert_eq!(mlxcel_core::array_shape(&q), vec![1, 1, seq_len, 1]);
    calls.into_inner()
}

#[test]
fn only_a_verify_block_across_the_threshold_is_split() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let su = su_rope_with(16, 128);

    // Outside the speculative scope one pass is one table.
    assert_eq!(table_calls(&su, 12, 8), [(true, 12, 8)]);

    let _speculative = mlxcel_core::cache::DecodeLookaheadAppendScope::enter();
    assert_eq!(
        table_calls(&su, 12, 8),
        [(false, 12, 4), (true, 16, 4)],
        "each row takes the table its decode step picks"
    );
    assert_eq!(table_calls(&su, 15, 2), [(false, 15, 1), (true, 16, 1)]);
    // Ends exactly at the threshold, starts there, or is a single step.
    assert_eq!(table_calls(&su, 8, 8), [(false, 8, 8)]);
    assert_eq!(table_calls(&su, 16, 8), [(true, 16, 8)]);
    assert_eq!(table_calls(&su, 15, 1), [(false, 15, 1)]);

    // An announced prompt keeps its table even in the scope.
    let _span = mlxcel_core::prefill_span::announce(20);
    assert_eq!(table_calls(&su, 12, 8), [(true, 12, 8)]);
}

#[test]
fn the_cache_regime_agrees_with_the_table_the_same_length_selects() {
    // `SuRope::regime` is what the server prompt cache stores in its bucket
    // identity, and `table_for` is what the attention layers rotate with. If the
    // two ever disagreed, the cache would hand a prefix to a request that reads
    // it under the other table, which is the #1358 failure it exists to prevent.
    let su = su_rope_with(4096, 131072);
    for total in [1, 2, 1078, 4095, 4096, 4097, 5136, 131072] {
        let selects_long = picks_long(&su, 0, total as i32);
        assert_eq!(
            su.regime(total) == 1,
            selects_long,
            "regime and table selection disagree at a {total}-token prompt"
        );
    }
    // Concretely, the two lengths the server gate uses.
    assert_eq!(su.regime(1078), 0);
    assert_eq!(su.regime(5136), 1);
}

#[test]
fn mscale_override_wins_over_the_default_scale() {
    let args = args_with(serde_json::json!({
        "max_position_embeddings": 128,
        "original_max_position_embeddings": 16,
        "rope_scaling": {
            "type": "longrope",
            "short_factor": [1.0, 1.0, 1.0, 1.0],
            "long_factor": [2.0, 4.0, 8.0, 16.0],
            "short_mscale": 1.5
        }
    }));
    let su = SuRope::from_args(&args).expect("a longrope block builds both tables");

    // M / L = 8, so the default is sqrt(1 + ln(8) / ln(16)).
    let default_scale = (1.0f64 + 8.0f64.ln() / 16.0f64.ln()).sqrt() as f32;
    assert!(
        (su.short.scale - 1.5).abs() < 1e-6,
        "short_mscale overrides"
    );
    assert!(
        (su.long.scale - default_scale).abs() < 1e-6,
        "an absent long_mscale leaves the default {default_scale}, got {}",
        su.long.scale
    );
}

#[test]
fn a_scale_of_one_allocates_no_scale_array() {
    // M == L, so the default scale is exactly 1.0 and the graph path can skip
    // the rotary-prefix multiply entirely.
    let su = su_rope_with(4096, 4096);
    assert!((su.short.scale - 1.0).abs() < 1e-6);
    assert!(su.short.scale_arr.is_none());
    assert!(su.long.scale_arr.is_none());
}

#[test]
fn top_level_original_max_position_embeddings_is_honored() {
    // What `models/phi-3.5-mini-4bit/config.json` actually ships: the key is at
    // the top level and the `rope_scaling` block does not carry it.
    let args = args_with(serde_json::json!({
        "max_position_embeddings": 131072,
        "original_max_position_embeddings": 8192,
        "rope_scaling": {
            "type": "longrope",
            "short_factor": [1.0, 1.0, 1.0, 1.0],
            "long_factor": [2.0, 4.0, 8.0, 16.0]
        }
    }));
    assert_eq!(args.original_max_position_embeddings(), 8192);

    // The block wins when it carries the key too.
    let both = args_with(serde_json::json!({
        "max_position_embeddings": 131072,
        "original_max_position_embeddings": 8192,
        "rope_scaling": {
            "type": "longrope",
            "original_max_position_embeddings": 2048,
            "short_factor": [1.0, 1.0, 1.0, 1.0],
            "long_factor": [2.0, 4.0, 8.0, 16.0]
        }
    }));
    assert_eq!(both.original_max_position_embeddings(), 2048);

    // Neither spelling present falls back to the trained Phi-3 context.
    assert_eq!(test_args().original_max_position_embeddings(), 4096);
}

#[test]
fn a_config_without_rope_scaling_builds_no_su_tables() {
    // `models/phi-3-mini-4bit/config.json` has no `rope_scaling` at all, so it
    // must keep taking the plain RoPE path.
    let args = args_with(serde_json::json!({ "max_position_embeddings": 4096 }));
    assert!(SuRope::from_args(&args).is_none());

    // A block naming another scheme is not a LongRoPE block either.
    let linear = args_with(serde_json::json!({
        "rope_scaling": { "type": "linear", "factor": 4.0 }
    }));
    assert!(SuRope::from_args(&linear).is_none());

    // A `longrope` block whose factor list is too short for `rope_dims / 2`
    // cannot build a table and must not build a half-filled one.
    let truncated = args_with(serde_json::json!({
        "rope_scaling": { "type": "longrope", "long_factor": [1.0, 2.0] }
    }));
    assert!(SuRope::from_args(&truncated).is_none());
}

#[test]
fn a_long_factor_only_config_uses_it_for_both_tables() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Nothing in the tree ships this, but a block that omits `short_factor`
    // must keep behaving the way it did before the short table existed.
    let args = args_with(serde_json::json!({
        "max_position_embeddings": 128,
        "original_max_position_embeddings": 16,
        "rope_scaling": {
            "type": "longrope",
            "long_factor": [2.0, 4.0, 8.0, 16.0]
        }
    }));
    let su = SuRope::from_args(&args).expect("long_factor alone still builds tables");
    assert_eq!(to_vec(&su.short.freqs), to_vec(&su.long.freqs));
}

/// Replace every projection plane of a tiny model with its affine triple; the
/// embedding and the norms stay float.
pub(crate) fn quantize_projections(weights: &mut WeightMap, group_size: i32, bits: i32) {
    let planes: Vec<String> = weights
        .keys()
        .filter(|key| key.ends_with(".weight"))
        .filter(|key| !key.contains("norm") && !key.contains("embed_tokens"))
        .cloned()
        .collect();
    for key in planes {
        let dense = weights.remove(&key).expect("listed above");
        let base = key.trim_end_matches(".weight");
        weights.insert(
            format!("{base}.scales"),
            mlxcel_core::quantize_weights_scales(&dense, group_size, bits),
        );
        weights.insert(
            format!("{base}.biases"),
            mlxcel_core::quantize_weights_biases(&dense, group_size, bits),
        );
        weights.insert(
            key,
            mlxcel_core::quantize_weights_w(&dense, group_size, bits),
        );
    }
}

/// Insert a quantized `{name}.weight` / `.scales` / `.biases` triple built from
/// a deterministic dense matrix.
fn insert_quantized_linear(
    weights: &mut WeightMap,
    name: &str,
    out_dim: i32,
    in_dim: i32,
    group_size: i32,
    bits: i32,
) {
    let count = (out_dim * in_dim) as usize;
    let dense: Vec<f32> = (0..count)
        .map(|i| ((i % 23) as f32 - 11.0) / 32.0)
        .collect();
    let dense = mlxcel_core::from_slice_f32(&dense, &[out_dim, in_dim]);
    weights.insert(
        format!("{name}.weight"),
        mlxcel_core::quantize_weights_w(&dense, group_size, bits),
    );
    weights.insert(
        format!("{name}.scales"),
        mlxcel_core::quantize_weights_scales(&dense, group_size, bits),
    );
    weights.insert(
        format!("{name}.biases"),
        mlxcel_core::quantize_weights_biases(&dense, group_size, bits),
    );
}

#[test]
fn fused_and_graph_su_paths_agree_per_table() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Partial rotary (rope_dims 6 of head_dim 8) so the rotary-prefix slicing
    // is exercised rather than degenerating to the whole head.
    let args = args_with(serde_json::json!({
        "partial_rotary_factor": 0.75,
        "max_position_embeddings": 128,
        "original_max_position_embeddings": 16,
        "quantization": { "group_size": 32, "bits": 4 },
        "rope_scaling": {
            "type": "longrope",
            "short_factor": [1.0, 1.0, 1.0],
            "long_factor": [2.0, 8.0, 32.0],
            "short_mscale": 1.25,
            "long_mscale": 1.75
        }
    }));
    assert_eq!(args.rope_dims(), 6);

    let hidden = args.hidden_size as i32;
    let qkv_out =
        (args.num_attention_heads + 2 * args.num_kv_heads()) as i32 * args.head_dim() as i32;
    let mut weights = WeightMap::new();
    insert_quantized_linear(&mut weights, "attn.qkv_proj", qkv_out, hidden, 32, 4);
    insert_quantized_linear(&mut weights, "attn.o_proj", hidden, hidden, 32, 4);

    let attn = Phi3Attention::from_weights(&weights, &args, "attn").expect("attention loads");
    let su = attn.su_rope.as_ref().expect("longrope tables built");

    let seq_len = 3;
    let x: Vec<f32> = (0..(seq_len * hidden) as usize)
        .map(|i| ((i % 13) as f32 - 6.0) / 16.0)
        .collect();
    let x = mlxcel_core::from_slice_f32(&x, &[1, seq_len, hidden]);

    let mut fused_q_per_table: Vec<mlxcel_core::UniquePtr<mlxcel_core::MlxArray>> = Vec::new();
    for (label, table) in [("short", &su.short), ("long", &su.long)] {
        let table: &SuRopeTable = table;
        let (fused_q, fused_k, fused_v) = attn
            .qkv_proj
            .forward_fused_qkv_split_su_scaled_rope(
                &x,
                attn.num_heads,
                attn.num_kv_heads,
                attn.head_dim,
                attn.rope_dims,
                &table.freqs,
                table.scale,
                0,
            )
            .expect("a quantized fused QKV weight takes the fused path");
        let (graph_q, graph_k, graph_v) =
            attn.prepare_qkv_with_rope(&x, 1, seq_len, 0, Some(table));

        for (name, fused, graph) in [
            ("q", &fused_q, &graph_q),
            ("k", &fused_k, &graph_k),
            ("v", &fused_v, &graph_v),
        ] {
            let rms = relative_rms(fused, graph);
            assert!(
                rms < 1e-3,
                "{label} table: fused and graph {name} differ by relative RMS {rms}"
            );
        }
        fused_q_per_table.push(fused_q);
    }

    // Guard against a vacuous comparison: the two tables must actually rotate
    // differently, or agreeing on both proves nothing.
    let across_tables = relative_rms(&fused_q_per_table[0], &fused_q_per_table[1]);
    assert!(
        across_tables > 1e-2,
        "the short and long tables produced nearly identical Q (relative RMS {across_tables}), so the per-table check is vacuous"
    );
}
