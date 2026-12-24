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

//! Regression test for the bound on declared quantization params that
//! `deepseek_v2::load_switch_linear` applies before it stores them on a
//! quantized expert plane (issue #958).

use super::load_switch_linear;
use crate::models::switch_layers::{HOSTILE_QUANT_PARAMS, insert_stacked_quantized_expert_plane};
use mlxcel_core::weights::WeightMap;

/// Honest 4-bit expert geometry: `packed_in * 32 == bits * num_groups *
/// group_size` (8 * 32 == 4 * 1 * 64), so the positive control below is a plane
/// MLX can actually describe.
const EXPERTS: i32 = 3;
const OUT: i32 = 4;
const PACKED_IN: i32 = 8;
const NUM_GROUPS: i32 = 1;
const GROUP_SIZE: i32 = 64;
const BITS: i32 = 4;

/// This loader builds its keys as `{prefix}.{weight_name}.weight`, so the
/// fixture is inserted under the joined path.
const PREFIX: &str = "model.layers.0.mlp.switch_mlp";
const WEIGHT_NAME: &str = "gate_proj";

/// The pair this loader stores is handed straight to `gather_qmm`, which
/// crosses the cxx bridge as `UniquePtr<MlxArray>` rather than `Result`. A C++
/// throw there is an uncatchable `std::terminate`,
/// so losing the bound turns a rejected load into an uncatchable abort at the
/// first routed forward pass in production. This test asserts on the load
/// result rather than running a forward pass, so a regression fails cleanly
/// here instead of aborting the test binary.
#[test]
fn deepseek_v2_switch_linear_rejects_quantization_params_that_would_abort_gather_qmm() {
    let plane_prefix = format!("{PREFIX}.{WEIGHT_NAME}");
    let mut weights = WeightMap::new();
    insert_stacked_quantized_expert_plane(
        &mut weights,
        &plane_prefix,
        EXPERTS,
        OUT,
        PACKED_IN,
        NUM_GROUPS,
    );

    // Positive control first, so a guard that rejected every quantized plane
    // could not pass this test.
    let experts = EXPERTS as usize;
    match load_switch_linear(&weights, experts, PREFIX, WEIGHT_NAME, GROUP_SIZE, BITS) {
        Ok(_) => {}
        Err(e) => panic!("honest 4-bit expert plane must load: {e}"),
    }

    for (group_size, bits, field) in HOSTILE_QUANT_PARAMS {
        let result = load_switch_linear(&weights, experts, PREFIX, WEIGHT_NAME, group_size, bits);
        let err = match result {
            Ok(_) => panic!(
                "(group_size {group_size}, bits {bits}) must be refused at load, \
                 not stored for gather_qmm"
            ),
            Err(e) => e,
        };
        assert!(
            err.contains(field),
            "(group_size {group_size}, bits {bits}) must be blamed on {field}, got: {err}"
        );
        assert!(
            err.contains(&plane_prefix),
            "the load error must name the offending tensor {plane_prefix}, got: {err}"
        );
    }

    // A bf16 expert plane carries no packing and no `.scales`, so the declared
    // pair is inert on the `gather_mm` path and must not gate the load.
    let mut dense = WeightMap::new();
    let n = (EXPERTS * OUT * PACKED_IN) as usize;
    dense.insert(
        format!("{plane_prefix}.weight"),
        mlxcel_core::from_slice_f32(&vec![0.0f32; n], &[EXPERTS, OUT, PACKED_IN]),
    );
    match load_switch_linear(&dense, experts, PREFIX, WEIGHT_NAME, 0, 0) {
        Ok(_) => {}
        Err(e) => panic!("a non-quantized expert plane must load with an unset pair: {e}"),
    }
}

// Absorbed MLA decode wiring (issue #907).
//
// The parity gate the issue asks for is that `MLXCEL_MLA_ABSORBED=1` changes
// the cache layout and the decode graph but not the numbers. Proving that on a
// real DeepSeek checkpoint is not possible here (no MLA checkpoint fits the
// development host), so this drives the family's own `MLAAttention::forward`
// on synthetic weights: same weights, same inputs, one attention with the fold
// and one without, compared through the full block including `o_proj`.
//
// The flag itself cannot be toggled inside one process (`absorbed_enabled` is a
// `OnceLock`), so the test sets the folded field directly. Both states are
// what the loader produces (absorbed by default, decompressed under
// `MLXCEL_MLA_ABSORBED=0` or off Metal), and they are reachable because this test module
// is compiled inside `deepseek_v2`.

use super::{KVCache, MLAAttention, ModelArgs, load_mla_attention};

#[path = "deepseek_v2_latent_option_tests.rs"]
mod latent_option;
use mlxcel_core::mla::{MlaAbsorbedProjections, MlaGeometry};
use mlxcel_core::{MlxArray, UniquePtr};
use mlxcel_model_spec::moe_router::{ExpertSelection, TopKWeights};

const HIDDEN: usize = 64;
const ATTN_PREFIX: &str = "model.layers.0.self_attn";

fn mla_test_args() -> ModelArgs {
    // Small but with every head dimension distinct, so a swapped operand cannot
    // pass by coincidence.
    serde_json::from_str(
        r#"{
            "model_type": "deepseek_v2",
            "hidden_size": 64,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "kv_lora_rank": 32,
            "qk_nope_head_dim": 16,
            "qk_rope_head_dim": 8,
            "v_head_dim": 12,
            "rope_theta": 10000.0
        }"#,
    )
    .expect("mla test args")
}

fn xorshift(state: &mut u64, n: usize, amplitude: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            let unit = ((*state >> 40) as f32) / (1u32 << 24) as f32;
            (unit * 2.0 - 1.0) * amplitude
        })
        .collect()
}

fn mla_test_weights(args: &ModelArgs, seed: u64) -> WeightMap {
    let mut state = seed | 1;
    let mut weights = WeightMap::new();
    let h = args.num_attention_heads as i32;
    let q_head_dim = args.q_head_dim() as i32;
    let hidden = HIDDEN as i32;
    let mut put = |name: &str, shape: &[i32], amplitude: f32| {
        let n: usize = shape.iter().map(|d| *d as usize).product();
        weights.insert(
            format!("{ATTN_PREFIX}.{name}"),
            mlxcel_core::from_slice_f32(&xorshift(&mut state, n, amplitude), shape),
        );
    };
    put("q_proj.weight", &[h * q_head_dim, hidden], 0.2);
    put(
        "kv_a_proj_with_mqa.weight",
        &[(args.kv_lora_rank + args.qk_rope_head_dim) as i32, hidden],
        0.2,
    );
    put("kv_a_layernorm.weight", &[args.kv_lora_rank as i32], 1.0);
    put(
        "kv_b_proj.weight",
        &[
            h * (args.qk_nope_head_dim + args.v_head_dim) as i32,
            args.kv_lora_rank as i32,
        ],
        0.2,
    );
    put("o_proj.weight", &[hidden, h * args.v_head_dim as i32], 0.2);
    weights
}

fn to_vec_f32(a: &MlxArray) -> Vec<f32> {
    let f = mlxcel_core::astype(a, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&f);
    mlxcel_core::array_to_raw_bytes(&f)
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

/// Prefill `prompt` tokens then decode `steps` single tokens, returning every
/// step's block output so a divergence at any step is caught, not just the last.
fn run_block(attn: &MLAAttention, hidden_states: &[UniquePtr<MlxArray>]) -> Vec<Vec<f32>> {
    let mut cache = KVCache::new();
    hidden_states
        .iter()
        .map(|x| to_vec_f32(&attn.forward(x, None, &mut cache)))
        .collect()
}

fn assert_ragged_batched_attention_matches_rows(attn: &MLAAttention) {
    let mut state = 0x2560u64;
    let histories: Vec<_> = [1usize, 3, 5]
        .into_iter()
        .map(|len| {
            mlxcel_core::from_slice_f32(
                &xorshift(&mut state, len * HIDDEN, 0.35),
                &[1, len as i32, HIDDEN as i32],
            )
        })
        .collect();
    let next: Vec<_> = (0..3)
        .map(|_| {
            mlxcel_core::from_slice_f32(&xorshift(&mut state, HIDDEN, 0.35), &[1, 1, HIDDEN as i32])
        })
        .collect();
    let mut expected_caches = [KVCache::new(), KVCache::new(), KVCache::new()];
    let mut actual_caches = [KVCache::new(), KVCache::new(), KVCache::new()];
    for row in 0..3 {
        let expected = attn.forward(&histories[row], None, &mut expected_caches[row]);
        let actual = attn.forward(&histories[row], None, &mut actual_caches[row]);
        mlxcel_core::eval(&expected);
        mlxcel_core::eval(&actual);
    }
    for cache in [&mut expected_caches[2], &mut actual_caches[2]] {
        assert_eq!(cache.trim_front(2), 2);
        assert_eq!(cache.live_len(), 3);
    }

    let expected_rows: Vec<_> = (0..3)
        .map(|row| attn.forward(&next[row], None, &mut expected_caches[row]))
        .collect();
    let expected_refs: Vec<&MlxArray> = expected_rows
        .iter()
        .filter_map(|row| row.as_ref())
        .collect();
    let expected = mlxcel_core::concatenate_many(&expected_refs, 0);
    let next_refs: Vec<&MlxArray> = next.iter().filter_map(|row| row.as_ref()).collect();
    let next_batch = mlxcel_core::concatenate_many(&next_refs, 0);
    let actual = {
        let mut rows: Vec<&mut KVCache> = actual_caches.iter_mut().collect();
        attn.forward_batched_decode(&next_batch, &mut rows)
    };
    mlxcel_core::eval(&actual);
    assert!(
        mlxcel_core::item_bool(&mlxcel_core::allclose(&actual, &expected, 1e-4, 1e-4)),
        "ragged batched MLA attention must match independent rows"
    );
}

#[test]
fn expanded_and_absorbed_mla_batched_decode_match_ragged_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let args = mla_test_args();
    let weights = mla_test_weights(&args, 0x2560);
    // The expanded (decompressed) arm: clear the fold the default loads (#3131).
    let mut baseline = load_mla_attention(&weights, &args, ATTN_PREFIX).expect("load baseline");
    baseline.absorbed = None;
    assert_ragged_batched_attention_matches_rows(&baseline);

    let geometry = MlaGeometry {
        num_heads: args.num_attention_heads,
        kv_lora_rank: args.kv_lora_rank,
        qk_nope_head_dim: args.qk_nope_head_dim,
        qk_rope_head_dim: args.qk_rope_head_dim,
        v_head_dim: args.v_head_dim,
    };
    let mut absorbed = load_mla_attention(&weights, &args, ATTN_PREFIX).expect("load absorbed");
    absorbed.absorbed =
        Some(MlaAbsorbedProjections::from_kv_b_proj(&absorbed.kv_b_proj, geometry).expect("fold"));
    assert_ragged_batched_attention_matches_rows(&absorbed);
}

#[test]
fn absorbed_decode_preserves_each_row_layout_in_a_mixed_storage_batch() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let args = mla_test_args();
    let weights = mla_test_weights(&args, 0x2562);
    let geometry = MlaGeometry {
        num_heads: args.num_attention_heads,
        kv_lora_rank: args.kv_lora_rank,
        qk_nope_head_dim: args.qk_nope_head_dim,
        qk_rope_head_dim: args.qk_rope_head_dim,
        v_head_dim: args.v_head_dim,
    };
    let mut attn = load_mla_attention(&weights, &args, ATTN_PREFIX).expect("load absorbed");
    attn.absorbed =
        Some(MlaAbsorbedProjections::from_kv_b_proj(&attn.kv_b_proj, geometry).expect("fold"));

    let mut state = 0xAB12u64;
    let dense_history = mlxcel_core::from_slice_f32(
        &xorshift(&mut state, 2 * HIDDEN, 0.25),
        &[1, 2, HIDDEN as i32],
    );
    let int8_history = mlxcel_core::from_slice_f32(
        &xorshift(&mut state, 4 * HIDDEN, 0.25),
        &[1, 4, HIDDEN as i32],
    );
    let dense_b_history = mlxcel_core::from_slice_f32(
        &xorshift(&mut state, 3 * HIDDEN, 0.25),
        &[1, 3, HIDDEN as i32],
    );
    let dense_a_next =
        mlxcel_core::from_slice_f32(&xorshift(&mut state, HIDDEN, 0.25), &[1, 1, HIDDEN as i32]);
    let int8_next =
        mlxcel_core::from_slice_f32(&xorshift(&mut state, HIDDEN, 0.25), &[1, 1, HIDDEN as i32]);
    let dense_b_next =
        mlxcel_core::from_slice_f32(&xorshift(&mut state, HIDDEN, 0.25), &[1, 1, HIDDEN as i32]);
    let new_int8 =
        || mlxcel_core::layers::KVCache::new_with_mode(mlxcel_core::cache::KVCacheMode::Int8);
    let mut want_dense_a = KVCache::new();
    let mut want_int8 = new_int8();
    let mut want_dense_b = KVCache::new();
    let mut got_dense_a = KVCache::new();
    let mut got_int8 = new_int8();
    let mut got_dense_b = KVCache::new();
    for cache in [&mut want_dense_a, &mut got_dense_a] {
        let out = attn.forward(&dense_history, None, cache);
        mlxcel_core::eval(&out);
    }
    for cache in [&mut want_int8, &mut got_int8] {
        let out = attn.forward(&int8_history, None, cache);
        mlxcel_core::eval(&out);
    }
    for cache in [&mut want_dense_b, &mut got_dense_b] {
        let out = attn.forward(&dense_b_history, None, cache);
        mlxcel_core::eval(&out);
    }
    let want_dense_a_out = attn.forward(&dense_a_next, None, &mut want_dense_a);
    let want_int8_out = attn.forward(&int8_next, None, &mut want_int8);
    let want_dense_b_out = attn.forward(&dense_b_next, None, &mut want_dense_b);
    let want = mlxcel_core::concatenate_many(
        &[
            want_dense_a_out.as_ref().unwrap(),
            want_int8_out.as_ref().unwrap(),
            want_dense_b_out.as_ref().unwrap(),
        ],
        0,
    );
    let next = mlxcel_core::concatenate_many(
        &[
            dense_a_next.as_ref().unwrap(),
            int8_next.as_ref().unwrap(),
            dense_b_next.as_ref().unwrap(),
        ],
        0,
    );
    let got = {
        // Keep the expanded row between two absorbed rows so this exercises
        // grouping, batched folded projections, and original-order assembly.
        let mut caches = [&mut got_dense_a, &mut got_int8, &mut got_dense_b];
        attn.forward_batched_decode(&next, &mut caches)
    };
    mlxcel_core::eval(&got);
    assert!(
        mlxcel_core::item_bool(&mlxcel_core::allclose(&got, &want, 1e-3, 1e-3)),
        "mixed latent/expanded cache rows must match their independent paths"
    );
}

/// An int8 cache on a latent whose rank is whole affine groups stores the
/// latent quantized (issue #3155): the cold prefill dequantizes the window it
/// just stored, a decode step attends on the packed rows, and a batched decode
/// step that puts such a row between two fp16-latent rows returns what each
/// row's own forward returns.
#[test]
fn int8_cache_stores_a_quantized_latent_and_decodes_like_its_own_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let mut args = mla_test_args();
    args.kv_lora_rank = 64;
    let weights = mla_test_weights(&args, 0x3155);
    let geometry = MlaGeometry {
        num_heads: args.num_attention_heads,
        kv_lora_rank: args.kv_lora_rank,
        qk_nope_head_dim: args.qk_nope_head_dim,
        qk_rope_head_dim: args.qk_rope_head_dim,
        v_head_dim: args.v_head_dim,
    };
    let mut attn = load_mla_attention(&weights, &args, ATTN_PREFIX).expect("load absorbed");
    attn.absorbed =
        Some(MlaAbsorbedProjections::from_kv_b_proj(&attn.kv_b_proj, geometry).expect("fold"));

    let mut state = 0x3155u64;
    let mut hidden = |tokens: usize| {
        mlxcel_core::from_slice_f32(
            &xorshift(&mut state, tokens * HIDDEN, 0.25),
            &[1, tokens as i32, HIDDEN as i32],
        )
    };
    let histories = [hidden(2), hidden(5), hidden(3)];
    let nexts = [hidden(1), hidden(1), hidden(1)];
    let int8 = mlxcel_core::cache::KVCacheMode::Int8;
    let new_caches = || {
        [
            KVCache::new(),
            mlxcel_core::layers::KVCache::new_with_mode(int8),
            KVCache::new(),
        ]
    };
    let mut want_caches = new_caches();
    let mut got_caches = new_caches();
    for caches in [&mut want_caches, &mut got_caches] {
        for (cache, history) in caches.iter_mut().zip(&histories) {
            let out = attn.forward(history, None, cache);
            mlxcel_core::eval(&out);
        }
    }
    for caches in [&want_caches, &got_caches] {
        assert!(!caches[0].holds_quantized_latent());
        assert!(caches[1].holds_quantized_latent());
        assert_eq!(caches[1].seq_len(), 5);
    }

    let want_rows: Vec<_> = want_caches
        .iter_mut()
        .zip(&nexts)
        .map(|(cache, next)| attn.forward(next, None, cache))
        .collect();
    let want_refs: Vec<&MlxArray> = want_rows.iter().filter_map(|row| row.as_ref()).collect();
    let want = mlxcel_core::concatenate_many(&want_refs, 0);
    let next_refs: Vec<&MlxArray> = nexts.iter().filter_map(|row| row.as_ref()).collect();
    let next = mlxcel_core::concatenate_many(&next_refs, 0);
    let got = {
        let [a, b, c] = &mut got_caches;
        let mut caches = [a, b, c];
        attn.forward_batched_decode(&next, &mut caches)
    };
    mlxcel_core::eval(&got);
    assert!(
        mlxcel_core::item_bool(&mlxcel_core::allclose(&got, &want, 1e-3, 1e-3)),
        "a quantized-latent row in a batch must match its own forward"
    );
    assert_eq!(got_caches[1].seq_len(), 6);

    // The quantized row stays close to the same history on an fp16 latent:
    // the difference is the 8-bit codec, not a different attention.
    let mut fp16 = KVCache::new();
    let out = attn.forward(&histories[1], None, &mut fp16);
    mlxcel_core::eval(&out);
    let fp16_out = attn.forward(&nexts[1], None, &mut fp16);
    let int8_out = want_rows[1].as_ref().unwrap();
    assert!(
        mlxcel_core::item_bool(&mlxcel_core::allclose(int8_out, &fp16_out, 5e-2, 5e-2)),
        "int8 latent decode drifted from the fp16 latent"
    );
}

/// A bf16 layer over an int8 latent keeps bf16 activations on the decompressed
/// multi-token step (#3177). The window dequantizes to FP16, and bf16 against
/// FP16 promotes to float32 in MLX, so without the cast back the step returned
/// float32 and carried it through `o_proj` into the residual stream.
#[test]
fn a_bf16_layer_keeps_bf16_over_an_int8_latent() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let bf16 = mlxcel_core::dtype::BFLOAT16;
    let mut args = mla_test_args();
    args.kv_lora_rank = 64;
    let geometry = MlaGeometry {
        num_heads: args.num_attention_heads,
        kv_lora_rank: args.kv_lora_rank,
        qk_nope_head_dim: args.qk_nope_head_dim,
        qk_rope_head_dim: args.qk_rope_head_dim,
        v_head_dim: args.v_head_dim,
    };
    let weights: WeightMap = mla_test_weights(&args, 0x3177)
        .into_iter()
        .map(|(name, value)| (name, mlxcel_core::astype(&value, bf16)))
        .collect();
    let mut attn = load_mla_attention(&weights, &args, ATTN_PREFIX).expect("load absorbed");
    attn.absorbed =
        Some(MlaAbsorbedProjections::from_kv_b_proj(&attn.kv_b_proj, geometry).expect("fold"));

    let mut state = 0x3177u64;
    let mut hidden = |tokens: usize| {
        mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(
                &xorshift(&mut state, tokens * HIDDEN, 0.25),
                &[1, tokens as i32, HIDDEN as i32],
            ),
            bf16,
        )
    };
    let mut cache =
        mlxcel_core::layers::KVCache::new_with_mode(mlxcel_core::cache::KVCacheMode::Int8);
    let (prefill, counts) = mlxcel_core::mla::stats::scoped(|| {
        let prefill = attn.forward(&hidden(5), None, &mut cache);
        mlxcel_core::eval(&prefill);
        prefill
    });
    assert!(cache.holds_quantized_latent());
    assert!(
        counts.get(mlxcel_core::mla::MlaDecodePath::Decompressed) >= 1,
        "the cold prefill must take the decompressed path"
    );
    assert_eq!(
        mlxcel_core::array_dtype(&prefill),
        bf16,
        "prefill output dtype"
    );
    // Behind the 5-token window the cost model absorbs a 2-token step, which
    // dequantizes the window inside `MlaLatentCache::attend_preprojected`.
    let (absorbed_step, counts) = mlxcel_core::mla::stats::scoped(|| {
        let absorbed_step = attn.forward(&hidden(2), None, &mut cache);
        mlxcel_core::eval(&absorbed_step);
        absorbed_step
    });
    assert!(
        counts.get(mlxcel_core::mla::MlaDecodePath::AbsorbedPrefill) >= 1,
        "the 2-token step must take the absorbed multi-token path"
    );
    assert_eq!(
        mlxcel_core::array_dtype(&absorbed_step),
        bf16,
        "absorbed multi-token step output dtype"
    );
    let decode = attn.forward(&hidden(1), None, &mut cache);
    assert_eq!(
        mlxcel_core::array_dtype(&decode),
        bf16,
        "decode output dtype"
    );
}

/// One dense MLA layer over a 16-token vocabulary.
fn tiny_harness_model() -> super::DeepSeekV2Model {
    let mut args = mla_test_args();
    args.vocab_size = 16;
    args.intermediate_size = 64;
    args.n_routed_experts = None;
    args.n_shared_experts = None;
    args.tie_word_embeddings = true;
    let mut weights = mla_test_weights(&args, 0x2561);
    let mut state = 0x2561u64;
    let mut put = |key: &str, shape: &[i32], amplitude: f32| {
        let n = shape.iter().product::<i32>() as usize;
        weights.insert(
            key.to_string(),
            mlxcel_core::from_slice_f32(&xorshift(&mut state, n, amplitude), shape),
        );
    };
    put("model.embed_tokens.weight", &[16, HIDDEN as i32], 0.1);
    put("model.norm.weight", &[HIDDEN as i32], 1.0);
    put(
        "model.layers.0.input_layernorm.weight",
        &[HIDDEN as i32],
        1.0,
    );
    put(
        "model.layers.0.post_attention_layernorm.weight",
        &[HIDDEN as i32],
        1.0,
    );
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        put(
            &format!("model.layers.0.mlp.{proj}.weight"),
            &[HIDDEN as i32, HIDDEN as i32],
            0.1,
        );
    }
    super::DeepSeekV2Model::from_weights(&weights, &args).expect("tiny model loads")
}

#[test]
fn deepseek_v2_batched_decode_harness_covers_ragged_single_and_empty() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let model = tiny_harness_model();
    crate::models::batched_decode_harness::assert_batched_decode_matches_sequential(
        &model,
        &[&[1], &[2, 3], &[4, 5, 6]],
        &[7, 8, 9],
        1e-4,
    );
    crate::models::batched_decode_harness::assert_single_row_batch_is_single_sequence_forward(
        &model,
        &[1, 2],
        3,
    );
    crate::models::batched_decode_harness::assert_empty_batch_returns_empty_logits(&model);
}

#[test]
fn absorbed_mla_attention_matches_the_decompressed_block_step_for_step() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = mla_test_args();
    let weights = mla_test_weights(&args, 0x907);
    let geometry = MlaGeometry {
        num_heads: args.num_attention_heads,
        kv_lora_rank: args.kv_lora_rank,
        qk_nope_head_dim: args.qk_nope_head_dim,
        qk_rope_head_dim: args.qk_rope_head_dim,
        v_head_dim: args.v_head_dim,
    };

    // The loader folds exactly when the process-wide mode absorbs: by default
    // where the fused kernel runs (issue #3131), always under an on spelling,
    // never under an off spelling. The baseline then drops the fold, which is
    // the state `=0` produces.
    let mut baseline = load_mla_attention(&weights, &args, ATTN_PREFIX).expect("load baseline");
    assert_eq!(
        baseline.absorbed.is_some(),
        mlxcel_core::mla::absorbed_enabled(),
        "the loader must fold exactly when mla::absorbed_enabled() holds"
    );
    baseline.absorbed = None;

    let mut absorbed = load_mla_attention(&weights, &args, ATTN_PREFIX).expect("load absorbed");
    absorbed.absorbed =
        Some(MlaAbsorbedProjections::from_kv_b_proj(&absorbed.kv_b_proj, geometry).expect("fold"));

    // A 6-token prefill followed by 4 decode steps, so the test covers the
    // cache-append boundary and the rope offsets, not just one isolated call.
    let mut state = 0xABCDu64;
    let mut inputs = Vec::new();
    inputs.push(mlxcel_core::from_slice_f32(
        &xorshift(&mut state, 6 * HIDDEN, 0.5),
        &[1, 6, HIDDEN as i32],
    ));
    for _ in 0..4 {
        inputs.push(mlxcel_core::from_slice_f32(
            &xorshift(&mut state, HIDDEN, 0.5),
            &[1, 1, HIDDEN as i32],
        ));
    }

    let want = run_block(&baseline, &inputs);
    let got = run_block(&absorbed, &inputs);
    assert_eq!(want.len(), got.len());

    for (step, (w, g)) in want.iter().zip(&got).enumerate() {
        let scale = w.iter().fold(0.0f32, |acc, v| acc.max(v.abs())).max(1e-6);
        let err = w
            .iter()
            .zip(g)
            .fold(0.0f32, |acc, (a, b)| acc.max((a - b).abs() / scale));
        // f32 fixtures, so the only difference is the accumulation order of the
        // two mathematically identical contractions.
        assert!(err < 1e-4, "step {step} drifted by {err}");
    }
}

#[test]
fn absorbed_attention_leaves_a_much_smaller_cache_behind() {
    // The point of the change, measured on the family's own cache rather than
    // asserted from the arithmetic in `mla::cache`.
    let args = mla_test_args();
    let weights = mla_test_weights(&args, 0x908);
    let geometry = MlaGeometry {
        num_heads: args.num_attention_heads,
        kv_lora_rank: args.kv_lora_rank,
        qk_nope_head_dim: args.qk_nope_head_dim,
        qk_rope_head_dim: args.qk_rope_head_dim,
        v_head_dim: args.v_head_dim,
    };
    // Absorbed is the loader's default on Metal (#3131); clear the fold to get the
    // decompressed layout `MLXCEL_MLA_ABSORBED=0` produces.
    let mut baseline = load_mla_attention(&weights, &args, ATTN_PREFIX).unwrap();
    baseline.absorbed = None;
    let mut absorbed = load_mla_attention(&weights, &args, ATTN_PREFIX).unwrap();
    absorbed.absorbed =
        Some(MlaAbsorbedProjections::from_kv_b_proj(&absorbed.kv_b_proj, geometry).unwrap());

    let x = mlxcel_core::from_slice_f32(&vec![0.1f32; 32 * HIDDEN], &[1, 32, HIDDEN as i32]);

    let mut base_cache = KVCache::new();
    let _ = baseline.forward(&x, None, &mut base_cache);
    base_cache.eval_state();

    let mut latent_cache = KVCache::new();
    let _ = absorbed.forward(&x, None, &mut latent_cache);
    latent_cache.eval_state();

    // 4 heads * (24 key + 12 value) = 144 elements vs 32 + 8 = 40.
    assert!(
        base_cache.nbytes() > latent_cache.nbytes() * 3,
        "decompressed cache {} bytes vs latent {} bytes; absorption did not take",
        base_cache.nbytes(),
        latent_cache.nbytes()
    );
}

#[test]
fn deepseek_v2_last_row_logits_match_the_full_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::last_row_logits_harness::assert_last_row_logits(
        tiny_harness_model,
        crate::models::last_row_logits_harness::TOKENS,
    );
}

/// A MoE block of four experts over a hidden width of 2, routed by `gate`
/// (`[4, 2]`, one row per expert).
fn four_expert_weights(prefix: &str, gate: &[f32; 8]) -> WeightMap {
    let (experts, hidden, inter) = (4, 2, 2);
    let mut weights = WeightMap::new();
    weights.insert(
        format!("{prefix}.gate.weight"),
        mlxcel_core::from_slice_f32(gate, &[experts, hidden]),
    );
    for (name, shape) in [
        ("gate_proj", [experts, inter, hidden]),
        ("up_proj", [experts, inter, hidden]),
        ("down_proj", [experts, hidden, inter]),
    ] {
        weights.insert(
            format!("{prefix}.switch_mlp.{name}.weight"),
            mlxcel_core::ones(&shape, mlxcel_core::dtype::FLOAT32),
        );
    }
    weights
}

/// The gate weights of the shipped `modeling_deepseek.py` (`MoEGate.forward`,
/// issue #4245): with `norm_topk_prob` the picks are divided by their sum and
/// `routed_scaling_factor` is not applied; without it, or with one expert per
/// token, they are scaled only. transformers and mlx-lm always scale.
#[test]
fn deepseek_v2_gate_renormalizes_or_scales_the_picks() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prefix = "model.layers.0.mlp";
    let (experts, hidden) = (4, 2);
    // Logits 2, 1, 0, -1 for the input `[1, 0]`.
    let weights = four_expert_weights(prefix, &[2., 0., 1., 0., 0., 0., -1., 0.]);
    let x = mlxcel_core::from_slice_f32(&[1., 0.], &[1, 1, hidden]);
    let total = 2f32.exp() + 1f32.exp() + 1.0 + (-1f32).exp();
    let (p0, p1) = (2f32.exp() / total, 1f32.exp() / total);

    for (norm_topk_prob, top_k, want) in [
        (true, 2, vec![p1 / (p0 + p1), p0 / (p0 + p1)]),
        (false, 2, vec![2.5 * p1, 2.5 * p0]),
        (true, 1, vec![2.5 * p0]),
    ] {
        let mut args = mla_test_args();
        args.n_routed_experts = Some(experts as usize);
        args.num_experts_per_tok = Some(top_k);
        args.routed_scaling_factor = 2.5;
        args.norm_topk_prob = norm_topk_prob;
        let block = super::load_moe_block(&weights, &args, prefix).expect("MoE block loads");
        let (_, scores) = block.gate.forward(&x);
        let mut got = to_vec_f32(&scores);
        got.sort_by(f32::total_cmp);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (g - w).abs() < 1e-5,
                "norm_topk_prob={norm_topk_prob} top_k={top_k}: {got:?} != {want:?}"
            );
        }
    }
}

/// `group_limited_greedy` routing of the shipped `modeling_deepseek.py`
/// (`MoEGate.forward` in DeepSeek-V2 and V2.5-1210, issue #4302): the groups
/// rank by their largest score, and the picks come from the kept groups. Each
/// row separates that rule from the plain top-k and from DeepSeek-V3's
/// top-two sum:
///
/// | logits | shipped | plain top-k | top-two sum |
/// |---|---|---|---|
/// | 2, -1, 1.7, 1.6 | 0, 1 | 0, 2 | 2, 3 |
/// | 1.6, 1.7, -1, 2 | 2, 3 | 1, 3 | 0, 1 |
#[test]
fn deepseek_v2_group_limited_greedy_picks_from_the_best_group() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prefix = "model.layers.0.mlp";
    let rows = [[2f32, -1., 1.7, 1.6], [1.6, 1.7, -1., 2.]];
    // The inputs `[1, 0]` and `[0, 1]` select the two logit rows.
    let mut gate = [0f32; 8];
    for expert in 0..4 {
        gate[2 * expert] = rows[0][expert];
        gate[2 * expert + 1] = rows[1][expert];
    }
    let weights = four_expert_weights(prefix, &gate);
    let load = |method: serde_json::Value, topk_group: usize| {
        let args: ModelArgs = serde_json::from_value(serde_json::json!({
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "routed_scaling_factor": 2.5,
            "topk_method": method,
            "n_group": 2,
            "topk_group": topk_group
        }))
        .expect("gate args");
        super::load_moe_block(&weights, &args, prefix)
    };
    // Each token's picks and combine weights, in expert order.
    let picks = |block: &super::MoEBlock, x: &[f32], tokens: usize| {
        let x = mlxcel_core::from_slice_f32(x, &[1, tokens as i32, 2]);
        let (indices, scores) = block.gate.forward(&x);
        assert_eq!(mlxcel_core::array_shape(&scores), [1, tokens as i32, 2]);
        let indices = mlxcel_core::astype(&indices, mlxcel_core::dtype::FLOAT32);
        let pairs: Vec<(usize, f32)> = to_vec_f32(&indices)
            .into_iter()
            .map(|i| i as usize)
            .zip(to_vec_f32(&scores))
            .collect();
        pairs
            .chunks(2)
            .map(|token| {
                let mut token = token.to_vec();
                token.sort_by_key(|(expert, _)| *expert);
                token
            })
            .collect::<Vec<_>>()
    };
    let check = |got: &[(usize, f32)], logits: &[f32; 4], want: [usize; 2]| {
        let total: f32 = logits.iter().map(|l| l.exp()).sum();
        for ((expert, weight), want) in got.iter().zip(want) {
            assert_eq!(*expert, want, "{got:?}");
            let expected = 2.5 * logits[want].exp() / total;
            assert!((weight - expected).abs() < 1e-5, "{weight} != {expected}");
        }
    };

    let grouped = load("group_limited_greedy".into(), 1).expect("MoE block loads");
    check(&picks(&grouped, &[1., 0.], 1)[0], &rows[0], [0, 1]);
    let both = picks(&grouped, &[1., 0., 0., 1.], 2);
    check(&both[0], &rows[0], [0, 1]);
    check(&both[1], &rows[1], [2, 3]);

    // A limit that keeps both groups and an absent method take the plain
    // top-k. `noaux_tc` belongs to the sigmoid router.
    for (method, topk_group) in [
        ("group_limited_greedy".into(), 2),
        ("greedy".into(), 1),
        (serde_json::Value::Null, 1),
    ] {
        let block = load(method, topk_group).expect("MoE block loads");
        check(&picks(&block, &[1., 0.], 1)[0], &rows[0], [0, 2]);
    }
    let err = load("noaux_tc".into(), 1).err();
    assert!(err.is_some_and(|e| e.contains("noaux_tc") && e.contains("softmax")));
    let err = load("group_limited_greedy".into(), 0).err();
    assert!(err.is_some_and(|e| e.contains("topk_group")));
}

/// The group-limited gate scores in f32, as the shipped one does, and returns
/// weights in the activation dtype. The two groups' best logits are 8 +- 0.001,
/// which f16 rounds to a tie, and the two inputs favor opposite groups.
#[test]
fn deepseek_v2_group_limited_greedy_scores_in_f32() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let f16 = mlxcel_core::dtype::FLOAT16;
    let weight = [8., 0.001, 0., 0., 8., -0.001, 0., 0.];
    let gate = super::MoEGate {
        weight: mlxcel_core::astype(&mlxcel_core::from_slice_f32(&weight, &[4, 2]), f16),
        top_k: 2,
        selection: ExpertSelection::GroupLimited {
            n_group: 2,
            topk_group: 1,
        },
        weights: TopKWeights::Scale(1.0),
    };
    for (sign, want) in [(1., [0, 1]), (-1., [2, 3])] {
        let x = mlxcel_core::from_slice_f32(&[1., sign], &[1, 1, 2]);
        let (indices, scores) = gate.forward(&mlxcel_core::astype(&x, f16));
        assert_eq!(mlxcel_core::array_dtype(&scores), f16);
        let indices = mlxcel_core::astype(&indices, mlxcel_core::dtype::FLOAT32);
        let mut picks: Vec<i32> = to_vec_f32(&indices).iter().map(|i| *i as i32).collect();
        picks.sort_unstable();
        assert_eq!(picks, want);
    }
}

/// A pick count MLX cannot partition by is a load error, not an abort at the
/// first forward.
#[test]
fn deepseek_v2_refuses_a_pick_count_out_of_range() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prefix = "model.layers.0.mlp";
    let weights = four_expert_weights(prefix, &[0.; 8]);
    for top_k in [0, 5] {
        let mut args = mla_test_args();
        args.n_routed_experts = Some(4);
        args.num_experts_per_tok = Some(top_k);
        let err = super::load_moe_block(&weights, &args, prefix).err();
        assert!(err.is_some_and(|e| e.contains("num_experts_per_tok")));
    }
}

/// The published full-size routing (160 experts, `n_group` 8, `topk_group` 3,
/// 6 picks) against the picks the `MoEGate` class of V2.5-1210's
/// `modeling_deepseek.py` returns for the same weights. The plain top-k picks
/// 131 instead of 61, and the top-two sum picks 131 instead of 159.
#[test]
fn deepseek_v2_group_limited_greedy_matches_the_shipped_gate() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // 2 is a primitive root modulo 163, so the logits are distinct.
    let mut power = 1u32;
    let logits: Vec<f32> = (0..183)
        .map(|_| {
            let logit = power as f32 * 0.02;
            power = power * 2 % 163;
            logit
        })
        .skip(23)
        .collect();
    let gate = super::MoEGate {
        weight: mlxcel_core::from_slice_f32(&logits, &[160, 1]),
        top_k: 6,
        selection: ExpertSelection::deepseek_v2("group_limited_greedy", 8, 3, 160, 6)
            .expect("published routing"),
        weights: TopKWeights::Scale(16.0),
    };
    let x = mlxcel_core::from_slice_f32(&[1.], &[1, 1, 1]);
    let (indices, scores) = gate.forward(&x);
    let indices = mlxcel_core::astype(&indices, mlxcel_core::dtype::FLOAT32);
    let mut picks: Vec<i32> = to_vec_f32(&indices).iter().map(|i| *i as i32).collect();
    picks.sort_unstable();
    assert_eq!(picks, [58, 59, 60, 61, 73, 159]);
    let sum: f32 = to_vec_f32(&scores).iter().sum();
    assert!((sum - 1.939_566_6).abs() < 1e-4, "{sum}");
}

/// The shipped `DeepseekV2Attention` multiplies `softmax_scale` by the square
/// of `yarn_get_mscale(factor, mscale_all_dim)`, and the attention scale is the
/// helper the OpenXLA reader uses.
#[test]
fn deepseek_v2_attention_scale_applies_the_yarn_mscale_squared() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut args = mla_test_args();
    // DeepSeek-V2-Lite's `rope_scaling`.
    args.rope_scaling = serde_json::from_str(
        r#"{"beta_fast": 32, "beta_slow": 1, "factor": 40, "mscale": 0.707,
            "mscale_all_dim": 0.707, "original_max_position_embeddings": 4096, "type": "yarn"}"#,
    )
    .expect("rope_scaling parses");
    let attn = super::load_mla_attention(&mla_test_weights(&args, 7), &args, ATTN_PREFIX)
        .expect("attention loads");
    let mscale = 0.1 * 0.707 * 40f32.ln() + 1.0;
    let want = (args.q_head_dim() as f32).powf(-0.5) * mscale * mscale;
    assert!((attn.scale - want).abs() < 1e-6, "{} != {want}", attn.scale);
}

/// Four experts routed by the DeepSeek-VL2 27B router (issue #4303): the
/// sigmoid of the logits plus a correction bias picks two experts, and the
/// uncorrected scores, renormalized and then scaled by 2, weight them. The
/// logits are 2, 1, 0, -1 for the input `[1, 0]`.
const SIGMOID_LOGITS: [f32; 8] = [2., 0., 1., 0., 0., 0., -1., 0.];
const SIGMOID_BIAS: [f32; 4] = [0., -0.5, 0., 0.5];
const SIGMOID_BIAS_NAME: &str = "model.layers.0.mlp.gate.e_score_correction_bias";

/// [`load_moe_block`](super::load_moe_block) on the config above with
/// `overrides`, and with `bias` as the correction bias tensor.
fn load_sigmoid_block(
    overrides: serde_json::Value,
    bias: Option<&[f32]>,
) -> Result<super::MoEBlock, String> {
    let prefix = "model.layers.0.mlp";
    let mut weights = four_expert_weights(prefix, &SIGMOID_LOGITS);
    if let Some(bias) = bias {
        weights.insert(
            SIGMOID_BIAS_NAME.to_string(),
            mlxcel_core::from_slice_f32(bias, &[bias.len() as i32]),
        );
    }
    super::load_moe_block(&weights, &sigmoid_args(overrides), prefix)
}

fn sigmoid_args(overrides: serde_json::Value) -> ModelArgs {
    let mut config = serde_json::json!({
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "norm_topk_prob": true,
        "routed_scaling_factor": 2.0
    });
    for (key, value) in overrides.as_object().expect("an object of overrides") {
        config[key] = value.clone();
    }
    serde_json::from_value(config).expect("gate args")
}

/// The picks and combine weights of the input `[1, 0]`, in expert order.
fn sigmoid_picks(block: &super::MoEBlock) -> Vec<(i32, f32)> {
    let x = mlxcel_core::from_slice_f32(&[1., 0.], &[1, 1, 2]);
    let (indices, scores) = block.gate.forward(&x);
    let indices = mlxcel_core::astype(&indices, mlxcel_core::dtype::FLOAT32);
    let mut picks: Vec<(i32, f32)> = to_vec_f32(&indices)
        .into_iter()
        .map(|i| i as i32)
        .zip(to_vec_f32(&scores))
        .collect();
    picks.sort_by_key(|(expert, _)| *expert);
    picks
}

fn assert_picks(got: &[(i32, f32)], want: [(i32, f32); 2]) {
    assert_eq!(got.len(), want.len(), "{got:?}");
    for ((expert, weight), (want_expert, want_weight)) in got.iter().zip(want) {
        assert_eq!(*expert, want_expert, "{got:?}");
        assert!((weight - want_weight).abs() < 1e-5, "{got:?} != {want:?}");
    }
}

/// `MoEGate.forward` of DeepSeek-VL2's `modeling_deepseek.py` for `sigmoid`
/// with `noaux_tc`. The plain top-k picks 0 and 1.
#[test]
fn deepseek_v2_sigmoid_router_picks_by_the_corrected_scores() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let block = load_sigmoid_block(serde_json::json!({}), Some(&SIGMOID_BIAS)).expect("loads");
    assert_picks(&sigmoid_picks(&block), [(0, 1.53217), (3, 0.46783)]);

    let unnormed = serde_json::json!({ "norm_topk_prob": false });
    let block = load_sigmoid_block(unnormed, Some(&SIGMOID_BIAS)).expect("loads");
    assert_picks(&sigmoid_picks(&block), [(0, 1.761_594), (3, 0.537_883)]);
}

/// With one kept group of two, the groups rank by the sum of their two best
/// corrected scores: 0.881 + 0.231 against 0.5 + 0.769. The largest single
/// score is in the other group, and so is a pick of the ungrouped top-k.
#[test]
fn deepseek_v2_sigmoid_router_ranks_groups_by_their_top_two_sum() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let grouped = serde_json::json!({ "n_group": 2, "topk_group": 1 });
    let block = load_sigmoid_block(grouped, Some(&SIGMOID_BIAS)).expect("loads");
    assert_picks(&sigmoid_picks(&block), [(2, 1.300_489), (3, 0.699_511)]);

    let keeps_both = serde_json::json!({ "n_group": 2, "topk_group": 2 });
    let block = load_sigmoid_block(keeps_both, Some(&SIGMOID_BIAS)).expect("loads");
    assert_picks(&sigmoid_picks(&block), [(0, 1.53217), (3, 0.46783)]);
}

/// The sigmoid gate weights in f32; the block returns the residual's dtype,
/// as one gather over the tokens and as the per-position experts of a verify
/// block. Every expert returns `2 * silu(1)`, so the output is that times the
/// 2.0 the weights of a token sum to.
#[test]
fn deepseek_v2_sigmoid_block_keeps_a_half_precision_residual() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prefix = "model.layers.0.mlp";
    let on_gpu = mlxcel_core::default_device_is_gpu();
    let want = 4.0 / (1.0 + (-1f32).exp());
    for dtype in [mlxcel_core::dtype::BFLOAT16, mlxcel_core::dtype::FLOAT16] {
        let mut weights = four_expert_weights(prefix, &SIGMOID_LOGITS);
        weights.insert(
            SIGMOID_BIAS_NAME.to_string(),
            mlxcel_core::from_slice_f32(&SIGMOID_BIAS, &[4]),
        );
        let weights: WeightMap = weights
            .iter()
            // The CPU backend refuses half-precision expert planes.
            .filter(|(name, _)| on_gpu || !name.contains("switch_mlp"))
            .map(|(name, w)| (name.clone(), mlxcel_core::astype(w, dtype)))
            .chain(
                weights
                    .iter()
                    .filter(|(name, _)| !on_gpu && name.contains("switch_mlp"))
                    .map(|(name, w)| (name.clone(), mlxcel_core::copy(w))),
            )
            .collect();
        let block = super::load_moe_block(&weights, &sigmoid_args(serde_json::json!({})), prefix)
            .expect("loads");
        let x = mlxcel_core::from_slice_f32(&[1., 0., 1., 0., 1., 0.], &[1, 3, 2]);
        let x = mlxcel_core::astype(&x, dtype);
        for verify_block in [false, true] {
            let _scope =
                mlxcel_core::row_invariant::Scope::enter(mlxcel_core::row_invariant::Mode {
                    kernel: false,
                    verify_block,
                });
            let out = block.forward(&x);
            assert_eq!(mlxcel_core::array_dtype(&out), dtype);
            assert_eq!(mlxcel_core::array_shape(&out), [1, 3, 2]);
            for value in to_vec_f32(&mlxcel_core::astype(&out, mlxcel_core::dtype::FLOAT32)) {
                assert!((value - want).abs() < 0.04, "{value} != {want}");
            }
        }
    }
}

/// A router the config and the tensors do not agree on fails the load and
/// names the cause.
#[test]
fn deepseek_v2_refuses_a_router_it_would_get_wrong() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use serde_json::json;
    let bias = Some(&SIGMOID_BIAS[..]);
    let softmax = json!({ "scoring_func": "softmax", "topk_method": "greedy" });
    for (overrides, bias, needles) in [
        (
            json!({ "topk_method": "greedy" }),
            bias,
            ["sigmoid", "greedy"],
        ),
        (json!({ "topk_method": null }), bias, ["sigmoid", "greedy"]),
        (
            json!({ "scoring_func": "softmax" }),
            bias,
            ["softmax", "noaux_tc"],
        ),
        (
            json!({ "scoring_func": null }),
            bias,
            ["softmax", "noaux_tc"],
        ),
        (json!({}), None, [SIGMOID_BIAS_NAME, "not found"]),
        (
            json!({}),
            Some(&SIGMOID_BIAS[..3]),
            [SIGMOID_BIAS_NAME, "[3]"],
        ),
        (softmax.clone(), bias, [SIGMOID_BIAS_NAME, "softmax"]),
        (
            json!({ "n_group": 2, "topk_group": 3 }),
            bias,
            ["topk_group 3", "n_group 2"],
        ),
    ] {
        let err = load_sigmoid_block(overrides.clone(), bias)
            .err()
            .unwrap_or_else(|| panic!("{overrides} loads"));
        for needle in needles {
            assert!(err.contains(needle), "{overrides}: {err}");
        }
    }
    assert!(load_sigmoid_block(softmax.clone(), None).is_ok());

    // A gate with fewer rows than the config has experts, for both routers.
    let five = [0., -0.5, 0., 0.5, 0.];
    for (mut overrides, bias) in [(json!({}), Some(&five[..])), (softmax, None)] {
        overrides["n_routed_experts"] = json!(5);
        let err = load_sigmoid_block(overrides, bias).err().expect("refused");
        assert!(err.contains("gate.weight has shape [4, 2]"), "{err}");
    }
}
