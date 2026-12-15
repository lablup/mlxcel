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

//! Regression tests for issue #2128: with `MLXCEL_SDPA_DETERMINISTIC=1` the
//! decode SDPA call, and a Qwen3 decode past 256 KV positions, must be bitwise
//! deterministic.
//!
//! Once a KV cache reaches 256 positions, a one-row decode SDPA goes to cuDNN
//! over the whole cache buffer with a padding mask. On GB10 (sm_121, cuDNN
//! 9.27) the heuristics' first engine for the head_dim 128 graph, a stream-K
//! engine, rounds differently in about 1 call in 100, and Qwen3 temp-0 output
//! changes from run to run. That stays the default because it is the fast
//! path at long context; the switch routes decode to `sdpa_vector` instead.
//!
//! Runs only with the `cuda` feature; the Qwen3 test skips when its checkpoint
//! (`MLXCEL_TEST_QWEN3_MODEL_DIR`) is absent, the SDPA test needs none:
//!
//! ```sh
//! cargo test --profile test-fast --features cuda --test cuda_sdpa_determinism
//! ```
//!
//! This binary turns the switch on before `main` unless the environment
//! already sets it, so running it with `MLXCEL_SDPA_DETERMINISTIC=0` shows the
//! default path's nondeterminism as failures. The switch lives in its own test
//! binary so that `cuda_qmm_determinism` keeps guarding the default dispatch.

#![cfg(feature = "cuda")]

use std::collections::BTreeMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;

use mlxcel::generate::LanguageModel;
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

const DEFAULT_QWEN3_MODEL_DIR: &str = "models/mlx/qwen3-0.6b-4bit";

/// Turn on `MLXCEL_SDPA_DETERMINISTIC` before MLX latches it into a static,
/// unless the environment sets it explicitly.
#[ctor::ctor(unsafe)]
fn enable_deterministic_sdpa() {
    if std::env::var_os("MLXCEL_SDPA_DETERMINISTIC").is_none() {
        // SAFETY: ctor runs before main, on one thread, before anything else
        // can read the environment.
        unsafe { std::env::set_var("MLXCEL_SDPA_DETERMINISTIC", "1") };
    }
}

fn hash_array(arr: &MlxArray) -> u64 {
    let f = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&f);
    let mut h = DefaultHasher::new();
    mlxcel_core::array_to_raw_bytes(&f).hash(&mut h);
    h.finish()
}

fn fixed_f16(shape: &[i32], seed: u64) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    let mut state = seed;
    let values: Vec<f32> = (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect();
    let out = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&values, shape),
        mlxcel_core::dtype::FLOAT16,
    );
    mlxcel_core::eval(&out);
    out
}

/// Repeats one decode SDPA call: Qwen3-1.7B's attention shape (16 query heads
/// over 8 KV heads, head_dim 128), k and v the first `len` rows of an
/// `extent`-row cache buffer, as `KVCache::update_and_fetch` hands them over.
fn assert_decode_sdpa_is_repeatable(extent: i32, len: i32) {
    assert_decode_sdpa_shape_is_repeatable(16, 8, 128, extent, len);
}

/// The same for any attention shape.
#[allow(non_snake_case)]
fn assert_decode_sdpa_shape_is_repeatable(
    HEADS: i32,
    KV_HEADS: i32,
    HEAD_DIM: i32,
    extent: i32,
    len: i32,
) {
    const CALLS: usize = 2000;

    let k_buffer = fixed_f16(&[1, KV_HEADS, extent, HEAD_DIM], 1);
    let v_buffer = fixed_f16(&[1, KV_HEADS, extent, HEAD_DIM], 2);
    let q = fixed_f16(&[1, HEADS, 1, HEAD_DIM], 3);
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();

    let mut outputs: BTreeMap<u64, usize> = BTreeMap::new();
    for _ in 0..CALLS {
        let k = mlxcel_core::slice(&k_buffer, &[0, 0, 0, 0], &[1, KV_HEADS, len, HEAD_DIM]);
        let v = mlxcel_core::slice(&v_buffer, &[0, 0, 0, 0], &[1, KV_HEADS, len, HEAD_DIM]);
        // Evaluated slices, as a decode step's cache views are by the time
        // SDPA runs; `use_cudnn_for_decoding` needs their strides.
        mlxcel_core::eval(&k);
        mlxcel_core::eval(&v);
        // SAFETY: a null mask pointer is the documented "no mask" argument.
        let out = unsafe {
            mlxcel_core::layers::attention_from_ptr(&q, &k, &v, scale, std::ptr::null(), 0.0, 0)
        };
        *outputs.entry(hash_array(&out)).or_insert(0) += 1;
    }
    assert_eq!(
        outputs.len(),
        1,
        "decode SDPA ({HEADS} heads over {KV_HEADS}, head_dim {HEAD_DIM}) over {len} of {extent} \
         cache rows gave {} distinct outputs over {CALLS} \
         identical calls (counts {:?}); MLXCEL_SDPA_DETERMINISTIC={:?} (issue #2128)",
        outputs.len(),
        outputs.values().collect::<Vec<_>>(),
        std::env::var("MLXCEL_SDPA_DETERMINISTIC").ok()
    );
}

/// The shape that reproduced #2128: 300 keys in a 512-row buffer. Without the
/// switch, cuDNN gave two distinct outputs in 4000 calls (16 to 46 of them the
/// minority, across runs); with it, `sdpa_vector`'s one-pass kernel gives one.
#[test]
fn cudnn_decode_sdpa_over_a_padded_kv_cache_is_bitwise_deterministic() {
    assert_decode_sdpa_is_repeatable(512, 300);
}

/// Past 1024 keys `sdpa_vector` splits the key axis into blocks and reduces
/// them in a second pass; that reduction must be in a fixed order too.
#[test]
fn two_pass_vector_decode_sdpa_is_bitwise_deterministic() {
    assert_decode_sdpa_is_repeatable(2048, 1500);
}

/// The grouped-query pass 1 (issue #3928) serves every query head of a KV head
/// from one read of its keys and values. Llama-3.2-1B's shape (32 over 8,
/// head_dim 64), Qwen3-4B's (32 over 8, head_dim 128) and Mellum's (32 over 4,
/// head_dim 128) are the group sizes 4 and 8; the Qwen3-1.7B tests above are
/// group size 2. Each must repeat, at a length inside the first pass's single
/// round of keys and at one several rounds long.
#[test]
fn grouped_query_two_pass_decode_sdpa_is_bitwise_deterministic() {
    for (heads, kv_heads, head_dim) in [(32, 8, 64), (32, 8, 128), (32, 4, 128)] {
        assert_decode_sdpa_shape_is_repeatable(heads, kv_heads, head_dim, 2048, 1500);
        assert_decode_sdpa_shape_is_repeatable(heads, kv_heads, head_dim, 7424, 7366);
    }
}

/// Deterministic pseudo-random values in [-0.5, 0.5) times `gain`, rounded to
/// float16 the way the GPU arrays are, so the CPU reference below reads the
/// exact inputs.
fn fixed_values(n: usize, seed: u64, gain: f32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * gain
        })
        .collect()
}

fn f16_array(values: &[f32], shape: &[i32]) -> UniquePtr<MlxArray> {
    let out = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(values, shape),
        mlxcel_core::dtype::FLOAT16,
    );
    mlxcel_core::eval(&out);
    out
}

fn decode_attention(q: &MlxArray, k: &MlxArray, v: &MlxArray, scale: f32) -> UniquePtr<MlxArray> {
    // SAFETY: a null mask pointer is the documented "no mask" argument.
    let out = unsafe {
        mlxcel_core::layers::attention_from_ptr(q, k, v, scale, std::ptr::null(), 0.0, 0)
    };
    mlxcel_core::eval(&out);
    out
}

/// One-row attention of one sequence in f64 on the CPU: no GPU code, so it is a reference for
/// the kernels rather than a restatement of them.
fn cpu_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    (heads, kv_heads, len, dim): (usize, usize, usize, usize),
    scale: f32,
) -> Vec<f64> {
    let group = heads / kv_heads;
    let mut out = vec![0.0f64; heads * dim];
    for h in 0..heads {
        let kv = h / group;
        let qh = &q[h * dim..(h + 1) * dim];
        let scores: Vec<f64> = (0..len)
            .map(|i| {
                let row = &k[(kv * len + i) * dim..(kv * len + i + 1) * dim];
                let dot: f64 = qh.iter().zip(row).map(|(a, b)| *a as f64 * *b as f64).sum();
                dot * scale as f64
            })
            .collect();
        let top = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
        let total: f64 = weights.iter().sum();
        for (i, w) in weights.iter().enumerate() {
            let row = &v[(kv * len + i) * dim..(kv * len + i + 1) * dim];
            for (o, x) in out[h * dim..(h + 1) * dim].iter_mut().zip(row) {
                *o += w / total * *x as f64;
            }
        }
    }
    out
}

/// The vector decode kernels against a CPU reference, over group sizes 1 to 8,
/// both head dims the grouped pass is built for, one and two sequences, and
/// key counts that end a round of the first pass early (1100 and 4001 are not
/// multiples of its 256 keys per round, 1025 is the first two-pass length and
/// leaves most warps a single key, so the read-ahead loop does not run). A
/// grouped pass that read the wrong KV head or the wrong sequence, dropped the
/// tail of a round, or wrote a query head's partials to another head's slot
/// fails here; the tolerance is a few float16 steps of an output near 0.1.
#[test]
fn vector_decode_sdpa_matches_a_cpu_reference() {
    for (batch, heads, kv_heads, dim) in [
        (1usize, 16usize, 8usize, 128usize),
        (1, 32, 8, 64),
        (2, 32, 8, 64),
        (1, 32, 8, 128),
        (1, 32, 4, 128),
        (2, 32, 4, 128),
        (1, 8, 2, 96),
        (1, 8, 8, 64),
    ] {
        for len in [300usize, 1025, 1100, 4001] {
            // A gain of 12 on the query spreads the scores over several units,
            // so the softmax is far from uniform and a wrong score shows.
            let q = fixed_values(batch * heads * dim, 3, 12.0);
            let k = fixed_values(batch * kv_heads * len * dim, 1, 1.0);
            let v = fixed_values(batch * kv_heads * len * dim, 2, 1.0);
            let shape_q = [batch as i32, heads as i32, 1, dim as i32];
            let shape_kv = [batch as i32, kv_heads as i32, len as i32, dim as i32];
            let (qa, ka, va) = (
                f16_array(&q, &shape_q),
                f16_array(&k, &shape_kv),
                f16_array(&v, &shape_kv),
            );
            let scale = 1.0 / (dim as f32).sqrt();
            let got = mlxcel_core::utils::array_to_vec_f32(&decode_attention(&qa, &ka, &va, scale));
            let (q16, k16, v16) = (
                mlxcel_core::utils::array_to_vec_f32(&qa),
                mlxcel_core::utils::array_to_vec_f32(&ka),
                mlxcel_core::utils::array_to_vec_f32(&va),
            );
            let (q_seq, kv_seq) = (heads * dim, kv_heads * len * dim);
            let want: Vec<f64> = (0..batch)
                .flat_map(|b| {
                    cpu_attention(
                        &q16[b * q_seq..(b + 1) * q_seq],
                        &k16[b * kv_seq..(b + 1) * kv_seq],
                        &v16[b * kv_seq..(b + 1) * kv_seq],
                        (heads, kv_heads, len, dim),
                        scale,
                    )
                })
                .collect();
            assert_eq!(got.len(), want.len());
            let worst = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (*g as f64 - w).abs())
                .fold(0.0f64, f64::max);
            let peak = want.iter().map(|w| w.abs()).fold(0.0f64, f64::max);
            assert!(
                worst <= 2e-4 && peak > 0.02,
                "{batch} sequences, {heads} heads over {kv_heads}, head_dim {dim}, {len} keys: max \
                 abs error {worst:e} against a CPU reference whose largest output is {peak:e}"
            );
        }
    }
}

/// The grouped pass 1 gives the bits of upstream's per-query-head pass 1. The
/// reference call repeats every KV head once per query head, which makes the
/// group size 1 and so takes `kernel_sdpav_2pass_1`, the kernel the grouped
/// one replaces. With `MLXCEL_SDPA_VECTOR_GQA=0` both calls take that kernel
/// and the test only checks the expansion. This is what lets the grouped pass
/// be on for every one-row caller of the vector kernels, not only under the
/// switch. 1100 keys leave some warps 4 keys and others 5, 4001 leaves 15 or
/// 16, so both the read-ahead loop and its remainder run.
#[test]
fn grouped_query_pass_gives_the_bits_of_the_per_head_pass() {
    for (batch, heads, kv_heads, dim) in [
        (1usize, 16usize, 8usize, 128usize),
        (1, 32, 8, 64),
        (2, 32, 8, 64),
        (1, 32, 8, 128),
        (2, 32, 8, 128),
        (1, 32, 4, 128),
        (2, 16, 8, 128),
        (1, 8, 2, 96),
    ] {
        for len in [1100usize, 4001] {
            let group = heads / kv_heads;
            let q = fixed_values(batch * heads * dim, 3, 12.0);
            let k = fixed_values(batch * kv_heads * len * dim, 1, 1.0);
            let v = fixed_values(batch * kv_heads * len * dim, 2, 1.0);
            // [batch, kv_heads, len, dim] -> [batch, heads, len, dim], each KV
            // head repeated once per query head of its group.
            let expand = |x: &[f32]| -> Vec<f32> {
                let per_head = len * dim;
                (0..batch * heads)
                    .flat_map(|bh| {
                        let (b, h) = (bh / heads, bh % heads);
                        let at = (b * kv_heads + h / group) * per_head;
                        x[at..at + per_head].to_vec()
                    })
                    .collect()
            };
            let shape_q = [batch as i32, heads as i32, 1, dim as i32];
            let shape_kv = [batch as i32, kv_heads as i32, len as i32, dim as i32];
            let shape_full = [batch as i32, heads as i32, len as i32, dim as i32];
            let scale = 1.0 / (dim as f32).sqrt();
            let qa = f16_array(&q, &shape_q);
            let grouped = decode_attention(
                &qa,
                &f16_array(&k, &shape_kv),
                &f16_array(&v, &shape_kv),
                scale,
            );
            let per_head = decode_attention(
                &qa,
                &f16_array(&expand(&k), &shape_full),
                &f16_array(&expand(&v), &shape_full),
                scale,
            );
            assert_eq!(
                hash_array(&grouped),
                hash_array(&per_head),
                "{batch} sequences, {heads} heads over {kv_heads}, head_dim {dim}, {len} keys: the \
                 grouped pass 1 and the per-query-head pass 1 gave different bits \
                 (MLXCEL_SDPA_VECTOR_GQA={:?})",
                std::env::var("MLXCEL_SDPA_VECTOR_GQA").ok()
            );
        }
    }
}

/// The same bit-identity with attention sinks, which the first pass folds into
/// block 0 of each query head (`sinks[head]`): a grouped pass that indexed the
/// sinks by KV head, or applied them in every block, parts from the
/// per-query-head pass here. The sinks differ per head, and the output must
/// also differ from the call without them, or the route did not use them.
#[test]
fn grouped_query_pass_with_sinks_gives_the_bits_of_the_per_head_pass() {
    for (heads, kv_heads, dim) in [
        (16usize, 8usize, 128usize),
        (32, 8, 64),
        (32, 8, 128),
        (32, 4, 128),
    ] {
        let len = 1100usize;
        let group = heads / kv_heads;
        let q = fixed_values(heads * dim, 3, 12.0);
        let k = fixed_values(kv_heads * len * dim, 1, 1.0);
        let v = fixed_values(kv_heads * len * dim, 2, 1.0);
        let expand = |x: &[f32]| -> Vec<f32> {
            let per_head = len * dim;
            (0..heads)
                .flat_map(|h| x[(h / group) * per_head..(h / group + 1) * per_head].to_vec())
                .collect()
        };
        let shape_kv = [1, kv_heads as i32, len as i32, dim as i32];
        let shape_full = [1, heads as i32, len as i32, dim as i32];
        let scale = 1.0 / (dim as f32).sqrt();
        let qa = f16_array(&q, &[1, heads as i32, 1, dim as i32]);
        // Sinks of a few units: comparable to the largest scores, so they
        // take a visible share of each head's weight.
        let sinks = f16_array(&fixed_values(heads, 5, 6.0), &[heads as i32]);
        let (ka, va) = (f16_array(&k, &shape_kv), f16_array(&v, &shape_kv));
        let with_sinks = |k: &MlxArray, v: &MlxArray| {
            // One query row, so the causal mode masks nothing; this is the
            // entry that carries sinks without a mask array.
            let out = mlxcel_core::ffi_fast_scaled_dot_product_attention_with_sinks_causal(
                &qa, k, v, scale, -1, &sinks,
            )
            .expect("sink SDPA");
            mlxcel_core::eval(&out);
            out
        };
        let grouped = hash_array(&with_sinks(&ka, &va));
        let per_head = hash_array(&with_sinks(
            &f16_array(&expand(&k), &shape_full),
            &f16_array(&expand(&v), &shape_full),
        ));
        assert_eq!(
            grouped, per_head,
            "{heads} heads over {kv_heads}, head_dim {dim}, {len} keys with sinks: the grouped \
             pass 1 and the per-query-head pass 1 gave different bits"
        );
        assert_ne!(
            grouped,
            hash_array(&decode_attention(&qa, &ka, &va, scale)),
            "{heads} heads over {kv_heads}, head_dim {dim}: the sinks did not change the output"
        );
    }
}

/// The model-level reproduction: 64 prompt positions and 400 fixed decode
/// tokens take the KV cache past 256 positions. Without the switch,
/// Qwen3-1.7B's logits diverged between two in-process repeats from decode
/// step 225 to 247 in every comparison made, and Qwen3-0.6B's from step 215
/// to 220.
#[test]
fn temp0_qwen3_decode_past_the_cudnn_sdpa_threshold_is_bitwise_deterministic() {
    const ITERS: usize = 3;
    const PREFILL_LEN: usize = 64;
    const DECODE_STEPS: usize = 400;

    let model_dir = std::env::var("MLXCEL_TEST_QWEN3_MODEL_DIR")
        .unwrap_or_else(|_| DEFAULT_QWEN3_MODEL_DIR.to_string());
    if !Path::new(&model_dir).exists() {
        eprintln!("skipping: {model_dir} not present");
        return;
    }
    let (model, _) = mlxcel::load_model(Path::new(&model_dir)).expect("load model");
    let prompt: Vec<i32> = (0..PREFILL_LEN)
        .map(|i| 100 + (i as i32 * 37) % 900)
        .collect();

    let mut reference: Option<Vec<u64>> = None;
    for iter in 0..ITERS {
        let mut caches: Vec<KVCache> = model.make_caches();
        let mut step_hashes = Vec::with_capacity(1 + DECODE_STEPS);
        let input = mlxcel_core::from_slice_i32(&prompt, &[1, PREFILL_LEN as i32]);
        step_hashes.push(hash_array(&model.forward(&input, &mut caches, None)));
        for s in 0..DECODE_STEPS {
            let tok = [500 + (s as i32 * 13) % 400];
            let input = mlxcel_core::from_slice_i32(&tok, &[1, 1]);
            step_hashes.push(hash_array(&model.forward(&input, &mut caches, None)));
        }
        mlxcel_core::synchronize_default();
        match &reference {
            None => reference = Some(step_hashes),
            Some(reference) => {
                let first_bad = step_hashes
                    .iter()
                    .zip(reference.iter())
                    .position(|(a, b)| a != b);
                assert_eq!(
                    &step_hashes,
                    reference,
                    "{model_dir}: iteration {iter} produced different logits than iteration 0 \
                     (first divergent step: {first_bad:?}, 0 = prefill) with \
                     MLXCEL_SDPA_DETERMINISTIC={:?} (issue #2128)",
                    std::env::var("MLXCEL_SDPA_DETERMINISTIC").ok()
                );
            }
        }
    }
}
