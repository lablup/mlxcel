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

//! Real-IREE gates for the ragged continuous-batching hardening in issue #2923.
//!
//! These belong to the root crate because its `xla-iree` build script owns the
//! whole-archive IREE runtime link recipe; they are ignored in ordinary CI and
//! need the pinned ROCm distribution and compiler plus the `test-utils` feature.

// The fixture types this gate drives (`IreeRaggedLlama` and the batch-KV
// counters) exist only under `test-support`, which the root `test-utils`
// feature enables. Without the gate, the plain `xla-iree` feature compile that
// CI runs with `--all-targets` fails to resolve those imports.
#![cfg(all(feature = "xla-iree", feature = "test-utils"))]

use std::collections::HashMap;

use mlxcel_xla::{
    IreeLlama, IreeRaggedLlama, SampleParams, XlaBatchEngine, XlaReferenceEngine,
    batch_kv_allocation_counters, reset_batch_kv_allocation_counters, reset_weight_upload_counters,
    set_prefill_chunk_for_thread, weight_upload_counters,
};
use safetensors::{Dtype, tensor::TensorView};
use tempfile::TempDir;

const CAPACITY: usize = 8;
const HIDDEN: usize = 8;
const VOCAB: usize = 32;
const MROPE_HIDDEN: usize = 12;

struct TinyModel {
    dir: TempDir,
}

impl TinyModel {
    fn path(&self) -> &std::path::Path {
        self.dir.path()
    }
}

fn deterministic_values(elements: usize, seed: usize) -> Vec<f32> {
    (0..elements)
        .map(|index| (((index + seed * 17) % 29) as f32 - 14.0) * 0.003)
        .collect()
}

fn add_tensor(
    tensors: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
    name: impl Into<String>,
    shape: &[usize],
    values: Vec<f32>,
) {
    tensors.push((
        name.into(),
        shape.to_vec(),
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    ));
}

fn create_tiny_model() -> TinyModel {
    tiny_model(true, deterministic_values(VOCAB * HIDDEN, 1))
}

/// The token whose embedding is NaN in [`create_poison_model`]. It is not the
/// padding token 0, and `chunk_prompt(9, 3)` does not contain it.
const POISON: i32 = 1;

/// The tiny model with an untied head and one NaN embedding row, so a prompt
/// with [`POISON`] leaves NaN K/V rows behind.
fn create_poison_model() -> TinyModel {
    let mut embeddings = deterministic_values(VOCAB * HIDDEN, 1);
    let row = POISON as usize * HIDDEN;
    embeddings[row..row + HIDDEN].fill(f32::NAN);
    tiny_model(false, embeddings)
}

fn tiny_model(tied: bool, embeddings: Vec<f32>) -> TinyModel {
    let dir = tempfile::tempdir().expect("temporary model directory");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"llama","hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,"vocab_size":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":TIED}"#
            .replace("TIED", if tied { "true" } else { "false" }),
    )
    .expect("model config");

    let mut tensors = Vec::new();
    if !tied {
        add_tensor(
            &mut tensors,
            "lm_head.weight",
            &[VOCAB, HIDDEN],
            deterministic_values(VOCAB * HIDDEN, 9),
        );
    }
    add_tensor(
        &mut tensors,
        "model.embed_tokens.weight",
        &[VOCAB, HIDDEN],
        embeddings,
    );
    add_tensor(
        &mut tensors,
        "model.norm.weight",
        &[HIDDEN],
        vec![1.0; HIDDEN],
    );
    for layer in 0..2 {
        let prefix = format!("model.layers.{layer}");
        add_tensor(
            &mut tensors,
            format!("{prefix}.input_layernorm.weight"),
            &[HIDDEN],
            vec![1.0; HIDDEN],
        );
        add_tensor(
            &mut tensors,
            format!("{prefix}.post_attention_layernorm.weight"),
            &[HIDDEN],
            vec![1.0; HIDDEN],
        );
        for (offset, suffix, shape) in [
            (2, "self_attn.q_proj.weight", vec![8, 8]),
            (3, "self_attn.k_proj.weight", vec![4, 8]),
            (4, "self_attn.v_proj.weight", vec![4, 8]),
            (5, "self_attn.o_proj.weight", vec![8, 8]),
            (6, "mlp.gate_proj.weight", vec![16, 8]),
            (7, "mlp.up_proj.weight", vec![16, 8]),
            (8, "mlp.down_proj.weight", vec![8, 16]),
        ] {
            add_tensor(
                &mut tensors,
                format!("{prefix}.{suffix}"),
                &shape,
                deterministic_values(shape.iter().product(), layer * 10 + offset),
            );
        }
    }
    let views = tensors
        .iter()
        .map(|(name, shape, bytes)| {
            (
                name.as_str(),
                TensorView::new(Dtype::F32, shape.clone(), bytes).expect("valid tensor view"),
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

/// A tiny Qwen2 checkpoint with M-RoPE sections, copied from the shape used by
/// `tests/xla_prepared_prefill.rs`. The ragged engine only takes the M-RoPE
/// decode path when the config declares `rope_scaling.mrope_section`.
fn create_tiny_mrope_model() -> TinyModel {
    let dir = tempfile::tempdir().expect("temporary M-RoPE model directory");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"qwen2","hidden_size":12,"intermediate_size":24,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":6,"vocab_size":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"attention_bias":true,"hidden_act":"silu","rope_scaling":{"rope_type":"mrope","mrope_section":[1,1,1]}}"#,
    )
    .expect("M-RoPE model config");

    let embeddings = deterministic_values(VOCAB * MROPE_HIDDEN, 31);
    let mut tensors = Vec::new();
    add_tensor(
        &mut tensors,
        "model.embed_tokens.weight",
        &[VOCAB, MROPE_HIDDEN],
        embeddings,
    );
    add_tensor(
        &mut tensors,
        "model.norm.weight",
        &[MROPE_HIDDEN],
        vec![1.0; MROPE_HIDDEN],
    );
    for layer in 0..2 {
        let prefix = format!("model.layers.{layer}");
        add_tensor(
            &mut tensors,
            format!("{prefix}.input_layernorm.weight"),
            &[MROPE_HIDDEN],
            vec![1.0; MROPE_HIDDEN],
        );
        add_tensor(
            &mut tensors,
            format!("{prefix}.post_attention_layernorm.weight"),
            &[MROPE_HIDDEN],
            vec![1.0; MROPE_HIDDEN],
        );
        for (offset, suffix, shape) in [
            (2, "self_attn.q_proj.weight", vec![12, 12]),
            (3, "self_attn.k_proj.weight", vec![6, 12]),
            (4, "self_attn.v_proj.weight", vec![6, 12]),
            (5, "self_attn.o_proj.weight", vec![12, 12]),
            (6, "mlp.gate_proj.weight", vec![24, 12]),
            (7, "mlp.up_proj.weight", vec![24, 12]),
            (8, "mlp.down_proj.weight", vec![12, 24]),
        ] {
            add_tensor(
                &mut tensors,
                format!("{prefix}.{suffix}"),
                &shape,
                deterministic_values(shape.iter().product(), layer * 20 + offset),
            );
        }
        for (offset, suffix, width) in [
            (11, "self_attn.q_proj.bias", 12),
            (12, "self_attn.k_proj.bias", 6),
            (13, "self_attn.v_proj.bias", 6),
        ] {
            add_tensor(
                &mut tensors,
                format!("{prefix}.{suffix}"),
                &[width],
                deterministic_values(width, layer * 20 + offset),
            );
        }
    }
    let views = tensors
        .iter()
        .map(|(name, shape, bytes)| {
            (
                name.as_str(),
                TensorView::new(Dtype::F32, shape.clone(), bytes).expect("valid tensor view"),
            )
        })
        .collect::<HashMap<_, _>>();
    safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
        .expect("M-RoPE model weights");
    TinyModel { dir }
}

fn argmax(values: &[f32]) -> i32 {
    let mut best = 0usize;
    for (index, &value) in values.iter().enumerate() {
        if value > values[best] {
            best = index;
        }
    }
    best as i32
}

/// Item 4: a store that dies after its K transfer leaves the slot invalid, an
/// active row on an invalid slot is rejected before IREE runs, and a successful
/// re-store makes the slot valid and reference-exact.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn failed_slot_store_leaves_the_slot_invalid_and_decode_rejects_it() {
    let fixture = create_tiny_model();
    let model = fixture.path();
    let device = device();
    let prompt = [1, 2, 3];
    let mut engine =
        IreeRaggedLlama::load(model, &device, 4, CAPACITY).expect("ragged engine at B=4");

    engine.test_set_slot_store_failure(true);
    engine
        .prefill_slot_logits(0, &prompt)
        .expect_err("the simulated V transfer failure must fail the slot prefill");
    engine.test_set_slot_store_failure(false);
    assert_eq!(
        engine.test_slot_valid(0),
        Some(false),
        "a store that failed after its K transfer must leave the slot invalid"
    );

    let modes = [0i32; 4];
    let mut tokens = [0i32; 4];
    let mut positions = [0i32; 4];
    let mut cache_len = [0i32; 4];
    tokens[0] = 7;
    positions[0] = prompt.len() as i32;
    cache_len[0] = prompt.len() as i32;
    let error = engine
        .decode_ragged_logits_with_modes(&modes, &tokens, &positions, &cache_len)
        .expect_err("an active row with an invalid KV slot must be rejected");
    assert!(
        error.contains("xla_llama_decode_ragged_logits failed"),
        "the C validator must fail the call, got: {error}"
    );

    let logits = engine
        .prefill_slot_logits(0, &prompt)
        .expect("a later successful store must revalidate the slot");
    assert_eq!(
        engine.test_slot_valid(0),
        Some(true),
        "both transfers succeeding must mark the slot valid"
    );
    // The identical row that was just rejected must now reach the graph, which
    // proves the rejection was the slot validity check and not a shape error.
    engine
        .decode_ragged_logits_with_modes(&modes, &tokens, &positions, &cache_len)
        .expect("the same row decodes once its KV store completed");
    let first = argmax(&logits);

    let mut reference = XlaReferenceEngine::load_with_context_capacity(model, &device, CAPACITY)
        .expect("reference engine");
    let expected = reference
        .generate(&prompt, 2, &[])
        .expect("two-token reference stream");
    assert_eq!(expected.len(), 2);
    assert_eq!(
        first, expected[0],
        "prefill logits must match the reference"
    );

    tokens[0] = first;
    let logits = engine
        .decode_ragged_logits_with_modes(&modes, &tokens, &positions, &cache_len)
        .expect("decode an active, valid row");
    assert_eq!(
        argmax(&logits[..VOCAB]),
        expected[1],
        "a valid slot's ragged decode must match the single-sequence reference"
    );
}

/// Item 2: an M-RoPE coordinate at the compiled capacity is rejected by the
/// Rust guard before the ragged graph can gather past the RoPE table, and a
/// coordinate one below it reaches the graph instead of being over-rejected.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn ragged_mrope_decode_rejects_a_coordinate_at_the_context_capacity() {
    let fixture = create_tiny_mrope_model();
    let mut engine = IreeRaggedLlama::load(fixture.path(), &device(), 4, CAPACITY)
        .expect("M-RoPE ragged engine at B=4");
    let modes = [0i32; 4];
    let mut tokens = [0i32; 4];
    let mut cache_len = [0i32; 4];
    let mut positions = [[0i32; 3]; 4];
    tokens[0] = 1;
    cache_len[0] = (CAPACITY - 1) as i32;
    positions[0] = [CAPACITY as i32; 3];
    let error = engine
        .decode_ragged_mrope_logits_with_modes(&modes, &tokens, &positions, &cache_len)
        .expect_err("a coordinate at context_capacity is an out-of-bounds gather");
    assert!(
        error.contains("outside context_capacity"),
        "the rejection must name the bound, got: {error}"
    );
    assert!(
        error.contains(&CAPACITY.to_string()),
        "the rejection must name the capacity, got: {error}"
    );

    positions[0] = [(CAPACITY - 1) as i32; 3];
    let error = engine
        .decode_ragged_mrope_logits_with_modes(&modes, &tokens, &positions, &cache_len)
        .expect_err("an in-range coordinate with no stored KV must fail inside the graph call");
    assert!(
        !error.contains("outside context_capacity"),
        "one row below the bound must not be rejected by the coordinate guard, got: {error}"
    );
}

/// Item 3: a reset at a batch size other than the compiled one is rejected
/// instead of surfacing later as an opaque graph shape mismatch inside IREE.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn ragged_reset_rejects_a_batch_size_the_graph_was_not_compiled_for() {
    let fixture = create_tiny_model();
    let mut engine = IreeRaggedLlama::load(fixture.path(), &device(), 4, CAPACITY)
        .expect("ragged engine at B=4");
    assert_ne!(
        engine.test_bind_and_reset(8, 4),
        0,
        "reset at B=4 must be rejected when the graph was bound at B=8"
    );
    assert_ne!(
        engine.test_bind_and_reset(0, 4),
        0,
        "reset before any bind must be rejected"
    );
    assert_eq!(
        engine.test_bind_and_reset(4, 4),
        0,
        "a reset matching the bound compiled B must still succeed"
    );
}

/// Item 1: the lazy rank-5 batch KV is zeroed on the device, with no host
/// mirror and no host-to-device copy of the cache on first admit.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn first_batch_admit_does_not_upload_a_host_kv_mirror() {
    let fixture = create_tiny_model();
    reset_batch_kv_allocation_counters();
    let mut engine =
        XlaBatchEngine::load_with_context_capacity(fixture.path(), 4, &device(), CAPACITY)
            .expect("batch engine");
    engine
        .submit(&[1, 2, 3], 2, SampleParams::greedy())
        .expect("submit request");
    let mut steps = 0;
    while !engine.is_idle() {
        steps += 1;
        assert!(steps < 64, "engine exceeded the safety step cap");
        engine.pump().expect("pump");
    }
    let (host_bytes, h2d_bytes) = batch_kv_allocation_counters();
    assert_eq!(
        host_bytes, 0,
        "the batch KV path must not allocate a host mirror of the rank-5 cache"
    );
    assert_eq!(
        h2d_bytes, 0,
        "the batch KV path must not upload the rank-5 cache from host memory"
    );
}

/// Issue #2961: a base load uploads every declared weight exactly once, and a
/// capacity bucket adds no upload at all. The bucket shares the base's device
/// views by refcount, so a non-zero count here would mean the documented
/// sharing has regressed into a per-bucket copy.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn base_load_uploads_each_weight_once_and_a_bucket_uploads_none() {
    let fixture = create_tiny_model();
    reset_weight_upload_counters();
    let engine = IreeRaggedLlama::load(fixture.path(), &device(), 4, CAPACITY)
        .expect("ragged engine at B=4");
    let (calls, bytes) = weight_upload_counters();
    assert_eq!(
        calls as usize,
        engine.weight_count(),
        "one upload per declared weight slot"
    );
    assert!(bytes > 0, "the base load must upload weight bytes");

    reset_weight_upload_counters();
    let bucket = engine
        .load_bucket(fixture.path(), &device(), CAPACITY * 2)
        .expect("capacity bucket");
    assert_eq!(bucket.b_max(), 4);
    let (calls, bytes) = weight_upload_counters();
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "a bucket context shares the base weights and must upload none"
    );
}

/// Issue #2954: the prefill C entry points bound every position, including the
/// padded tail that `real_len` does not cover, before any IREE call. The public
/// Rust API never forwards an invalid position, so the `test-support`
/// forwarders drive the C boundary directly: the same tokens fail with one
/// out-of-range value and succeed with every value in `[0, context_capacity)`.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn prefill_c_entry_points_reject_out_of_range_positions() {
    // 1-D token prefill (`xla_llama_prefill`). `real_len` is 3, so any failure
    // below proves the padded tail is checked too.
    let fixture = create_tiny_model();
    let mut engine = IreeLlama::load(fixture.path(), &device(), CAPACITY)
        .expect("single-sequence engine at the compiled capacity");
    let mut tokens = vec![0i32; CAPACITY];
    tokens[..3].copy_from_slice(&[1, 2, 3]);
    let mut positions: Vec<i32> = (0..CAPACITY as i32).collect();

    for bad in [-1, CAPACITY as i32] {
        positions[CAPACITY - 1] = bad;
        let error = engine
            .test_prefill_with_positions(&tokens, &positions, 3)
            .expect_err("an out-of-range padded-tail position must be rejected");
        assert!(
            error.contains("xla_test_prefill failed"),
            "the C position guard must fail the call, got: {error}"
        );
    }
    positions[CAPACITY - 1] = (CAPACITY - 1) as i32;
    engine
        .test_prefill_with_positions(&tokens, &positions, 3)
        .expect("the same tokens reach the graph once every position is in range");

    // 3-row M-RoPE slot prefill (`xla_llama_prefill_slot_logits`). A value on
    // any axis fails, and the whole per-axis buffer is checked.
    let mrope = create_tiny_mrope_model();
    let mut ragged = IreeRaggedLlama::load(mrope.path(), &device(), 4, CAPACITY)
        .expect("M-RoPE ragged engine at B=4");
    let mut positions = vec![0i32; 3 * CAPACITY];
    for axis in 0..3 {
        for index in 0..CAPACITY {
            positions[axis * CAPACITY + index] = index as i32;
        }
    }

    // (offset, value): the third axis' first slot at -1, then the first axis'
    // padded tail at the capacity. Both reset to their in-range value after.
    for (offset, bad) in [(2 * CAPACITY, -1), (CAPACITY - 1, CAPACITY as i32)] {
        positions[offset] = bad;
        let error = ragged
            .test_prefill_slot_logits_with_positions(0, &tokens, &positions, 3)
            .expect_err("an out-of-range M-RoPE coordinate must be rejected");
        assert!(
            error.contains("xla_test_prefill_slot_logits failed"),
            "the C position guard must fail the call, got: {error}"
        );
        positions[offset] = (offset % CAPACITY) as i32;
    }
    let logits = ragged
        .test_prefill_slot_logits_with_positions(0, &tokens, &positions, 3)
        .expect("the same tokens prefill once every axis is in range");
    assert_eq!(
        logits.len(),
        VOCAB,
        "a valid M-RoPE slot prefill must return one row of logits"
    );
}

/// Not a multiple of the chunk, so the last chunk runs past the capacity.
const CHUNK_CAPACITY: usize = 14;
const CHUNK: usize = 4;

/// Load with prefills of `chunk` tokens per call; `CHUNK_CAPACITY` is one pass.
fn with_chunk<T>(chunk: usize, load: impl FnOnce() -> Result<T, String>) -> T {
    set_prefill_chunk_for_thread(Some(chunk));
    let engine = load();
    set_prefill_chunk_for_thread(None);
    engine.expect("engine")
}

fn chunk_prompt(len: usize, seed: i32) -> Vec<i32> {
    let vocab = VOCAB as i32;
    (0..len as i32)
        .map(|i| (i * 7 + seed).rem_euclid(vocab))
        .collect()
}

/// Every K/V row of `slot` that belongs to a prompt of `len` tokens.
fn slot_rows(engine: &mut IreeRaggedLlama, slot: usize, len: usize) -> Vec<f32> {
    (0..len)
        .flat_map(|row| engine.read_slot_kv(slot, row, 4).expect("slot K/V"))
        .collect()
}

fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(scale > 0.0 && scale.is_finite(), "{what}: scale {scale}");
    // Both graphs contract in the device's narrow type.
    let limit = 5e-3 * scale;
    for (index, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= limit, "{what}: [{index}] {g} != {w}");
    }
}

/// Issue #4417: the driver writes the K/V and returns the logits of the
/// one-pass prefill at every chunk edge. The slots are reused from the longest
/// prompt down, so each prompt starts over an earlier occupant's rows, and a
/// neighbour slot keeps its rows bit for bit.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn chunked_slot_prefill_matches_one_pass_over_a_reused_slot() {
    let fixture = create_tiny_model();
    let device = device();
    let load = || IreeRaggedLlama::load(fixture.path(), &device, 4, CHUNK_CAPACITY);
    let mut one = with_chunk(CHUNK_CAPACITY, load);
    let mut chunked = with_chunk(CHUNK, load);
    assert_ne!(
        one.compatibility_fingerprint(),
        chunked.compatibility_fingerprint(),
        "the chunk length is part of the artifact identity"
    );
    let neighbour = chunk_prompt(6, 5);
    chunked
        .prefill_slot_logits(1, &neighbour)
        .expect("neighbour");
    let kept = slot_rows(&mut chunked, 1, neighbour.len());
    for len in [CHUNK_CAPACITY, 9, 8, CHUNK + 1, CHUNK, CHUNK - 1, 1] {
        let prompt = chunk_prompt(len, 3);
        let want = one.prefill_slot_logits(2, &prompt).expect("one pass");
        let got = chunked.prefill_slot_logits(2, &prompt).expect("chunks");
        assert_close(&format!("{len} tokens, logits"), &got, &want);
        assert_close(
            &format!("{len} tokens, K/V"),
            &slot_rows(&mut chunked, 2, len),
            &slot_rows(&mut one, 2, len),
        );
        assert_eq!(slot_rows(&mut chunked, 1, neighbour.len()), kept);
    }
}

/// Issue #4417: the mask hides a finite stale row but not a NaN one, so a
/// prompt that overflowed must leave nothing for the next prompt to read.
/// The capacity is a whole number of chunks, as the real ones are.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn a_nan_prompt_does_not_reach_the_next_one_in_its_slot_or_cache() {
    const CAPACITY: usize = 4 * CHUNK;
    let fixture = create_poison_model();
    let device = device();
    let (clean, poison) = (chunk_prompt(9, 3), vec![POISON; CAPACITY]);
    assert!(!clean.contains(&POISON));

    let load = || IreeRaggedLlama::load(fixture.path(), &device, 4, CAPACITY);
    let want = with_chunk(CAPACITY, load)
        .prefill_slot_logits(0, &clean)
        .expect("one pass");
    let mut engine = with_chunk(CHUNK, load);
    engine.prefill_slot_logits(0, &poison).expect("poison");
    let left = slot_rows(&mut engine, 0, CAPACITY);
    assert!(left.iter().all(|v| v.is_nan()), "the fixture poisons K/V");
    let got = engine.prefill_slot_logits(0, &clean).expect("clean");
    assert_close("logits after a NaN prompt", &got, &want);

    let load = || IreeLlama::load(fixture.path(), &device, CAPACITY);
    let want = with_chunk(CAPACITY, load)
        .prefill_first(&clean)
        .expect("one pass");
    let mut engine = with_chunk(CHUNK, load);
    engine.prefill_first(&poison).expect("poison");
    assert_eq!(engine.prefill_first(&clean).expect("clean"), want);
    assert_ne!(want, 0, "argmax of all-NaN logits would also be token 0");
}

/// Issue #4417: a failure in the second chunk leaves its slot invalid, the
/// other slots unchanged, and the slot usable by the next prefill.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn a_failed_second_chunk_invalidates_only_its_slot() {
    let fixture = create_tiny_model();
    let device = device();
    let mut engine = with_chunk(CHUNK, || {
        IreeRaggedLlama::load(fixture.path(), &device, 4, CHUNK_CAPACITY)
    });
    let (prompt, neighbour) = (chunk_prompt(9, 3), chunk_prompt(6, 5));
    let want = engine
        .prefill_slot_logits(0, &prompt)
        .expect("valid prefill");
    engine
        .prefill_slot_logits(1, &neighbour)
        .expect("neighbour");
    let kept = slot_rows(&mut engine, 1, neighbour.len());

    engine.test_set_prefill_chunk_failure(2);
    // A different prompt, so the first chunk really overwrites rows.
    engine
        .prefill_slot_logits(0, &chunk_prompt(9, 11))
        .expect_err("the second chunk fails");
    assert_eq!(engine.test_slot_valid(0), Some(false));
    assert_eq!(engine.test_slot_valid(1), Some(true));
    assert_eq!(slot_rows(&mut engine, 1, neighbour.len()), kept);
    engine
        .decode_ragged_logits_with_modes(&[0; 4], &[7, 0, 0, 0], &[9, 0, 0, 0], &[9, 0, 0, 0])
        .expect_err("an active row on the failed slot is refused");
    // A prompt of one chunk does not reach the failing one.
    engine
        .prefill_slot_logits(2, &chunk_prompt(CHUNK, 3))
        .expect("one chunk");

    engine.test_set_prefill_chunk_failure(0);
    let got = engine.prefill_slot_logits(0, &prompt).expect("retry");
    assert_eq!(engine.test_slot_valid(0), Some(true));
    assert_eq!(got, want, "the retry leaves nothing of the failed prefill");
}

/// Issue #4469: on CUDA the chunks of one prefill share their scratch, and the
/// pool gives it back when the prefill ends, also when a chunk fails. A bucket
/// runs on the device its base opened, and a server's base is too small for
/// chunks. The scores of a chunk take 64 MiB here, more than the 32 MiB block
/// the driver can keep after a trim.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn chunks_reuse_the_pool_and_a_finished_prefill_empties_it() {
    let fixture = create_tiny_model();
    let device = device();
    let alone = with_chunk(1024, || {
        IreeRaggedLlama::load(fixture.path(), &device, 4, 8192)
    });
    let base = with_chunk(1024, || {
        IreeRaggedLlama::load_for_buckets(fixture.path(), &device, 4, &[CAPACITY, 8192])
    });
    let bucket = with_chunk(1024, || base.load_bucket(fixture.path(), &device, 8192));
    let prompt = chunk_prompt(2500, 3);
    for (name, mut engine) in [("one engine", alone), ("a bucket", bucket)] {
        for failing_chunk in [0, 3] {
            engine.test_set_prefill_chunk_failure(failing_chunk);
            let result = engine.prefill_slot_logits(0, &prompt);
            assert_eq!(result.is_err(), failing_chunk != 0);
            let probe = engine.test_pool_probe();
            if device != "cuda" {
                assert!(probe.is_none(), "{device} has no CUDA pool");
                continue;
            }
            let probe = probe.expect("a prefill of three chunks");
            assert!(probe.kept_between_chunks >= 64 << 20, "{name}: {probe:?}");
            assert!(
                probe.reserved_now * 2 <= probe.kept_between_chunks,
                "{name}: {probe:?}"
            );
        }
    }
}

/// Issue #4417: the single-sequence engine takes the same driver. A failed
/// chunk leaves no cache to decode from.
#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn chunked_single_sequence_matches_one_pass_and_drops_a_failed_cache() {
    let fixture = create_tiny_model();
    let device = device();
    let load = || IreeLlama::load(fixture.path(), &device, CHUNK_CAPACITY);
    let mut one = with_chunk(CHUNK_CAPACITY, load);
    let mut chunked = with_chunk(CHUNK, load);
    let stream = |engine: &mut IreeLlama, prompt: &[i32]| {
        let mut out = vec![engine.prefill_first(prompt).expect("prefill")];
        for len in prompt.len()..CHUNK_CAPACITY {
            let last = *out.last().expect("a token");
            out.push(engine.decode(last, len as i32).expect("decode"));
        }
        out
    };
    for len in [CHUNK_CAPACITY, 9, 8, CHUNK + 1, CHUNK, 1] {
        let prompt = chunk_prompt(len, 3);
        let want = stream(&mut one, &prompt);
        assert_eq!(stream(&mut chunked, &prompt), want, "{len} tokens");
    }
    chunked.test_set_prefill_chunk_failure(2);
    chunked
        .prefill_first(&chunk_prompt(9, 3))
        .expect_err("the second chunk fails");
    chunked
        .decode(1, 9)
        .expect_err("no cache survives a failed prefill");
    chunked.test_set_prefill_chunk_failure(0);
    let prompt = chunk_prompt(9, 3);
    assert_eq!(stream(&mut chunked, &prompt), stream(&mut one, &prompt));
}

#[path = "common/xla_fault_isolation.rs"]
mod fault_isolation;

#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn dense_batch_isolates_request_failures() {
    let model = create_tiny_model();
    fault_isolation::check_fault_isolation(model.path(), &device(), CAPACITY);
}

#[test]
#[ignore = "requires the pinned IREE runtime and compiler"]
fn dense_consecutive_decode_failure_breaker_resets_after_success() {
    let model = create_tiny_model();
    let mut engine =
        XlaBatchEngine::load_with_context_capacity(model.path(), 4, &device(), CAPACITY)
            .expect("batch engine");
    engine.set_eos_token_ids(Vec::new());
    // Two failures, one successful decode, and two more failures are recoverable.
    for rc in [1, 1, 0, 1, 1] {
        let id = engine.submit(&[2, 4], 2, SampleParams::greedy()).unwrap();
        engine.test_engine_mut().test_set_decode_failure(rc);
        let events = engine
            .pump()
            .expect("below the consecutive failure threshold");
        match events.last().unwrap() {
            mlxcel_xla::EngineEvent::Failed { req_id, .. } if rc == 1 => assert_eq!(*req_id, id),
            mlxcel_xla::EngineEvent::Finished { req_id, .. } if rc == 0 => assert_eq!(*req_id, id),
            event => panic!("unexpected terminal event for status {rc}: {event:?}"),
        }
    }
    engine.submit(&[2, 4], 2, SampleParams::greedy()).unwrap();
    assert!(engine.pump().unwrap_err().ends_with("(status 1)"));
}
