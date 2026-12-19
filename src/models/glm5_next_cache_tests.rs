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

//! Step-grown sparse-layer buffers (issue #3880): the latent and pooled keys
//! grow `LATENT_STEP` rows at a time instead of being copied every token, and
//! decoding across a growth boundary still matches a one-shot prefill. The
//! pooled keys are stored in the float32 the scoring reads them in (#3895).

use mlxcel_core::dtype;
use mlxcel_core::generate::LanguageModel;

use super::attention::{LATENT_STEP, SparseCache, pool_step};
use super::tests::{
    load_model, max_abs_diff, prompt_tokens, sanitized_fixture_weights, text_config, to_f32,
};
use super::{Glm5NextModel, LayerCache, SPARSE_FULL_SLOTS};

const TOLERANCE: f32 = 2e-3;
/// Fixture vocabulary size (logit row width).
const VOCAB: usize = 64;

fn round_up(n: i32, step: i32) -> i32 {
    (n + step - 1) / step * step
}

fn sparse(cache: &LayerCache) -> &SparseCache {
    match cache {
        LayerCache::Sparse(cache) => cache,
        LayerCache::Linear(_) => panic!("expected a sparse layer"),
    }
}

/// `n` pseudo-random fixture-vocabulary tokens. Not a cycle of the prompt:
/// repeated pools score identically, and the top-k order of exact ties is
/// not defined, so a prefill and a decode could select different pools.
fn long_tokens(n: usize) -> Vec<i32> {
    let mut state = 0x2545_f491_u32;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) as i32 % VOCAB as i32
        })
        .collect()
}

#[test]
fn sparse_latent_buffer_grows_in_steps() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _rt = crate::initialize_runtime();
    let model = load_model();
    let tokens = long_tokens(LATENT_STEP as usize + 8);
    let prompt = 23;
    let mut caches = model.fresh_caches();
    let ids = mlxcel_core::from_slice_i32(&tokens[..prompt], &[1, prompt as i32]);
    mlxcel_core::eval(&model.forward_row(&ids, None, &mut caches, Some(prompt - 1)));
    let kpool = text_config().index_kpool as i32;
    for (consumed, &tok) in tokens.iter().enumerate().skip(prompt) {
        let ids = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        mlxcel_core::eval(&model.forward_row(&ids, None, &mut caches, None));
        let offset = consumed as i32 + 1;
        let want = round_up(offset, LATENT_STEP);
        // Layer 1 runs its own indexer, layer 3 shares its selection.
        for layer in [1, 3] {
            let cache = sparse(&caches[layer]);
            assert_eq!(cache.offset, offset);
            assert_eq!(
                cache.latent.capacity(),
                want,
                "layer {layer} latent capacity at offset {offset}"
            );
            assert!(cache.latent.marker.is_some(), "own write recorded");
        }
        // The pooled keys grow one pool step (a latent step of tokens) at a
        // time, once a complete pool no longer fits.
        let step = pool_step(kpool);
        let pools = offset / kpool;
        assert_eq!(
            sparse(&caches[1]).pooled.capacity(),
            round_up(pools, step).max(step),
            "pooled capacity at offset {offset}"
        );
    }
}

#[test]
fn decode_across_a_latent_step_matches_prefill() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _rt = crate::initialize_runtime();
    let model = load_model();
    let total = LATENT_STEP as usize + 24;
    let split = LATENT_STEP as usize - 8;
    let tokens = long_tokens(total);

    let mut caches = model.fresh_caches();
    let ids = mlxcel_core::from_slice_i32(&tokens, &[1, total as i32]);
    let full = to_f32(&model.forward_row(&ids, None, &mut caches, None));

    let mut caches = model.fresh_caches();
    let ids = mlxcel_core::from_slice_i32(&tokens[..split], &[1, split as i32]);
    let mut rows = to_f32(&model.forward_row(&ids, None, &mut caches, Some(split - 1)));
    for &tok in &tokens[split..total - 1] {
        let ids = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        rows.extend(to_f32(&model.forward_row(&ids, None, &mut caches, None)));
    }
    let want = &full[(split - 1) * VOCAB..(total - 1) * VOCAB];
    let diff = max_abs_diff(&rows, want);
    assert!(diff < TOLERANCE, "decode across a step boundary: {diff}");
}

#[test]
fn layer_state_keeps_the_buffer_and_counts_it_once() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _rt = crate::initialize_runtime();
    let model = load_model();
    let (prompt, decode) = prompt_tokens();
    let mut state = model.make_layer_state().expect("layer state");
    let ids = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
    let request = mlxcel_core::cache::LayerStateForward::tokens(&ids);
    mlxcel_core::eval(
        &model
            .forward_layer_state(&request, &mut [&mut state])
            .expect("prefill"),
    );
    for &tok in &decode {
        let ids = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        let request = mlxcel_core::cache::LayerStateForward::tokens(&ids);
        mlxcel_core::eval(
            &model
                .forward_layer_state(&request, &mut [&mut state])
                .expect("decode"),
        );
    }
    let rec = state[1].as_recurrent().expect("recurrent");
    let latent = rec.get(SPARSE_FULL_SLOTS[0]).expect("latent");
    assert_eq!(mlxcel_core::array_shape(latent)[1], LATENT_STEP);
    let pooled = rec.get(SPARSE_FULL_SLOTS[3]).expect("pooled");
    let kpool = text_config().index_kpool as i32;
    assert_eq!(mlxcel_core::array_shape(pooled)[1], pool_step(kpool));
    // The in-place proof is a second handle, not state: bytes count the slots.
    let slots: usize = rec
        .slots()
        .filter_map(|(_, t)| t)
        .map(mlxcel_core::array_nbytes)
        .sum();
    assert_eq!(rec.nbytes(), slots);
}

#[test]
fn a_state_whose_offset_outruns_its_buffer_is_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _rt = crate::initialize_runtime();
    let model = load_model();
    let (prompt, _) = prompt_tokens();
    let mut state = model.make_layer_state().expect("layer state");
    let ids = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
    let request = mlxcel_core::cache::LayerStateForward::tokens(&ids);
    mlxcel_core::eval(
        &model
            .forward_layer_state(&request, &mut [&mut state])
            .expect("prefill"),
    );
    // A restored state that claims more tokens than its latent holds would
    // append past the buffer; the forward must refuse it, not panic.
    let rec = state[1].as_recurrent_mut().expect("recurrent");
    let capacity = mlxcel_core::array_shape(rec.get(SPARSE_FULL_SLOTS[0]).expect("latent"))[1];
    rec.offset = capacity + 1;
    let ids = mlxcel_core::from_slice_i32(&[prompt[0]], &[1, 1]);
    let request = mlxcel_core::cache::LayerStateForward::tokens(&ids);
    let err = model
        .forward_layer_state(&request, &mut [&mut state])
        .err()
        .expect("an overrun state is refused");
    assert!(err.contains("rows, its offset needs"), "{err}");
    // The refused state keeps its tensors.
    let rec = state[1].as_recurrent().expect("recurrent");
    assert!(rec.get(SPARSE_FULL_SLOTS[0]).is_some(), "latent kept");
}

/// The fixture model with every weight cast to bf16, so its activations (and
/// the keys the indexer pools) are bf16 like a released checkpoint's weights.
fn load_bf16_model() -> Glm5NextModel {
    let mut config = text_config();
    let cpu = !mlxcel_core::default_device_is_gpu();
    // CPU gather_mm cannot run bf16 routed experts. Use each MoE layer's
    // own shared MLP as its dense FFN, leaving attention and pooling intact.
    if cpu {
        config.mlp_layer_types = Some(vec!["dense".into(); config.num_hidden_layers]);
    }
    let weights = sanitized_fixture_weights()
        .into_iter()
        .map(|(name, w)| {
            let name = if cpu {
                name.replace(".mlp.shared_experts.", ".mlp.")
            } else {
                name
            };
            (name, mlxcel_core::astype(&w, dtype::BFLOAT16))
        })
        .collect();
    Glm5NextModel::from_weights(&weights, &config).expect("load bf16 model")
}

/// Issue #3895: scoring reads the pools in float32, so a bf16 buffer was cast
/// whole on every decode token. Only the new pools are cast now.
#[test]
fn pooled_keys_are_stored_in_float32() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _rt = crate::initialize_runtime();
    let model = load_bf16_model();
    let kpool = text_config().index_kpool as i32;
    // One pool short of the first buffer step, so the decode below crosses a
    // growth of the pooled buffer as well as in-place appends.
    let prompt = LATENT_STEP - 2 * kpool;
    let tokens = long_tokens((prompt + 4 * kpool) as usize);
    let mut state = model.make_layer_state().expect("layer state");
    let mut consumed = 0;
    let mut steps = vec![prompt];
    steps.extend(std::iter::repeat_n(1, 4 * kpool as usize));
    for step in steps {
        let next = &tokens[consumed as usize..(consumed + step) as usize];
        let ids = mlxcel_core::from_slice_i32(next, &[1, step]);
        let request = mlxcel_core::cache::LayerStateForward::tokens(&ids);
        mlxcel_core::eval(
            &model
                .forward_layer_state(&request, &mut [&mut state])
                .expect("forward"),
        );
        consumed += step;
        let rec = state[1].as_recurrent().expect("recurrent");
        let dtype_of = |slot: usize| {
            rec.get(SPARSE_FULL_SLOTS[slot])
                .map(mlxcel_core::array_dtype)
        };
        assert_eq!(dtype_of(0), Some(dtype::BFLOAT16), "latent at {consumed}");
        assert_eq!(dtype_of(3), Some(dtype::FLOAT32), "pooled at {consumed}");
        // The pending rows stay in the activation dtype.
        if consumed % kpool != 0 {
            assert_eq!(dtype_of(1), Some(dtype::BFLOAT16), "keys at {consumed}");
            assert_eq!(dtype_of(2), Some(dtype::BFLOAT16), "gates at {consumed}");
        }
    }
    let rec = state[1].as_recurrent().expect("recurrent");
    let pooled = rec.get(SPARSE_FULL_SLOTS[3]).expect("pooled");
    let capacity = mlxcel_core::array_shape(pooled)[1];
    assert!(capacity > pool_step(kpool), "the buffer grew: {capacity}");
    // Widened after the bf16 reduction, so scoring sees the values it did
    // when the buffer itself was bf16.
    let rounded = to_f32(&mlxcel_core::astype(pooled, dtype::BFLOAT16));
    assert_eq!(to_f32(pooled), rounded, "pools keep their bf16 values");
    assert!(rounded.iter().any(|v| *v != 0.0), "pools were written");
}

/// Issue #3953: the standard Metal gated-delta kernel stores the recurrent
/// state in the dtype of `q`, so a bf16-activation checkpoint leaves every KDA
/// layer's `ssm` slot bf16 after prefill and decode. The conv window follows
/// the activation dtype too. The ops fallback (CUDA, CPU) keeps the state in
/// float32, so this pins only what the Metal kernel does.
#[test]
fn kda_state_stays_in_the_activation_dtype_on_metal() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _rt = crate::initialize_runtime();
    if !mlxcel_core::gated_delta_kernel_available() {
        // Without the Metal kernel the ops fallback stores the state in
        // float32 by design; there is nothing to pin here.
        return;
    }
    let model = load_bf16_model();
    let (prompt, decode) = prompt_tokens();
    let mut state = model.make_layer_state().expect("layer state");
    let ids = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
    let request = mlxcel_core::cache::LayerStateForward::tokens(&ids);
    mlxcel_core::eval(
        &model
            .forward_layer_state(&request, &mut [&mut state])
            .expect("prefill"),
    );
    let ids = mlxcel_core::from_slice_i32(&[decode[0]], &[1, 1]);
    let request = mlxcel_core::cache::LayerStateForward::tokens(&ids);
    mlxcel_core::eval(
        &model
            .forward_layer_state(&request, &mut [&mut state])
            .expect("decode"),
    );
    let mut kda_layers = 0;
    for (layer, mixer) in state.iter().zip(model.mixers.iter()) {
        if !matches!(mixer, super::Glm5NextMixer::Linear) {
            continue;
        }
        kda_layers += 1;
        let rec = layer.as_recurrent().expect("recurrent");
        assert_eq!(
            rec.get(super::LINEAR_SLOTS[1])
                .map(mlxcel_core::array_dtype),
            Some(dtype::BFLOAT16),
            "ssm dtype"
        );
        assert_eq!(
            rec.get(super::LINEAR_SLOTS[0])
                .map(mlxcel_core::array_dtype),
            Some(dtype::BFLOAT16),
            "conv dtype"
        );
    }
    assert_eq!(kda_layers, 2, "the fixture has two KDA layers");
}
