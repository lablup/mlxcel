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

//! Regression tests for Mamba conv_state contiguous fix.

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{dtype, generate::ModelStateSnapshot, utils::slice_axis};

use crate::models::ssm_a::ssm_a_from_log;

/// Simulate 50 decode steps of conv-state update and assert the stored shape
/// stays at [B=1, k-1=3, channels=4] regardless of how many steps we run.
///
/// Before the fix, each step would store a slice that aliased the growing
/// `padded_input` (= concat(prev_state, new_token)) accumulation graph, so the
/// effective live allocation grew linearly with step count.  After the fix,
/// contiguous() materializes a compact [1, 3, 4] buffer each time.
#[test]
#[ignore = "requires serial MLX execution"]
fn mamba_conv_state_shape_plateaus_after_50_steps() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let batch = 1i32;
    let channels = 4i32;
    let k = 4usize; // conv_kernel_size
    let n_keep = (k - 1) as i32; // = 3
    let expected_shape = vec![batch, n_keep, channels];

    // Initial conv_state: zeros [1, k-1, channels]
    let mut conv_state =
        mlxcel_core::zeros(&[batch, n_keep, channels], mlxcel_core::dtype::FLOAT32);

    for _step in 0..50 {
        // Simulate: new single-token input [1, 1, channels]
        let new_token = mlxcel_core::zeros(&[batch, 1, channels], mlxcel_core::dtype::FLOAT32);

        // Build padded_input = concat(conv_state, new_token, axis=1) -> [1, k, channels]
        let padded_input = mlxcel_core::concatenate(&conv_state, &new_token, 1);

        let padded_shape = mlxcel_core::array_shape(&padded_input);
        let len = padded_shape[1] as usize;

        // Apply the fixed conv-state update: slice then contiguous
        let tail = slice_axis(&padded_input, 1, (len - (k - 1)) as i32, len as i32);
        conv_state = mlxcel_core::contiguous(&tail, false);

        // Materialize so shape reflects the actual allocation
        mlxcel_core::eval(&conv_state);

        let shape = mlxcel_core::array_shape(&conv_state);
        assert_eq!(
            shape, expected_shape,
            "step {_step}: conv_state shape {shape:?} != expected {expected_shape:?}"
        );
    }
}

/// Verify that MambaCache::new() starts with no conv_state.
#[test]
fn mamba_cache_new_has_no_state() {
    let cache = super::MambaCache::new();
    assert!(cache.conv_state.is_none());
    assert!(cache.ssm_state.is_none());
}

/// Verify that MambaCache::default() starts with no conv_state.
#[test]
fn mamba_cache_default_has_no_state() {
    let cache = super::MambaCache::default();
    assert!(cache.conv_state.is_none());
    assert!(cache.ssm_state.is_none());
}

#[test]
fn mamba_cache_snapshot_restore_round_trips_state_shapes() {
    let mut cache = super::MambaCache::new();
    cache.conv_state = Some(mlxcel_core::zeros(&[1, 3, 4], dtype::FLOAT32));
    cache.ssm_state = Some(mlxcel_core::zeros(&[1, 2, 4, 8], dtype::FLOAT32));

    let mut snapshot = ModelStateSnapshot::new("mamba", 7);
    cache.snapshot_into(&mut snapshot, "layer0");

    let mut restored = super::MambaCache::new();
    restored.restore_from(&snapshot, "layer0");

    let conv = restored
        .conv_state
        .as_ref()
        .and_then(|a| a.as_ref())
        .expect("conv_state restored");
    let ssm = restored
        .ssm_state
        .as_ref()
        .and_then(|a| a.as_ref())
        .expect("ssm_state restored");
    assert_eq!(mlxcel_core::array_shape(conv), vec![1, 3, 4]);
    assert_eq!(mlxcel_core::array_shape(ssm), vec![1, 2, 4, 8]);
}

/// The settings of `state-spaces/mamba-130m-hf`'s `config.json` that
/// `MambaConfig` reads. A Hugging Face `MambaConfig` writes three of them under
/// both of their names.
fn hugging_face_config() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["MambaForCausalLM"],
        "bos_token_id": 0,
        "conv_kernel": 4,
        "d_inner": 1536,
        "d_model": 768,
        "eos_token_id": 0,
        "expand": 2,
        "hidden_size": 768,
        "intermediate_size": 1536,
        "model_type": "mamba",
        "n_layer": 24,
        "num_hidden_layers": 24,
        "state_size": 16,
        "time_step_rank": 48,
        "use_bias": false,
        "use_conv_bias": true,
        "vocab_size": 50280
    })
}

#[test]
fn a_config_that_names_a_setting_both_ways_parses() {
    // The derive with aliases this replaced refused it: "duplicate field
    // `hidden_size`", for every `*-hf` Mamba checkpoint.
    let config: super::MambaConfig = serde_json::from_value(hugging_face_config()).unwrap();
    assert_eq!(config.model_type, "mamba");
    assert_eq!(config.vocab_size, 50280);
    assert_eq!(config.hidden_size, 768);
    assert_eq!(config.intermediate_size, 1536);
    assert_eq!(config.state_size, 16);
    assert_eq!(config.num_hidden_layers, 24);
    assert_eq!(config.conv_kernel, 4);
    assert_eq!(config.time_step_rank, 48);
    assert!(!config.use_bias);
    assert!(config.use_conv_bias);
    assert!(config.tie_word_embeddings);
    assert!(config.quantization.is_none());

    // The same text through `from_str`, which is how a checkpoint is read.
    let text = serde_json::to_string(&hugging_face_config()).unwrap();
    let from_text: super::MambaConfig = serde_json::from_str(&text).unwrap();
    assert_eq!(from_text.hidden_size, 768);
}

#[test]
fn the_hugging_face_name_wins_when_the_two_disagree() {
    // `state-spaces/mamba-370m-hf`: `d_inner` 160 beside `intermediate_size`
    // 2048. The weights are 2048 wide, and transformers reads that name.
    let mut raw = hugging_face_config();
    raw["d_model"] = 1024.into();
    raw["hidden_size"] = 1024.into();
    raw["d_inner"] = 160.into();
    raw["intermediate_size"] = 2048.into();
    raw["n_layer"] = 48.into();
    raw["num_hidden_layers"] = 48.into();
    let config: super::MambaConfig = serde_json::from_value(raw).unwrap();
    assert_eq!(config.hidden_size, 1024);
    assert_eq!(config.intermediate_size, 2048);
    assert_eq!(config.num_hidden_layers, 48);
}

#[test]
fn the_original_spellings_alone_still_parse() {
    let mut config: super::MambaConfig = serde_json::from_value(serde_json::json!({
        "model_type": "mamba",
        "vocab_size": 50280,
        "d_model": 768,
        "d_inner": 1536,
        "d_state": 16,
        "n_layers": 24,
        "d_conv": 4,
        "bias": true,
        "conv_bias": false,
        "time_step_rank": "auto"
    }))
    .unwrap();
    assert_eq!(config.hidden_size, 768);
    assert_eq!(config.intermediate_size, 1536);
    assert_eq!(config.state_size, 16);
    assert_eq!(config.num_hidden_layers, 24);
    assert_eq!(config.conv_kernel, 4);
    assert!(config.use_bias);
    assert!(!config.use_conv_bias);
    // "auto" is resolved from the width.
    assert_eq!(config.time_step_rank, 0);
    config.compute_time_step_rank();
    assert_eq!(config.time_step_rank, 48);
    assert!((config.mixer_rms_eps - 1e-6).abs() < f32::EPSILON);
    assert!((config.rms_norm_eps - 1e-5).abs() < f32::EPSILON);
    assert!(!config.use_bcdt_rms);
}

#[test]
fn a_config_error_names_the_setting() {
    let parse = |edit: fn(&mut serde_json::Value)| {
        let mut raw = hugging_face_config();
        edit(&mut raw);
        serde_json::from_value::<super::MambaConfig>(raw)
            .expect_err("the config must be refused")
            .to_string()
    };
    // A setting absent under every spelling: the Hugging Face name is reported.
    let error = parse(|raw| {
        let object = raw.as_object_mut().unwrap();
        object.remove("hidden_size");
        object.remove("d_model");
    });
    assert!(error.contains("missing field `hidden_size`"), "{error}");
    let error = parse(|raw| raw["time_step_rank"] = "wide".into());
    assert!(error.contains("invalid time_step_rank: wide"), "{error}");
    let error = parse(|raw| raw["hidden_size"] = "wide".into());
    assert!(error.contains("`hidden_size`"), "{error}");
    let error = serde_json::from_value::<super::MambaConfig>(serde_json::json!([1, 2]))
        .expect_err("an array is not a config")
        .to_string();
    assert!(error.contains("a Mamba config is a JSON object"), "{error}");
}

/// The config every embedding-load test below shares.
///
/// `num_hidden_layers: 0` plus tied embeddings reduces the load to the
/// embedding table and the final norm, so an honest case loads all the way
/// through rather than stopping at an unrelated missing weight. `vocab_size`
/// and `hidden_size` are both 8, which is the width every fixture geometry
/// below is sized against.
fn embedding_config(group_size: i32, bits: i32) -> super::MambaConfig {
    serde_json::from_value(serde_json::json!({
        "model_type": "mamba",
        "vocab_size": 8,
        "hidden_size": 8,
        "intermediate_size": 16,
        "state_size": 4,
        "num_hidden_layers": 0,
        "conv_kernel": 4,
        "time_step_rank": 1,
        "tie_word_embeddings": true,
        "quantization": { "group_size": group_size, "bits": bits },
    }))
    .expect("test config must parse")
}

/// The final norm, the only non-embedding weight a `num_hidden_layers: 0` load
/// still asks for.
fn embedding_test_base_weights() -> WeightMap {
    let mut weights = WeightMap::new();
    weights.insert(
        "backbone.norm_f.weight".to_string(),
        mlxcel_core::from_slice_f32(&[1.0; 8], &[8]),
    );
    weights
}

/// Affine 4-bit table under `prefix`, honest at `embedding_config(8, 4)`:
/// packed_in * 32 == bits * groups * gs, i.e. 1 * 32 == 4 * 1 * 8, and the
/// dequantized width scales.shape(-1) * group_size == 8 == hidden_size. The
/// table is [vocab, packed_in].
fn affine_embedding_weights(prefix: &str) -> WeightMap {
    let mut weights = embedding_test_base_weights();
    weights.insert(
        format!("{prefix}.weight"),
        mlxcel_core::from_slice_u32(&[0; 8], &[8, 1]),
    );
    weights.insert(
        format!("{prefix}.scales"),
        mlxcel_core::from_slice_f32(&[1.0; 8], &[8, 1]),
    );
    weights.insert(
        format!("{prefix}.biases"),
        mlxcel_core::from_slice_f32(&[0.0; 8], &[8, 1]),
    );
    weights
}

/// Block-float table under `prefix`: `.scales` and no `.biases`, which is what
/// an mxfp4 / nvfp4 / mxfp8 export ships. `packed_in` is the stored width, so
/// the dequantized width is packed_in * 32 / bits and must come out at
/// hidden_size (8) for the declared bits.
fn block_float_embedding_weights(prefix: &str, packed_in: i32) -> WeightMap {
    let mut weights = embedding_test_base_weights();
    let elems = 8 * packed_in as usize;
    weights.insert(
        format!("{prefix}.weight"),
        mlxcel_core::from_slice_u32(&vec![0; elems], &[8, packed_in]),
    );
    weights.insert(
        format!("{prefix}.scales"),
        // uint8, as MLX stores block-float scales: the loader refuses any
        // other dtype on a bias-free table (issue #4119). One group per packed
        // word keeps the word / group ratio off the 2 / 4 / 8 that would name
        // a layout, so the declared pair decides the mode.
        mlxcel_core::zeros(&[8, packed_in], mlxcel_core::dtype::UINT8),
    );
    weights
}

/// Mamba reaches `QuantizedEmbedding` through `UnifiedEmbedding::from_weights`,
/// and therefore through `reconcile_quantization_layout`. Before issue #958 it
/// hand-built the layer and stored the declared pair verbatim; the pair was then
/// divided by inside `quantized_embedding` at the first token, which crosses the
/// cxx bridge as `UniquePtr<MlxArray>` rather than `Result` and therefore aborts
/// the process instead of failing the load.
///
/// This drives the real `MambaModel::from_weights` rather than the pure bounds
/// helper, so the guard is exercised where a checkpoint actually reaches it. The
/// assertions are on the load result and no forward pass is run, so a regression
/// fails cleanly here rather than aborting the test binary.
#[test]
fn mamba_rejects_quantization_params_that_would_abort_the_embedding_lookup() {
    use super::MambaModel;

    // Positive control first, so a guard that rejects everything quantized
    // cannot pass this test.
    MambaModel::from_weights(
        embedding_config(8, 4),
        affine_embedding_weights("backbone.embeddings"),
    )
    .expect("an honest affine pair must still load a quantized Mamba embedding");

    for (group_size, bits, field) in crate::models::switch_layers::HOSTILE_QUANT_PARAMS {
        let err = MambaModel::from_weights(
            embedding_config(group_size, bits),
            affine_embedding_weights("backbone.embeddings"),
        )
        .err()
        .unwrap_or_else(|| {
            panic!("Mamba must reject group_size {group_size} / bits {bits} at load")
        })
        .to_string();
        assert!(err.contains(field), "unhelpful error: {err}");
    }

    // A float embedding table carries no packing, so the params are irrelevant
    // there and must not be enforced. It has to be a genuine [vocab, hidden]
    // table rather than the packed one with its scales stripped, because the
    // shared table guard now checks the width of a non-quantized table against
    // hidden_size (see `mamba_rejects_an_embedding_table_narrower_than_hidden_size`).
    let mut regular = embedding_test_base_weights();
    regular.insert(
        "backbone.embeddings.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0; 64], &[8, 8]),
    );
    MambaModel::from_weights(embedding_config(0, 0), regular)
        .expect("a float embedding table must not be gated on quantization params");
}

fn batching_model() -> crate::models::pooled_model::Pooled<super::MambaModel> {
    use crate::models::embedding_test_support::Rng;

    let config = serde_json::from_value(serde_json::json!({
        "model_type": "mamba",
        "vocab_size": 16,
        "hidden_size": 8,
        "intermediate_size": 16,
        "state_size": 4,
        "num_hidden_layers": 2,
        "conv_kernel": 4,
        "use_bias": false,
        "use_conv_bias": false,
        "time_step_rank": 1,
        "tie_word_embeddings": true
    }))
    .expect("synthetic Mamba config");
    let mut weights = WeightMap::new();
    let mut rng = Rng::new(2573);
    rng.insert(&mut weights, "backbone.embeddings.weight", &[16, 8], 0.2);
    weights.insert(
        "backbone.norm_f.weight".into(),
        mlxcel_core::ones(&[8], dtype::FLOAT32),
    );
    for layer in 0..2 {
        let prefix = format!("backbone.layers.{layer}");
        weights.insert(
            format!("{prefix}.norm.weight"),
            mlxcel_core::ones(&[8], dtype::FLOAT32),
        );
        rng.insert(
            &mut weights,
            &format!("{prefix}.mixer.conv1d.weight"),
            &[16, 4, 1],
            0.1,
        );
        rng.insert(
            &mut weights,
            &format!("{prefix}.mixer.in_proj.weight"),
            &[32, 8],
            0.1,
        );
        rng.insert(
            &mut weights,
            &format!("{prefix}.mixer.x_proj.weight"),
            &[9, 16],
            0.1,
        );
        rng.insert(
            &mut weights,
            &format!("{prefix}.mixer.dt_proj.weight"),
            &[16, 1],
            0.1,
        );
        rng.insert(
            &mut weights,
            &format!("{prefix}.mixer.out_proj.weight"),
            &[8, 16],
            0.1,
        );
        weights.insert(
            format!("{prefix}.mixer.A_log"),
            mlxcel_core::zeros(&[16, 4], dtype::FLOAT32),
        );
        weights.insert(
            format!("{prefix}.mixer.D"),
            mlxcel_core::ones(&[16], dtype::FLOAT32),
        );
    }
    crate::models::pooled_model::Pooled::new(
        super::MambaModel::from_weights(config, weights).expect("synthetic Mamba model"),
    )
}

#[test]
fn mamba_model_owned_native_batched_decode() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::batched_decode_harness::assert_model_owned_multistep_with_paged_lengths(
        batching_model,
        &[0, 0],
    );
}

#[test]
fn mamba_fresh_mixed_and_b1_transition_match_solo_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::batched_decode_harness::assert_model_owned_fresh_mixed_and_transition(
        batching_model,
    );
}

/// Issue #976: a block-float embedding carries `.scales` and no `.biases`, and
/// must still load as quantized.
///
/// Affine stores zero points; mxfp4 / nvfp4 / mxfp8 do not, which is what
/// `infer_quantization_mode` keys on. The old gate required both planes, so a
/// block-float table fell to `Embedding::new` over the raw packed uint32 tensor,
/// whose lookup is a bare `take` with no dequantization: the result is a uint32
/// array whose last axis is the packed width rather than hidden_size.
///
/// The assertion is that the load succeeds, not that the variant is `Quantized`:
/// `MambaModel::embeddings` is private and this is a sibling module, and a
/// forward pass on a regressed load aborts the test binary rather than failing
/// it. The shared table guard supplies the observable instead, because a
/// regression stores a [8, packed_in] table as non-quantized and the guard
/// rejects a non-quantized width that is not hidden_size.
#[test]
fn mamba_loads_a_block_float_embedding_as_quantized() {
    use super::MambaModel;

    // mxfp4: infer_quantization_mode(false, 8, 4) == "mxfp4", dequantized width
    // packed_in * 32 / bits == 1 * 8 == 8 == hidden_size.
    MambaModel::from_weights(
        embedding_config(8, 4),
        block_float_embedding_weights("backbone.embeddings", 1),
    )
    .expect("an mxfp4 embedding (scales, no biases) must load as quantized");

    // mxfp8: bits 8 picks the mode, and 8-bit packing doubles the stored width
    // for the same dequantized 8, so packed_in is 2 here.
    MambaModel::from_weights(
        embedding_config(8, 8),
        block_float_embedding_weights("backbone.embeddings", 2),
    )
    .expect("an mxfp8 embedding (scales, no biases) must load as quantized");
}

/// The embedding prefix is checkpoint-dependent: `backbone.embeddings` in the
/// original mamba export, `model.embed_tokens` in the transformers conversion.
/// Resolving it is the only reason this cannot pass a fixed prefix to the shared
/// loader, so both spellings must reach the same code path, and a checkpoint
/// carrying neither must say so naming both.
#[test]
fn mamba_resolves_both_embedding_prefix_spellings() {
    use super::MambaModel;

    MambaModel::from_weights(
        embedding_config(8, 4),
        affine_embedding_weights("model.embed_tokens"),
    )
    .expect("the transformers spelling must load an affine embedding");
    MambaModel::from_weights(
        embedding_config(8, 4),
        block_float_embedding_weights("model.embed_tokens", 1),
    )
    .expect("the transformers spelling must load a block-float embedding");

    let err = MambaModel::from_weights(embedding_config(8, 4), embedding_test_base_weights())
        .err()
        .expect("a checkpoint with no embedding table at all must fail the load")
        .to_string();
    assert!(err.contains("backbone.embeddings.weight"), "{err}");
    assert!(err.contains("model.embed_tokens.weight"), "{err}");
}

/// The shared `validate_embedding_table` guard is new for this family. A
/// non-quantized table whose width is not the model width feeds a wrong-width
/// hidden state into the first norm, which throws inside MLX and crosses the cxx
/// bridge as an uncatchable abort rather than a load error, so it has to be
/// caught here. The message names the config field the reader will find in their
/// `config.json`.
#[test]
fn mamba_rejects_an_embedding_table_narrower_than_hidden_size() {
    use super::MambaModel;

    let mut narrow = embedding_test_base_weights();
    narrow.insert(
        "backbone.embeddings.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0; 8], &[8, 1]),
    );
    let err = MambaModel::from_weights(embedding_config(0, 0), narrow)
        .err()
        .expect("a float embedding table narrower than hidden_size must fail the load")
        .to_string();
    assert!(err.contains("hidden_size"), "unhelpful error: {err}");
}

/// The test above exercises the guard's width clause; this one exercises its
/// row-count clause, `claimed_rows > rows`. Token ids are bounded by
/// `vocab_size`, not by the rows actually present in the table, and MLX's
/// embedding gather wraps a negative index but performs no range check on a
/// positive one, so a config that overstates `vocab_size` turns an ordinary
/// prompt into an out-of-bounds read whose result reaches the logits rather
/// than faulting. It is also the one place a caller can silently mis-wire the
/// shared guard by passing the wrong config field into the `claimed_rows`
/// slot, so this pins Mamba to `config.vocab_size` specifically, not merely
/// to some `usize` that happens to be lying around.
#[test]
fn mamba_rejects_a_config_that_overstates_vocab_size() {
    use super::MambaModel;

    let mut narrow = embedding_test_base_weights();
    narrow.insert(
        "backbone.embeddings.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0; 24], &[3, 8]),
    );
    let err = MambaModel::from_weights(embedding_config(0, 0), narrow)
        .err()
        .expect("a config that overstates the embeddings table must fail the load")
        .to_string();
    assert!(err.contains("vocab_size"), "unhelpful error: {err}");

    // The other direction is safe: a table padded with more rows than
    // vocab_size keeps the bound inside it.
    let mut padded = embedding_test_base_weights();
    padded.insert(
        "backbone.embeddings.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0; 512], &[64, 8]),
    );
    MambaModel::from_weights(embedding_config(0, 0), padded)
        .expect("a table with more rows than vocab_size must still load");
}

/// Build a `MambaBlock` with minimal, functionally-inert projections so tests
/// can drive `mixer_norm` directly without a full checkpoint. Only
/// `use_bcdt_rms` and `mixer_rms_eps` matter for the assertions below; the
/// remaining fields exist only to satisfy `MambaBlock`'s shape and type
/// contract and are never read by `mixer_norm`.
fn tiny_mamba_block(use_bcdt_rms: bool, mixer_rms_eps: f32) -> super::MambaBlock {
    use mlxcel_core::layers::{Linear, UnifiedLinear};

    let hidden_size = 4usize;
    let intermediate_size = 8usize;
    let state_size = 2usize;
    let time_step_rank = 2usize;
    let conv_kernel_size = 4usize;

    let conv_weight = mlxcel_core::zeros(
        &[intermediate_size as i32, 1, conv_kernel_size as i32],
        dtype::FLOAT32,
    );
    let in_proj = UnifiedLinear::Regular(Linear::new(
        mlxcel_core::zeros(
            &[(2 * intermediate_size) as i32, hidden_size as i32],
            dtype::FLOAT32,
        ),
        None,
    ));
    let x_proj_out = (time_step_rank + 2 * state_size) as i32;
    let x_proj = UnifiedLinear::Regular(Linear::new(
        mlxcel_core::zeros(&[x_proj_out, intermediate_size as i32], dtype::FLOAT32),
        None,
    ));
    let dt_proj = UnifiedLinear::Regular(Linear::new(
        mlxcel_core::zeros(
            &[intermediate_size as i32, time_step_rank as i32],
            dtype::FLOAT32,
        ),
        Some(mlxcel_core::zeros(
            &[intermediate_size as i32],
            dtype::FLOAT32,
        )),
    ));
    let out_proj = UnifiedLinear::Regular(Linear::new(
        mlxcel_core::zeros(
            &[hidden_size as i32, intermediate_size as i32],
            dtype::FLOAT32,
        ),
        None,
    ));
    let a_log = mlxcel_core::zeros(
        &[intermediate_size as i32, state_size as i32],
        dtype::FLOAT32,
    );
    let d_param = mlxcel_core::zeros(&[intermediate_size as i32], dtype::FLOAT32);

    super::MambaBlock {
        hidden_size,
        intermediate_size,
        state_size,
        conv_kernel_size,
        time_step_rank,
        use_bcdt_rms,
        mixer_rms_eps,
        conv_weight,
        conv_bias: None,
        in_proj,
        x_proj,
        dt_proj,
        out_proj,
        a: ssm_a_from_log(&a_log),
        d_param,
    }
}

/// Issue #1333: `ssm_step` used to run `mixer_norm(mixer_norm(x))`, applying
/// the weight-less RMS norm twice per tensor. This pins the fix at the
/// `mixer_norm` boundary: the block must return exactly what a single call to
/// the bridge's `fast_rms_norm_no_weight` produces, and that value must be
/// bit-distinct from what a second application on top of it would give. The
/// double application is numerically close to a no-op (a `1/sqrt(1+eps)`
/// rescale), so `array_equal` (exact, not tolerance-based) is what actually
/// distinguishes "once" from "twice" here; a tolerance check would be too
/// loose to catch a regression back to the double call.
#[test]
fn mamba_mixer_norm_applies_the_bridge_norm_exactly_once() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let eps = 1e-6f32;
    let block = tiny_mamba_block(true, eps);
    let x = mlxcel_core::from_slice_f32(&[3.0, 4.0, -2.0, 1.0], &[1, 4]);

    let once = block.mixer_norm(&x);
    let single_bridge_call = mlxcel_core::fast_rms_norm_no_weight(&x, eps);
    let twice_bridge_call = mlxcel_core::fast_rms_norm_no_weight(&single_bridge_call, eps);

    let matches_single = mlxcel_core::array_equal(&once, &single_bridge_call, false);
    mlxcel_core::eval(&matches_single);
    assert!(
        mlxcel_core::item_bool(&matches_single),
        "mixer_norm must equal exactly one fast_rms_norm_no_weight call"
    );

    let matches_double = mlxcel_core::array_equal(&once, &twice_bridge_call, false);
    mlxcel_core::eval(&matches_double);
    assert!(
        !mlxcel_core::item_bool(&matches_double),
        "mixer_norm must NOT equal a second norm applied on top of the first \
         (this is the regression #1333 fixed: applying the norm twice)"
    );
}

/// With `use_bcdt_rms == false` (every non-falcon_mamba checkpoint),
/// `mixer_norm` must be a pass-through: `delta`, `B` and `C` are used
/// unnormalized, matching the Python reference's `if self.use_bcdt_rms:` gate.
#[test]
fn mamba_mixer_norm_is_identity_when_bcdt_rms_disabled() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let block = tiny_mamba_block(false, 1e-6);
    let x = mlxcel_core::from_slice_f32(&[3.0, 4.0, -2.0, 1.0], &[1, 4]);

    let out = block.mixer_norm(&x);
    let equal = mlxcel_core::array_equal(&out, &x, false);
    mlxcel_core::eval(&equal);
    assert!(
        mlxcel_core::item_bool(&equal),
        "mixer_norm must pass x through unchanged when use_bcdt_rms is false"
    );
}

fn varied(
    shape: &[i32],
    seed: u64,
    scale: f32,
    offset: f32,
) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let len: usize = shape.iter().map(|d| *d as usize).product();
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    let data: Vec<f32> = (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale + offset
        })
        .collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

/// A `MambaBlock` with seeded, position-dependent weights, so that a scan that
/// dropped or reordered steps would change its output.
fn varied_mamba_block(use_bcdt_rms: bool) -> super::MambaBlock {
    use mlxcel_core::layers::{Linear, UnifiedLinear};
    let (h, i, n, r, k) = (8usize, 16usize, 8usize, 4usize, 4usize);
    let lin = |out: usize, inp: usize, seed: u64| {
        UnifiedLinear::Regular(Linear::new(
            varied(&[out as i32, inp as i32], seed, 0.4, 0.0),
            None,
        ))
    };
    super::MambaBlock {
        hidden_size: h,
        intermediate_size: i,
        state_size: n,
        conv_kernel_size: k,
        time_step_rank: r,
        use_bcdt_rms,
        mixer_rms_eps: 1e-6,
        conv_weight: varied(&[i as i32, k as i32, 1], 1, 0.5, 0.0),
        conv_bias: Some(varied(&[i as i32], 2, 0.1, 0.0)),
        in_proj: lin(2 * i, h, 3),
        x_proj: lin(r + 2 * n, i, 4),
        dt_proj: UnifiedLinear::Regular(Linear::new(
            varied(&[i as i32, r as i32], 5, 0.4, 0.0),
            Some(varied(&[i as i32], 6, 0.2, -0.5)),
        )),
        out_proj: lin(h, i, 7),
        a: ssm_a_from_log(&varied(&[i as i32, n as i32], 8, 0.5, 0.0)),
        d_param: varied(&[i as i32], 9, 1.0, 0.0),
    }
}

fn rows(arr: &mlxcel_core::MlxArray) -> Vec<f32> {
    let a = mlxcel_core::astype(arr, dtype::FLOAT32);
    mlxcel_core::eval(&a);
    mlxcel_core::array_to_raw_bytes(&a)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Issue #2007: a multi-token forward through `MambaBlock` (the prefill path,
/// which on Metal and ROCm projects the whole sequence and runs the fused scan
/// kernel)
/// must give, row for row, what feeding the same inputs one token at a time
/// gives, fresh and continuing from an existing conv and SSM state, with and
/// without the Falcon-Mamba mixer norm.
#[test]
fn mamba_block_prefill_rows_match_token_by_token_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let h = 8usize;
    for use_bcdt_rms in [false, true] {
        for (warm, chunk) in [(0usize, 7usize), (3, 5)] {
            let total = warm + chunk;
            let x = varied(&[1, total as i32, h as i32], 20, 1.0, 0.0);
            let block = varied_mamba_block(use_bcdt_rms);

            let mut step_cache = super::MambaCache::new();
            let want: Vec<Vec<f32>> = (0..total)
                .map(|t| {
                    let xt = slice_axis(&x, 1, t as i32, t as i32 + 1);
                    rows(&block.forward(&xt, Some(&mut step_cache)))
                })
                .collect();

            let mut cache = super::MambaCache::new();
            if warm > 0 {
                let xw = slice_axis(&x, 1, 0, warm as i32);
                let _ = rows(&block.forward(&xw, Some(&mut cache)));
            }
            let xc = slice_axis(&x, 1, warm as i32, total as i32);
            let got = rows(&block.forward(&xc, Some(&mut cache)));
            assert_eq!(got.len(), chunk * h);
            for row in 0..chunk {
                let max = got[row * h..(row + 1) * h]
                    .iter()
                    .zip(&want[warm + row])
                    .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(
                    max < 1e-4,
                    "bcdt_rms {use_bcdt_rms} warm {warm} chunk {chunk} row {row}: max |diff| {max}"
                );
            }
        }
    }
}

/// Issue #2790: Mamba has no mode table and no KV at all. Its storage
/// report says so (every layer stateless) instead of returning `None`,
/// which made the server count the configured table as applied.
#[test]
fn mamba_reports_every_layer_stateless() {
    use mlxcel_core::generate::LanguageModel;
    let model = batching_model();
    let storage = model.kv_cache_storage_modes().expect("a storage report");
    assert_eq!(storage.len(), model.num_layers());
    assert!(storage.iter().all(Option::is_none), "{storage:?}");
}

/// A two-layer Mamba whose SSM parameters sit where `mamba-130m`'s do, stored
/// as bf16 and then put through the load-time bf16 -> f16 conversion Apple
/// Silicon applies (`convert_bf16_weights`), so the model is built from exactly
/// the f16 tensors `MambaModel::load` hands it there.
///
/// Channels 0..4 carry `A_log = 19.5` (the checkpoint's largest value; 1530
/// of its 589824 entries exceed `ln(65504) = 11.09`, the f16 limit for
/// `exp`), and channels 0..2 a `dt_proj` bias of -30, so their `softplus`
/// step is about 1e-13 and rounds to zero in f16, as a trained `dt_proj` bias
/// of -20.6 does on real activations.
fn f16_converted_model_with_overflowing_a_log() -> super::MambaModel {
    use crate::models::embedding_test_support::Rng;

    let (vocab, h, i, n, r, layers) = (16i32, 8i32, 16i32, 4i32, 1i32, 2usize);
    let config = serde_json::from_value(serde_json::json!({
        "model_type": "mamba",
        "vocab_size": vocab,
        "hidden_size": h,
        "intermediate_size": i,
        "state_size": n,
        "num_hidden_layers": layers,
        "conv_kernel": 4,
        "use_bias": false,
        "use_conv_bias": true,
        "time_step_rank": r,
        "tie_word_embeddings": true
    }))
    .expect("synthetic Mamba config");
    let mut weights = WeightMap::new();
    let mut rng = Rng::new(3046);
    rng.insert(&mut weights, "backbone.embeddings.weight", &[vocab, h], 0.5);
    weights.insert(
        "backbone.norm_f.weight".into(),
        mlxcel_core::ones(&[h], dtype::FLOAT32),
    );
    let a_log: Vec<f32> = (0..i * n)
        .map(|k| if k / n < 4 { 19.5 } else { 0.5 })
        .collect();
    let dt_bias: Vec<f32> = (0..i).map(|c| if c < 2 { -30.0 } else { 0.0 }).collect();
    for layer in 0..layers {
        let prefix = format!("backbone.layers.{layer}");
        weights.insert(
            format!("{prefix}.norm.weight"),
            mlxcel_core::ones(&[h], dtype::FLOAT32),
        );
        for (name, shape, scale) in [
            ("mixer.conv1d.weight", vec![i, 4, 1], 0.3),
            ("mixer.conv1d.bias", vec![i], 0.1),
            ("mixer.in_proj.weight", vec![2 * i, h], 0.3),
            ("mixer.x_proj.weight", vec![r + 2 * n, i], 0.3),
            ("mixer.dt_proj.weight", vec![i, r], 0.1),
            ("mixer.out_proj.weight", vec![h, i], 0.3),
            ("mixer.D", vec![i], 1.0),
        ] {
            rng.insert(&mut weights, &format!("{prefix}.{name}"), &shape, scale);
        }
        weights.insert(
            format!("{prefix}.mixer.A_log"),
            mlxcel_core::from_slice_f32(&a_log, &[i, n]),
        );
        weights.insert(
            format!("{prefix}.mixer.dt_proj.bias"),
            mlxcel_core::from_slice_f32(&dt_bias, &[i]),
        );
    }
    let keys: Vec<String> = weights.keys().cloned().collect();
    for key in keys {
        let bf16 = mlxcel_core::astype(&weights[&key], dtype::BFLOAT16);
        weights.insert(key, bf16);
    }
    assert!(
        crate::models::convert_bf16_weights(&mut weights),
        "every fixture tensor is bf16, so the conversion must run"
    );
    assert_eq!(
        mlxcel_core::array_dtype(&weights["backbone.layers.0.mixer.A_log"]),
        dtype::FLOAT16
    );
    super::MambaModel::from_weights(config, weights).expect("synthetic Mamba model")
}

/// Prefill four tokens, decode one, and return both logits rows.
fn prefill_and_decode_logits(model: &super::MambaModel) -> Vec<f32> {
    use mlxcel_core::generate::LanguageModel;
    let mut caches = LanguageModel::make_caches(model);
    let prompt = mlxcel_core::from_slice_i32(&[1, 5, 9, 3], &[1, 4]);
    let mut out = rows(&model.forward(&prompt, &mut caches, None));
    let next = mlxcel_core::from_slice_i32(&[7], &[1, 1]);
    out.extend(rows(&model.forward(&next, &mut caches, None)));
    out
}

/// Issue #3046: `mlx-community/mamba-130m-hf-bf16` loaded on Metal and then
/// generated nothing. Apple Silicon casts a bf16 checkpoint to f16 at load,
/// and `A = -exp(A_log)` was evaluated in that dtype, so every `A_log` above
/// 11.09 gave `A = -inf`; a channel whose f16 `softplus` step was zero then
/// computed `exp(0 * -inf) = NaN` for its decay, the NaN spread through the
/// state into every logit, and greedy sampling picked token 0, the EOS. `A` is
/// now computed from a float32 `A_log`. Both scans are checked: the fused
/// kernel the GPU takes and the per-step graph scan the CPU takes.
#[test]
fn mamba_f16_converted_bf16_checkpoint_produces_finite_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = f16_converted_model_with_overflowing_a_log();

    let gpu = prefill_and_decode_logits(&model);
    assert_eq!(gpu.len(), 5 * 16);
    assert!(
        gpu.iter().all(|v| v.is_finite()),
        "default-device logits must be finite: {gpu:?}"
    );

    let cpu = {
        let _cpu = mlxcel_core::streams::DefaultDeviceGuard::cpu();
        prefill_and_decode_logits(&model)
    };
    assert!(
        cpu.iter().all(|v| v.is_finite()),
        "CPU (graph scan) logits must be finite: {cpu:?}"
    );
    let max = crate::models::embedding_test_support::max_abs_diff(&gpu, &cpu);
    assert!(
        max < 5e-2,
        "fused and graph scans disagree: max |diff| {max}"
    );
}

/// `A` is computed in float32 whatever dtype `A_log` was loaded in, and keeps
/// the value an f16 `exp` cannot represent.
#[test]
fn mamba_ssm_a_is_float32_and_finite_for_an_f16_a_log() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let a_log = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&[0.0, 11.0, 19.5], &[1, 3]),
        dtype::FLOAT16,
    );
    let a = ssm_a_from_log(&a_log);
    assert_eq!(mlxcel_core::array_dtype(&a), dtype::FLOAT32);
    let got = rows(&a);
    let want = [-1.0f32, -(11.0f32.exp()), -(19.5f32.exp())];
    for (g, w) in got.iter().zip(want) {
        assert!(
            g.is_finite() && ((g - w) / w).abs() < 1e-6,
            "{got:?} vs {want:?}"
        );
    }
}

/// Issue #3125: the scan inputs an f16 Mamba builds (f16 activations and the
/// float32 `A` that `scan_a` keeps for f16, since f16 cannot hold `A`) are
/// ones the fused kernel accepts on every backend that has one, CUDA's
/// graph-exact port included, where it used to refuse the float32 `A`.
/// Mamba's own forward still takes the per-step graph scan on CUDA (see
/// `MambaBlock::forward`), so this pins the predicate, not the path.
#[test]
fn mamba_f16_scan_inputs_are_accepted_by_the_fused_kernel() {
    use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
    if !mlxcel_core::mamba1_scan_kernel_available()
        || !matches!(
            gpu_backend_kind(),
            GpuBackendKind::Metal | GpuBackendKind::Cuda | GpuBackendKind::Rocm
        )
    {
        return;
    }
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = f16_converted_model_with_overflowing_a_log();
    let mixer = &model.layers[0].mixer;
    let (i, n) = (mixer.intermediate_size as i32, mixer.state_size as i32);
    let f16 = |shape: &[i32]| mlxcel_core::full_f32(shape, 0.5, dtype::FLOAT16);
    let x = f16(&[1, 4, i]);
    let a = mixer.scan_a(&x);
    assert_eq!(mlxcel_core::array_dtype(&a), dtype::FLOAT32);
    assert_eq!(mlxcel_core::array_dtype(&mixer.d_param), dtype::FLOAT16);
    assert!(mlxcel_core::mamba1_scan_kernel_accepts(
        &x,
        &f16(&[1, 4, i]),
        &f16(&[1, 4, n]),
        &f16(&[1, 4, n]),
        &a,
        &mixer.d_param
    ));
}

// The prefill's last-row projection (#3070): the hook is taken and returns the
// full forward's row while the recurrent state still advances over every row.
crate::models::last_row_logits_harness::last_row_case!(mamba_last_row_logits, batching_model);
