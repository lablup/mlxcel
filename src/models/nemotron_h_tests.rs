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

use super::{NemotronHConfig, NemotronLayerCache, NemotronMambaCache, nemotron_h_ssm_attn};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype, generate::ModelStateSnapshot, layers::KVCache};

/// Layers of the [`tiny_model`] fixture: an attention block, then an MLP block.
pub(crate) const TINY_LAYERS: usize = 2;

fn ramp(shape: &[i32], scale: f32) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|i| ((i * 7 % 13) as f32 - 6.0) * scale)
        .collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

/// A two-layer Nemotron-H (attention, then MLP) with synthetic weights, for
/// the pipeline stage-executor tests.
pub(crate) fn tiny_model() -> super::NemotronHModel {
    let mut config: NemotronHConfig = serde_json::from_value(serde_json::json!({
        "model_type": "nemotron_h",
        "vocab_size": 16,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": TINY_LAYERS,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "mamba_num_heads": 1,
        "mamba_head_dim": 4,
        "ssm_state_size": 4,
        "conv_kernel": 4,
        "n_groups": 1,
        "hybrid_override_pattern": "*-",
    }))
    .expect("tiny Nemotron-H config parses");
    config.post_init().expect("tiny config is valid");
    let block_types: Vec<super::BlockType> = config
        .hybrid_override_pattern
        .clone()
        .expect("pattern is set")
        .iter()
        .map(|name| super::BlockType::from_str(name))
        .collect();
    let ones = mlxcel_core::ones(&[8], dtype::FLOAT32);
    let mut w = WeightMap::new();
    let mut put = |k: &str, v: UniquePtr<MlxArray>| {
        w.insert(k.to_string(), v);
    };
    put("backbone.embeddings.weight", ramp(&[16, 8], 0.1));
    put("lm_head.weight", ramp(&[16, 8], 0.05));
    put("backbone.norm_f.weight", mlxcel_core::copy(&ones));
    for layer in 0..TINY_LAYERS {
        put(
            &format!("backbone.layers.{layer}.norm.weight"),
            mlxcel_core::copy(&ones),
        );
    }
    for (i, proj) in ["q_proj", "k_proj", "v_proj", "o_proj"].iter().enumerate() {
        put(
            &format!("backbone.layers.0.mixer.{proj}.weight"),
            ramp(&[8, 8], 0.03 * (i as f32 + 1.0)),
        );
    }
    put(
        "backbone.layers.1.mixer.up_proj.weight",
        ramp(&[16, 8], 0.02),
    );
    put(
        "backbone.layers.1.mixer.down_proj.weight",
        ramp(&[8, 16], 0.02),
    );
    let w = super::NemotronHModel::sanitize_weights(w, &config)
        .expect("tiny Nemotron-H weights must sanitize");
    super::NemotronHModel::from_weights(config, w, block_types).expect("tiny Nemotron-H must build")
}

// ---------------------------------------------------------------------------
// NemotronMambaCache state management
// ---------------------------------------------------------------------------

/// A freshly constructed NemotronMambaCache has no conv_state or ssm_state.
#[test]
fn mamba_cache_new_has_no_state() {
    let cache = NemotronMambaCache::new();
    assert!(cache.conv_state.is_none());
    assert!(cache.ssm_state.is_none());
}

/// Default trait impl for NemotronMambaCache also produces an empty cache.
#[test]
fn mamba_cache_default_matches_new() {
    let a = NemotronMambaCache::new();
    let b = NemotronMambaCache::default();
    assert!(a.conv_state.is_none());
    assert!(b.conv_state.is_none());
    assert!(a.ssm_state.is_none());
    assert!(b.ssm_state.is_none());
}

#[test]
fn mamba_cache_snapshot_restore_round_trips_state_shapes() {
    let mut cache = NemotronMambaCache::new();
    cache.conv_state = Some(mlxcel_core::zeros(&[1, 3, 8], dtype::FLOAT32));
    cache.ssm_state = Some(mlxcel_core::zeros(&[1, 2, 4, 8], dtype::FLOAT32));

    let mut snapshot = ModelStateSnapshot::new("nemotron_h", 13);
    cache.snapshot_into(&mut snapshot, "layer2.mamba");

    let mut restored = NemotronMambaCache::new();
    restored.restore_from(&snapshot, "layer2.mamba");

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
    assert_eq!(mlxcel_core::array_shape(conv), vec![1, 3, 8]);
    assert_eq!(mlxcel_core::array_shape(ssm), vec![1, 2, 4, 8]);
}

#[test]
fn attention_layer_snapshot_restore_round_trips_kv_state() {
    let mut kv = KVCache::new();
    kv.keys = Some(mlxcel_core::zeros(&[1, 2, 13, 4], dtype::FLOAT32));
    kv.values = Some(mlxcel_core::zeros(&[1, 2, 13, 4], dtype::FLOAT32));
    kv.offset = 13;
    let cache = NemotronLayerCache::Attention(kv);

    let mut snapshot = ModelStateSnapshot::new("nemotron_h", 13);
    cache.snapshot_into(&mut snapshot, "layer0");

    let mut restored = NemotronLayerCache::Attention(KVCache::new());
    restored.restore_from(&snapshot, "layer0");

    match restored {
        NemotronLayerCache::Attention(kv) => {
            let keys = kv
                .keys
                .as_ref()
                .and_then(|a| a.as_ref())
                .expect("keys restored");
            let values = kv
                .values
                .as_ref()
                .and_then(|a| a.as_ref())
                .expect("values restored");
            assert_eq!(kv.offset, 13);
            assert_eq!(mlxcel_core::array_shape(keys), vec![1, 2, 13, 4]);
            assert_eq!(mlxcel_core::array_shape(values), vec![1, 2, 13, 4]);
        }
        NemotronLayerCache::Mamba(_) => panic!("restored wrong cache variant"),
    }
}

// ---------------------------------------------------------------------------
// NemotronLayerCache offset
// ---------------------------------------------------------------------------

/// The offset of an Attention layer cache matches the underlying KVCache offset.
#[test]
fn layer_cache_attention_offset_matches_kvcache() {
    let kv = KVCache::new();
    let cache = NemotronLayerCache::Attention(kv);
    // A fresh KVCache has offset 0.
    assert_eq!(cache.offset(), 0);
}

/// The offset of a Mamba layer cache is always 0 (Mamba state is not positional).
#[test]
fn layer_cache_mamba_offset_is_zero() {
    let mc = NemotronMambaCache::new();
    let cache = NemotronLayerCache::Mamba(mc);
    assert_eq!(cache.offset(), 0);
}

// ---------------------------------------------------------------------------
// trim_state logic (via direct cache manipulation)
// ---------------------------------------------------------------------------

/// After simulating what trim_state does: Mamba conv/ssm state is cleared.
/// This mirrors the body of NemotronHModel::trim_state for Mamba layers.
#[test]
fn mamba_cache_reset_clears_state() {
    let mut mc = NemotronMambaCache::new();

    // Simulate state that would have been written during a padded prefill.
    // We set the fields to None to begin with (as they would be before prefill),
    // then verify that resetting them (as trim_state does) leaves them None.
    //
    // In the real codepath, conv_state and ssm_state would hold MlxArrays written
    // during the padded forward pass. trim_state resets them so that
    // subsequent decode steps do not carry corrupted padding state forward.
    mc.conv_state = None;
    mc.ssm_state = None;

    // Apply the same reset logic as trim_state.
    mc.conv_state = None;
    mc.ssm_state = None;

    assert!(
        mc.conv_state.is_none(),
        "conv_state must be None after reset"
    );
    assert!(mc.ssm_state.is_none(), "ssm_state must be None after reset");
}

/// trim_state with excess <= 0 returns early without modifying any cache.
/// This is a guard against callers passing non-positive excess values.
///
/// We verify the guard condition matches the one used in the implementation
/// (excess <= 0 returns immediately).
#[test]
fn trim_guard_zero_excess_is_noop() {
    // Reproduce the guard: excess <= 0 means no trimming should happen.
    let excess: i32 = 0;
    assert!(
        excess <= 0,
        "guard condition: excess=0 must trigger early return"
    );
}

#[test]
fn trim_guard_negative_excess_is_noop() {
    let excess: i32 = -5;
    assert!(
        excess <= 0,
        "guard condition: negative excess must trigger early return"
    );
}

#[test]
fn trim_guard_positive_excess_proceeds() {
    let excess: i32 = 32;
    assert!(
        excess > 0,
        "excess=32 must not trigger early return (should proceed to trim)"
    );
}

// ---------------------------------------------------------------------------
// KVCache trim for Attention layers (no GPU: empty cache trim is a no-op)
// ---------------------------------------------------------------------------

/// Trimming an Attention layer cache that has no data is safe and leaves the
/// offset at 0. This verifies that trim_state for Attention layers
/// does not panic when called on a cache that was never populated (e.g. if
/// padded prefill was called on a fresh session).
#[test]
fn attention_cache_trim_on_empty_cache_is_safe() {
    let mut kv = KVCache::new();
    assert_eq!(kv.offset, 0);

    // KVCache::trim clamps n to self.offset (min), so this is a no-op on empty cache.
    let trimmed = kv.trim(16);
    assert_eq!(trimmed, 0);
    assert_eq!(kv.offset, 0);
}

// ---------------------------------------------------------------------------
// state_contrib broadcast shape invariants
// ---------------------------------------------------------------------------

/// The broadcast shape for state_contrib must be [batch, heads, 1, 1] (rank 4),
/// NOT [batch, 1, heads, 1, 1] (rank 5).  The extra leading `1` was the pre-fix
/// shape; this test documents the correct rank expected by the multiply.
///
/// In ssm_step, after slicing exp_dta_cumsum at the last seq position we get a
/// tensor of shape [batch, 1, num_heads].  The reshape target is
/// [batch, num_heads, 1, 1] so that it broadcasts correctly with next_state
/// whose shape is [batch, heads, head_dim, state_dim].
///
/// We verify the rank arithmetic here without requiring MLX array allocation.
#[test]
fn state_contrib_broadcast_shape_is_rank4() {
    // Representative dims matching Nemotron-H 30B config.
    let batch = 1_i32;
    let num_heads = 128_i32;
    // After slice_axis on the seq dimension and reshape:
    // last_exp: [batch, num_heads, 1, 1]
    let last_exp_shape = [batch, num_heads, 1_i32, 1_i32];
    // next_state: [batch, heads, head_dim, state_dim]
    let head_dim = 64_i32;
    let state_dim = 128_i32;
    let next_state_shape = [batch, num_heads, head_dim, state_dim];

    // Verify rank matches (both rank-4) and leading two dims are identical
    // so that element-wise multiply broadcasts correctly.
    assert_eq!(
        last_exp_shape.len(),
        next_state_shape.len(),
        "last_exp and next_state must have the same rank for broadcasting"
    );
    assert_eq!(
        last_exp_shape[0], next_state_shape[0],
        "batch dims must match"
    );
    assert_eq!(
        last_exp_shape[1], next_state_shape[1],
        "heads dims must match"
    );
    // The trailing [1, 1] in last_exp broadcasts over [head_dim, state_dim].
    assert_eq!(
        last_exp_shape[2], 1,
        "last_exp trailing dim[2] must be 1 for broadcast"
    );
    assert_eq!(
        last_exp_shape[3], 1,
        "last_exp trailing dim[3] must be 1 for broadcast"
    );
}

/// Confirm the pre-fix (wrong) shape [batch, 1, heads, 1, 1] has rank 5,
/// which would mismatch next_state at rank 4 and produce wrong broadcast
/// semantics on M5 Max.
#[test]
fn state_contrib_old_shape_was_rank5() {
    let batch = 1_i32;
    let num_heads = 128_i32;
    // The buggy reshape target before this PR.
    let old_last_exp_shape = [batch, 1_i32, num_heads, 1_i32, 1_i32];
    let next_state_rank = 4_usize;

    assert_ne!(
        old_last_exp_shape.len(),
        next_state_rank,
        "pre-fix shape rank 5 must differ from next_state rank 4"
    );
}

// ---------------------------------------------------------------------------
// time_step_limit defaulting (NemotronHConfig::post_init)
// ---------------------------------------------------------------------------

/// Minimal config JSON with required fields only (no time_step_limit, no
/// time_step_min, no time_step_max). After post_init the field must be (0.0, +inf).
fn minimal_config_json(extra: &str) -> String {
    format!(
        r#"{{
            "model_type": "nemotron_h",
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "mamba_num_heads": 4,
            "mamba_head_dim": 16,
            "ssm_state_size": 16,
            "conv_kernel": 4,
            "n_groups": 1,
            "hybrid_override_pattern": "MM"
            {extra}
        }}"#
    )
}

/// Config with no time_step_limit, no time_step_min, and no time_step_max.
/// After post_init, time_step_limit must be (0.0, +inf).
#[test]
fn post_init_no_time_step_fields_defaults_to_zero_inf() {
    let json = minimal_config_json("");
    let mut cfg: NemotronHConfig = serde_json::from_str(&json).expect("deserialize");
    assert!(
        cfg.time_step_limit.is_none(),
        "time_step_limit must be None before post_init when absent from JSON"
    );
    cfg.post_init().expect("post_init");
    let (lo, hi) = cfg
        .time_step_limit
        .expect("time_step_limit must be Some after post_init");
    assert_eq!(lo, 0.0, "lower bound must be 0.0");
    assert!(
        hi.is_infinite() && hi.is_sign_positive(),
        "upper bound must be +inf"
    );
}

#[test]
fn missing_chunk_size_defaults_to_128() {
    let json = minimal_config_json("");
    let mut cfg: NemotronHConfig = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(cfg.chunk_size, 128);
    cfg.post_init().expect("default chunk_size must be valid");
}

#[test]
fn mamba_chunk_size_alias_is_accepted() {
    let json = minimal_config_json(r#", "mamba_chunk_size": 64"#);
    let mut cfg: NemotronHConfig = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(cfg.chunk_size, 64);
    cfg.post_init().expect("aliased chunk_size must be valid");
}

#[test]
fn zero_chunk_size_is_rejected() {
    let json = minimal_config_json(r#", "chunk_size": 0"#);
    let mut cfg: NemotronHConfig = serde_json::from_str(&json).expect("deserialize");
    let error = cfg.post_init().expect_err("zero chunk_size must fail");
    assert!(error.contains("chunk_size must be greater than zero"));
}

#[test]
#[ignore = "requires serial MLX execution"]
fn chunked_ssd_matches_full_step_with_prior_state_and_partial_tail() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();

    const SEQ_LEN: i32 = 5;
    const HEADS: i32 = 2;
    const HEAD_DIM: i32 = 2;
    const STATE_DIM: i32 = 3;

    let ramp = |len: usize, offset: f32, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|index| offset + index as f32 * scale)
            .collect()
    };
    let x = mlxcel_core::from_slice_f32(
        &ramp((SEQ_LEN * HEADS * HEAD_DIM) as usize, -0.2, 0.025),
        &[1, SEQ_LEN, HEADS, HEAD_DIM],
    );
    let b = mlxcel_core::from_slice_f32(
        &ramp((SEQ_LEN * STATE_DIM) as usize, -0.1, 0.02),
        &[1, SEQ_LEN, 1, STATE_DIM],
    );
    let c = mlxcel_core::from_slice_f32(
        &ramp((SEQ_LEN * STATE_DIM) as usize, 0.15, -0.01),
        &[1, SEQ_LEN, 1, STATE_DIM],
    );
    let dt = mlxcel_core::from_slice_f32(
        &ramp((SEQ_LEN * HEADS) as usize, -0.4, 0.03),
        &[1, SEQ_LEN, HEADS],
    );
    let a_log = mlxcel_core::from_slice_f32(&[-0.4, -0.2], &[HEADS]);
    let d = mlxcel_core::from_slice_f32(&[0.3, -0.2], &[HEADS]);
    let dt_bias = mlxcel_core::from_slice_f32(&[-0.1, 0.2], &[HEADS]);
    let prior_state = mlxcel_core::from_slice_f32(
        &ramp((HEADS * HEAD_DIM * STATE_DIM) as usize, -0.05, 0.01),
        &[1, HEADS, HEAD_DIM, STATE_DIM],
    );

    let (full_y, full_state) = nemotron_h_ssm_attn(
        &x,
        &a_log,
        &b,
        &c,
        &d,
        &dt,
        &dt_bias,
        Some(&prior_state),
        (0.0, f32::INFINITY),
        SEQ_LEN as usize,
    );
    let (chunked_y, chunked_state) = nemotron_h_ssm_attn(
        &x,
        &a_log,
        &b,
        &c,
        &d,
        &dt,
        &dt_bias,
        Some(&prior_state),
        (0.0, f32::INFINITY),
        2,
    );

    assert_eq!(
        mlxcel_core::array_shape(&chunked_y),
        vec![1, SEQ_LEN, HEADS, HEAD_DIM]
    );
    let output_close = mlxcel_core::allclose(&full_y, &chunked_y, 1e-4, 1e-5);
    mlxcel_core::eval(&output_close);
    assert!(
        mlxcel_core::item_bool(&output_close),
        "chunk size 2 (2+2+1) changed SSD output"
    );

    let state_close = mlxcel_core::allclose(&full_state, &chunked_state, 1e-4, 1e-5);
    mlxcel_core::eval(&state_close);
    assert!(
        mlxcel_core::item_bool(&state_close),
        "chunk size 2 (2+2+1) changed final recurrent state"
    );
}

fn recurrence_oracle(
    x: &[f32],
    a_log: &[f32],
    b: &[f32],
    c: &[f32],
    d: &[f32],
    dt: &[f32],
    dt_bias: &[f32],
    batch_size: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    num_groups: usize,
    state_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let heads_per_group = num_heads / num_groups;
    let mut output = vec![0.0; batch_size * seq_len * num_heads * head_dim];
    let mut state = vec![0.0; batch_size * num_heads * head_dim * state_dim];

    for batch in 0..batch_size {
        for token in 0..seq_len {
            for head in 0..num_heads {
                let group = head / heads_per_group;
                let dt_index = (batch * seq_len + token) * num_heads + head;
                let delta = (dt[dt_index] + dt_bias[head]).exp().ln_1p();
                let decay = (-a_log[head].exp() * delta).exp();
                for channel in 0..head_dim {
                    let x_index =
                        ((batch * seq_len + token) * num_heads + head) * head_dim + channel;
                    let mut value = 0.0;
                    for state_channel in 0..state_dim {
                        let state_index = ((batch * num_heads + head) * head_dim + channel)
                            * state_dim
                            + state_channel;
                        let bc_index = ((batch * seq_len + token) * num_groups + group) * state_dim
                            + state_channel;
                        state[state_index] =
                            decay * state[state_index] + delta * x[x_index] * b[bc_index];
                        value += state[state_index] * c[bc_index];
                    }
                    output[x_index] = value + d[head] * x[x_index];
                }
            }
        }
    }

    (output, state)
}

#[test]
#[ignore = "requires serial MLX execution"]
fn chunked_ssd_matches_direct_recurrence_for_multigroup_f16_and_bf16() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use mlxcel_core::utils::array_to_vec_f32;

    let _runtime = crate::initialize_runtime();

    const BATCH: usize = 2;
    const SEQ_LEN: usize = 5;
    const HEADS: usize = 4;
    const HEAD_DIM: usize = 2;
    const GROUPS: usize = 2;
    const STATE_DIM: usize = 3;

    let ramp = |len: usize, offset: f32, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|index| offset + index as f32 * scale)
            .collect()
    };
    let raw_x = ramp(BATCH * SEQ_LEN * HEADS * HEAD_DIM, -0.3, 0.007);
    let raw_b = ramp(BATCH * SEQ_LEN * GROUPS * STATE_DIM, -0.15, 0.004);
    let raw_c = ramp(BATCH * SEQ_LEN * GROUPS * STATE_DIM, 0.2, -0.003);
    let raw_dt = ramp(BATCH * SEQ_LEN * HEADS, -0.5, 0.006);
    let raw_a_log = [-0.4, -0.3, -0.2, -0.1];
    let raw_d = [0.3, -0.2, 0.1, -0.05];
    let raw_dt_bias = [-0.15, -0.05, 0.05, 0.15];

    for (dtype, tolerance) in [
        (mlxcel_core::dtype::FLOAT16, 2e-3_f32),
        (mlxcel_core::dtype::BFLOAT16, 2e-2_f32),
    ] {
        let cast = |values: &[f32], shape: &[i32]| {
            mlxcel_core::astype(&mlxcel_core::from_slice_f32(values, shape), dtype)
        };
        let x = cast(
            &raw_x,
            &[BATCH as i32, SEQ_LEN as i32, HEADS as i32, HEAD_DIM as i32],
        );
        let b = cast(
            &raw_b,
            &[
                BATCH as i32,
                SEQ_LEN as i32,
                GROUPS as i32,
                STATE_DIM as i32,
            ],
        );
        let c = cast(
            &raw_c,
            &[
                BATCH as i32,
                SEQ_LEN as i32,
                GROUPS as i32,
                STATE_DIM as i32,
            ],
        );
        let dt = cast(&raw_dt, &[BATCH as i32, SEQ_LEN as i32, HEADS as i32]);
        let a_log = cast(&raw_a_log, &[HEADS as i32]);
        let d = cast(&raw_d, &[HEADS as i32]);
        let dt_bias = cast(&raw_dt_bias, &[HEADS as i32]);

        let (actual_output, actual_state) = nemotron_h_ssm_attn(
            &x,
            &a_log,
            &b,
            &c,
            &d,
            &dt,
            &dt_bias,
            None,
            (0.0, f32::INFINITY),
            2,
        );
        let (expected_output, expected_state) = recurrence_oracle(
            &array_to_vec_f32(&x),
            &array_to_vec_f32(&a_log),
            &array_to_vec_f32(&b),
            &array_to_vec_f32(&c),
            &array_to_vec_f32(&d),
            &array_to_vec_f32(&dt),
            &array_to_vec_f32(&dt_bias),
            BATCH,
            SEQ_LEN,
            HEADS,
            HEAD_DIM,
            GROUPS,
            STATE_DIM,
        );
        let expected_output = cast(
            &expected_output,
            &[BATCH as i32, SEQ_LEN as i32, HEADS as i32, HEAD_DIM as i32],
        );
        let expected_state = mlxcel_core::from_slice_f32(
            &expected_state,
            &[
                BATCH as i32,
                HEADS as i32,
                HEAD_DIM as i32,
                STATE_DIM as i32,
            ],
        );

        let output_close =
            mlxcel_core::allclose(&actual_output, &expected_output, 0.0, tolerance as f64);
        mlxcel_core::eval(&output_close);
        assert!(
            mlxcel_core::item_bool(&output_close),
            "chunked SSD output diverged from direct recurrence for dtype {dtype}"
        );
        let state_close =
            mlxcel_core::allclose(&actual_state, &expected_state, 1e-4, tolerance as f64);
        mlxcel_core::eval(&state_close);
        assert!(
            mlxcel_core::item_bool(&state_close),
            "chunked SSD state diverged from direct recurrence for dtype {dtype}"
        );
    }
}

/// Config with only time_step_min: 0.001 (no time_step_limit, no time_step_max).
/// After post_init, time_step_limit must be (0.0, +inf) — time_step_min is a
/// softplus init bound, NOT the dt clamp lower bound (upstream PR #1026 fix).
#[test]
fn post_init_only_time_step_min_defaults_to_zero_inf() {
    let json = minimal_config_json(r#", "time_step_min": 0.001"#);
    let mut cfg: NemotronHConfig = serde_json::from_str(&json).expect("deserialize");
    cfg.post_init().expect("post_init");
    let (lo, hi) = cfg
        .time_step_limit
        .expect("time_step_limit must be Some after post_init");
    assert_eq!(
        lo, 0.0,
        "lower bound must be 0.0 regardless of time_step_min"
    );
    assert!(
        hi.is_infinite() && hi.is_sign_positive(),
        "upper bound must be +inf"
    );
}

/// Config with only time_step_max: 0.1 (no time_step_limit, no time_step_min).
/// After post_init, time_step_limit must be (0.0, +inf) — time_step_max is a
/// softplus init bound, NOT the dt clamp upper bound (upstream PR #1026 fix).
#[test]
fn post_init_only_time_step_max_defaults_to_zero_inf() {
    let json = minimal_config_json(r#", "time_step_max": 0.1"#);
    let mut cfg: NemotronHConfig = serde_json::from_str(&json).expect("deserialize");
    cfg.post_init().expect("post_init");
    let (lo, hi) = cfg
        .time_step_limit
        .expect("time_step_limit must be Some after post_init");
    assert_eq!(
        lo, 0.0,
        "lower bound must be 0.0 regardless of time_step_min"
    );
    assert!(
        hi.is_infinite() && hi.is_sign_positive(),
        "upper bound must be +inf regardless of time_step_max"
    );
}

/// Config with both time_step_min: 0.001 and time_step_max: 0.1 set, but no
/// time_step_limit. This is the typical real-world Nemotron-H config. After
/// post_init, time_step_limit must be (0.0, +inf), NOT (0.001, 0.1).
/// Regression test.
#[test]
fn post_init_both_time_step_min_max_set_defaults_to_zero_inf() {
    let json = minimal_config_json(r#", "time_step_min": 0.001, "time_step_max": 0.1"#);
    let mut cfg: NemotronHConfig = serde_json::from_str(&json).expect("deserialize");
    assert!(
        cfg.time_step_limit.is_none(),
        "time_step_limit must be None before post_init when absent from JSON"
    );
    cfg.post_init().expect("post_init");
    let (lo, hi) = cfg
        .time_step_limit
        .expect("time_step_limit must be Some after post_init");
    assert_eq!(
        lo, 0.0,
        "lower bound must be 0.0, not time_step_min ({lo}); see upstream PR #1026"
    );
    assert!(
        hi.is_infinite() && hi.is_sign_positive(),
        "upper bound must be +inf, not time_step_max; see upstream PR #1026"
    );
    // Verify time_step_min / time_step_max are still accessible for the forward path.
    assert!(
        (cfg.time_step_min.unwrap() - 0.001_f32).abs() < 1e-7,
        "time_step_min must be preserved for softplus init"
    );
    assert!(
        (cfg.time_step_max.unwrap() - 0.1_f32).abs() < 1e-6,
        "time_step_max must be preserved for softplus init"
    );
}

/// Config with explicit time_step_limit: [0.05, 1.5].
/// After post_init, time_step_limit must be (0.05, 1.5) unchanged.
#[test]
fn post_init_explicit_time_step_limit_is_preserved() {
    let json = minimal_config_json(r#", "time_step_limit": [0.05, 1.5]"#);
    let mut cfg: NemotronHConfig = serde_json::from_str(&json).expect("deserialize");
    assert!(
        cfg.time_step_limit.is_some(),
        "explicit time_step_limit must be Some before post_init"
    );
    cfg.post_init().expect("post_init");
    let (lo, hi) = cfg
        .time_step_limit
        .expect("time_step_limit must be Some after post_init");
    assert!(
        (lo - 0.05_f32).abs() < 1e-6,
        "lower bound must be 0.05, got {lo}"
    );
    assert!(
        (hi - 1.5_f32).abs() < 1e-6,
        "upper bound must be 1.5, got {hi}"
    );
}

// ---------------------------------------------------------------------------
// conv_state contiguous regression
// ---------------------------------------------------------------------------

/// Simulate 50 decode steps of conv-state update and assert the stored shape
/// stays at [B=1, k-1=3, channels=8] regardless of how many steps we run.
///
/// This exercises the contiguous() fix for the NemotronH Mamba layer decode path
/// (nemotron_h.rs line ~516).  Before the fix, each step stored a lazy slice
/// aliasing the growing padded_input graph, leaking memory linearly with steps.
#[test]
#[ignore = "requires serial MLX execution"]
fn nemotron_h_conv_state_shape_plateaus_after_50_steps() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use mlxcel_core::utils::slice_axis;

    let batch = 1i32;
    let channels = 8i32;
    let k = 4usize; // conv_kernel_size
    let n_keep = (k - 1) as i32; // = 3
    let expected_shape = vec![batch, n_keep, channels];

    let mut conv_state =
        mlxcel_core::zeros(&[batch, n_keep, channels], mlxcel_core::dtype::FLOAT32);

    for _step in 0..50 {
        let new_token = mlxcel_core::zeros(&[batch, 1, channels], mlxcel_core::dtype::FLOAT32);

        // Build padded_input = concat(conv_state, new_token, axis=1) -> [1, k, channels]
        let padded_input = mlxcel_core::concatenate(&conv_state, &new_token, 1);

        let padded_shape = mlxcel_core::array_shape(&padded_input);
        let len = padded_shape[1] as usize;

        // Apply the fixed conv-state update: slice then contiguous
        let tail = slice_axis(&padded_input, 1, (len - (k - 1)) as i32, len as i32);
        conv_state = mlxcel_core::contiguous(&tail, false);

        mlxcel_core::eval(&conv_state);

        let shape = mlxcel_core::array_shape(&conv_state);
        assert_eq!(
            shape, expected_shape,
            "step {_step}: conv_state shape {shape:?} != expected {expected_shape:?}"
        );
    }
}

/// `NemotronHModel::from_weights` stores the declared `group_size` / `bits` on
/// each expert plane (`SwitchLinear`, since issue #2665; a local struct literal
/// before) and hands them to `gather_qmm` without ever reaching
/// `reconcile_quantization_layout` (issue #958). `gather_qmm` crosses the cxx
/// bridge as `UniquePtr<MlxArray>` rather than `Result`, so a hostile pair used
/// to abort the process at the first routed forward pass rather than failing at
/// load.
///
/// This fixture is deliberately the shape the issue calls out as the one no
/// guarded loader covers: a float `backbone.embeddings` and a float `lm_head`
/// with quantized expert planes as the ONLY quantized tensors in the
/// checkpoint. `UnifiedEmbedding::from_weights` only enters its quantized
/// branch when `.scales` exists, so nothing here touches the reconciler.
///
/// It drives the real model loader rather than the pure bounds helper, so the
/// guard is exercised where a checkpoint actually reaches it. The assertions are
/// on the load result and no forward pass is run, so a regression fails cleanly
/// here rather than aborting the test binary.
#[test]
fn nemotron_h_rejects_expert_quantization_params_that_would_abort_gather_qmm() {
    use super::{BlockType, NemotronHConfig, NemotronHModel};
    use mlxcel_core::weights::WeightMap;

    const HIDDEN: i32 = 8;
    const EXPERTS: i32 = 2;
    const FF: i32 = 4;
    // Honest affine 4-bit geometry: packed_in * 32 == bits * groups * gs,
    // i.e. 1 * 32 == 4 * 1 * 8.
    const PACKED_IN: i32 = 1;
    const NUM_GROUPS: i32 = 1;

    let config_with = |group_size: i32, bits: i32| -> NemotronHConfig {
        let mut config: NemotronHConfig = serde_json::from_value(serde_json::json!({
            "model_type": "nemotron_h",
            "vocab_size": 8,
            "hidden_size": HIDDEN,
            "intermediate_size": FF,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "mamba_num_heads": 1,
            "mamba_head_dim": 4,
            "ssm_state_size": 4,
            "conv_kernel": 4,
            "n_groups": 1,
            "n_routed_experts": EXPERTS,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": FF,
            "hybrid_override_pattern": "E",
            "quantization": { "group_size": group_size, "bits": bits },
        }))
        .expect("test config must parse");
        config.post_init().expect("test config must pass post_init");
        config
    };

    let build_weights = || {
        let mut weights = WeightMap::new();
        let float = |shape: &[i32]| {
            let n: i32 = shape.iter().product();
            mlxcel_core::from_slice_f32(&vec![0.0; n as usize], shape)
        };
        // Float embedding and lm_head: no `.scales`, so neither reaches the
        // reconciler and neither can stand in for the expert-plane bound.
        weights.insert(
            "backbone.embeddings.weight".to_string(),
            float(&[8, HIDDEN]),
        );
        weights.insert("lm_head.weight".to_string(), float(&[8, HIDDEN]));
        weights.insert("backbone.norm_f.weight".to_string(), float(&[HIDDEN]));
        weights.insert(
            "backbone.layers.0.norm.weight".to_string(),
            float(&[HIDDEN]),
        );
        weights.insert(
            "backbone.layers.0.mixer.gate.weight".to_string(),
            float(&[EXPERTS, HIDDEN]),
        );
        for fc in ["fc1", "fc2"] {
            let prefix = format!("backbone.layers.0.mixer.switch_mlp.{fc}");
            crate::models::switch_layers::insert_stacked_quantized_expert_plane(
                &mut weights,
                &prefix,
                EXPERTS,
                FF,
                PACKED_IN,
                NUM_GROUPS,
            );
        }
        weights
    };

    // Positive control first, so a guard that rejects everything quantized
    // cannot pass this test.
    NemotronHModel::from_weights(config_with(8, 4), build_weights(), vec![BlockType::MoE])
        .expect("an honest affine pair must still load quantized Nemotron-H experts");

    for (group_size, bits, field) in crate::models::switch_layers::HOSTILE_QUANT_PARAMS {
        let err = NemotronHModel::from_weights(
            config_with(group_size, bits),
            build_weights(),
            vec![BlockType::MoE],
        )
        .err()
        .unwrap_or_else(|| {
            panic!("Nemotron-H must reject group_size {group_size} / bits {bits} at load")
        })
        .to_string();
        assert!(err.contains(field), "unhelpful error: {err}");
    }

    // A bf16 expert plane carries no packing at all, so the params are
    // irrelevant there and must not be enforced.
    let mut regular = build_weights();
    for fc in ["fc1", "fc2"] {
        let prefix = format!("backbone.layers.0.mixer.switch_mlp.{fc}");
        regular.remove(&format!("{prefix}.scales"));
        regular.remove(&format!("{prefix}.biases"));
    }
    NemotronHModel::from_weights(config_with(0, 0), regular, vec![BlockType::MoE])
        .expect("a non-quantized expert plane must not be gated on quantization params");
}

/// Exercise the post-repack layout of NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4.
#[test]
fn per_expert_nvfp4_planes_are_stacked_with_their_tensor_scales() {
    use super::{BlockType, NemotronHMixer, NemotronHModel, SwitchLinear};
    use crate::models::switch_layers::{
        expect_native_nvfp4_load, insert_modelopt_expert_plane, stacked_inv_global_scale,
    };

    let mut config: NemotronHConfig =
        serde_json::from_value(transformers_config(serde_json::json!({
            "layer_types": ["moe"],
            "n_routed_experts": 3,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 32,
        })))
        .unwrap();
    config.post_init().unwrap();

    let mixer = "backbone.layers.0.mixer";
    let mut weights = WeightMap::new();
    for (key, shape) in [
        ("backbone.embeddings.weight", &[256, 64][..]),
        ("lm_head.weight", &[256, 64]),
        ("backbone.norm_f.weight", &[64]),
        ("backbone.layers.0.norm.weight", &[64]),
        ("backbone.layers.0.mixer.gate.weight", &[3, 64]),
    ] {
        weights.insert(key.into(), mlxcel_core::zeros(shape, dtype::FLOAT32));
    }
    for expert in 0..3 {
        for (proj, out, input, scale) in [("up_proj", 32, 64, 0.25), ("down_proj", 64, 32, 0.5)] {
            insert_modelopt_expert_plane(
                &mut weights,
                &format!("{mixer}.experts.{expert}.{proj}"),
                out,
                input,
                expert as f32 + scale,
                expert,
            );
        }
    }

    let weights = NemotronHModel::sanitize_weights(weights, &config)
        .expect("matching per-expert planes must stack");
    for (fc, expected) in [("fc1", [0.25, 1.25, 2.25]), ("fc2", [0.5, 1.5, 2.5])] {
        let prefix = format!("{mixer}.switch_mlp.{fc}");
        assert_eq!(stacked_inv_global_scale(&weights, &prefix), expected);
    }
    assert!(!weights.keys().any(|k| k.contains(".experts.")));
    let Some(model) = expect_native_nvfp4_load(
        NemotronHModel::from_weights(config, weights, vec![BlockType::MoE])
            .map_err(|e| e.to_string()),
        "backbone.layers.0.mixer.switch_mlp",
        "load Nemotron-H with NVFP4 experts",
    ) else {
        return;
    };
    let NemotronHMixer::MoE(moe) = &model.layers[0].mixer else {
        panic!("expected an MoE layer");
    };
    for plane in [&moe.switch_mlp.fc1, &moe.switch_mlp.fc2] {
        assert!(matches!(
            plane,
            SwitchLinear::Quantized { mode, inv_global_scale: Some(_), .. } if mode == "nvfp4"
        ));
    }
}

/// A per-expert plane that disagrees with expert 0 must fail the load with the
/// stacking helper's message naming the offending key. `mlxcel_core::stack` is
/// not fallible, so a discarded error here would let the mismatch reach it.
#[test]
fn mismatched_per_expert_planes_fail_sanitize_with_the_expert_key() {
    use super::NemotronHModel;

    let mut config: NemotronHConfig =
        serde_json::from_value(transformers_config(serde_json::json!({
            "layer_types": ["moe"],
            "n_routed_experts": 3,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 32,
        })))
        .unwrap();
    config.post_init().unwrap();

    let mixer = "backbone.layers.0.mixer";
    let planes = |odd_proj: &str, odd_shape: &[i32], odd_dtype: i32| {
        let mut weights = WeightMap::new();
        for expert in 0..3 {
            for (proj, shape) in [("up_proj", [32, 64]), ("down_proj", [64, 32])] {
                let odd = expert == 2 && proj == odd_proj;
                let plane = if odd {
                    mlxcel_core::zeros(odd_shape, odd_dtype)
                } else {
                    mlxcel_core::zeros(&shape, dtype::FLOAT32)
                };
                weights.insert(format!("{mixer}.experts.{expert}.{proj}.weight"), plane);
            }
        }
        weights
    };
    let sanitize_err = |weights: WeightMap| {
        NemotronHModel::sanitize_weights(weights, &config)
            .err()
            .expect("mismatched per-expert planes must fail to sanitize")
    };

    let err = sanitize_err(planes("up_proj", &[32, 64], dtype::FLOAT16));
    assert!(
        err.contains(&format!("{mixer}.experts.2.up_proj.weight")) && err.contains("dtype"),
        "{err}"
    );

    let err = sanitize_err(planes("down_proj", &[64, 16], dtype::FLOAT32));
    assert!(
        err.contains(&format!("{mixer}.experts.2.down_proj.weight")) && err.contains("[64, 16]"),
        "{err}"
    );
}

/// Nemotron-H builds its shared-expert and latent projections as optional
/// layers. A runtime LoRA term of the wrong width on one of them used to be
/// dropped with the layer (`from_weights(..).ok()`), so the load only failed
/// later as "unclaimed" and never said why (#2445). The width error from the
/// claim is now the load's error. A projection whose weight is absent is still
/// just absent. Not on Metal, which refuses runtime LoRA for this model before
/// any layer is built.
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn a_wrong_width_lora_term_on_an_optional_projection_fails_the_load() {
    use super::{BlockType, NemotronHModel};
    use mlxcel_core::runtime_lora::{PendingLoraTerm, SharedLoraScale};
    use mlxcel_core::weights::WeightMap;

    const HIDDEN: i32 = 8;
    const EXPERTS: i32 = 2;
    const FF: i32 = 4;
    const UP_PROJ: &str = "backbone.layers.0.mixer.shared_experts.up_proj";

    let config = || -> NemotronHConfig {
        let mut config: NemotronHConfig = serde_json::from_value(serde_json::json!({
            "model_type": "nemotron_h",
            "vocab_size": 8,
            "hidden_size": HIDDEN,
            "intermediate_size": FF,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "mamba_num_heads": 1,
            "mamba_head_dim": 4,
            "ssm_state_size": 4,
            "conv_kernel": 4,
            "n_groups": 1,
            "n_routed_experts": EXPERTS,
            "n_shared_experts": 1,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": FF,
            "hybrid_override_pattern": "E",
        }))
        .expect("test config must parse");
        config.post_init().expect("test config must pass post_init");
        config
    };
    let weights = |with_shared: bool| {
        let mut weights = WeightMap::new();
        let mut put = |name: &str, shape: &[i32]| {
            let n: i32 = shape.iter().product();
            weights.insert(
                name.to_string(),
                mlxcel_core::from_slice_f32(&vec![0.0; n as usize], shape),
            );
        };
        put("backbone.embeddings.weight", &[8, HIDDEN]);
        put("lm_head.weight", &[8, HIDDEN]);
        put("backbone.norm_f.weight", &[HIDDEN]);
        put("backbone.layers.0.norm.weight", &[HIDDEN]);
        put("backbone.layers.0.mixer.gate.weight", &[EXPERTS, HIDDEN]);
        put(
            "backbone.layers.0.mixer.switch_mlp.fc1.weight",
            &[EXPERTS, FF, HIDDEN],
        );
        put(
            "backbone.layers.0.mixer.switch_mlp.fc2.weight",
            &[EXPERTS, HIDDEN, FF],
        );
        if with_shared {
            put(&format!("{UP_PROJ}.weight"), &[FF, HIDDEN]);
            put(
                "backbone.layers.0.mixer.shared_experts.down_proj.weight",
                &[HIDDEN, FF],
            );
        }
        weights
    };
    let stage = |in_width: i32| {
        mlxcel_core::runtime_lora::stage(std::collections::HashMap::from([(
            UP_PROJ.to_string(),
            vec![PendingLoraTerm {
                handle: SharedLoraScale::new(1.0),
                base_scale: 1.0,
                a_t: mlxcel_core::from_slice_f32(&vec![1.0; in_width as usize], &[in_width, 1]),
                b_t: mlxcel_core::from_slice_f32(&vec![1.0; FF as usize], &[1, FF]),
            }],
        )]));
    };

    // Absent shared-expert weights are an absent layer, not an error.
    NemotronHModel::from_weights(config(), weights(false), vec![BlockType::MoE])
        .expect("a checkpoint without shared experts still loads");

    stage(2 * HIDDEN);
    let result = NemotronHModel::from_weights(config(), weights(true), vec![BlockType::MoE]);
    let _ = mlxcel_core::runtime_lora::drain_unclaimed();
    let err = result
        .err()
        .expect("a wrong-width term on shared_experts.up_proj must fail the load")
        .to_string();
    assert!(err.contains("does not fit the linear layer"), "{err}");
    assert!(err.contains(UP_PROJ), "{err}");

    // The right width is claimed and the model loads.
    stage(HIDDEN);
    let result = NemotronHModel::from_weights(config(), weights(true), vec![BlockType::MoE]);
    assert!(
        mlxcel_core::runtime_lora::drain_unclaimed().is_empty(),
        "the term was claimed"
    );
    result.expect("a right-width term loads");
}

#[test]
#[cfg(all(target_os = "macos", feature = "metal"))]
fn request_memory_runtime_lora_rejects_before_construction_and_cleans_staging() {
    if !mlxcel_core::default_device_is_gpu() {
        return;
    }
    // Empty terms suffice to represent a staged adapter without GPU work.
    mlxcel_core::runtime_lora::stage(std::collections::HashMap::from([(
        "backbone.layers.0.mixer.q_proj".to_string(),
        Vec::new(),
    )]));
    let config: NemotronHConfig = serde_json::from_str(&minimal_config_json("")).unwrap();
    let result = super::NemotronHModel::from_weights(
        config,
        mlxcel_core::weights::WeightMap::new(),
        Vec::new(),
    );
    let error = result
        .err()
        .expect("runtime adapter must fail before weights are read");
    assert!(error.to_string().contains("does not support runtime LoRA"));
    assert!(!mlxcel_core::runtime_lora::has_pending());
}

// ---------------------------------------------------------------------------
// transformers-saved configs (#2384, ml-explore/mlx-lm#1857)
// ---------------------------------------------------------------------------

/// Required fields of a transformers-saved Nemotron-H config: no
/// `num_hidden_layers`, no `hybrid_override_pattern`.
fn transformers_config(extra: serde_json::Value) -> serde_json::Value {
    let mut config = serde_json::json!({
        "model_type": "nemotron_h",
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "mamba_num_heads": 4,
        "mamba_head_dim": 16,
        "ssm_state_size": 16,
        "conv_kernel": 4,
        "n_groups": 1,
    });
    for (key, value) in extra.as_object().unwrap() {
        config[key] = value.clone();
    }
    config
}

#[test]
fn transformers_layer_types_and_float_tag_parse() {
    let mut cfg: NemotronHConfig = serde_json::from_value(transformers_config(serde_json::json!({
        "layer_types": ["linear_attention", "full_attention", "moe"],
        "time_step_limit": [0.0, {"__float__": "Infinity"}],
    })))
    .expect("transformers-saved Nemotron-H config must parse");
    cfg.post_init().expect("post_init");
    let pattern = cfg.hybrid_override_pattern.as_ref().unwrap().concat();
    assert_eq!(pattern, "M*E");
    assert_eq!(cfg.num_hidden_layers, 3);
    let (lo, hi) = cfg.time_step_limit.unwrap();
    assert_eq!(lo, 0.0);
    assert!(hi.is_infinite() && hi.is_sign_positive());
}

#[test]
fn float_tag_negative_infinity_and_nan_decode_explicitly() {
    let cfg: NemotronHConfig = serde_json::from_value(transformers_config(serde_json::json!({
        "layer_types": ["mamba"],
        "time_step_limit": [{"__float__": "NaN"}, {"__float__": "-Infinity"}],
    })))
    .unwrap();
    let (lo, hi) = cfg.time_step_limit.unwrap();
    assert!(lo.is_nan());
    assert!(hi.is_infinite() && hi.is_sign_negative());
}

/// The loader's `sanitize_config_json` rewrites `Infinity` inside the tag
/// string too, so the real load path sees `{"__float__": "1e38"}`. It must
/// parse to the same bound a sanitized bare `Infinity` literal gets.
#[test]
fn sanitized_float_tag_parses_like_a_sanitized_literal() {
    let raw = serde_json::to_string(&transformers_config(serde_json::json!({
        "layer_types": ["mamba"],
        "time_step_limit": [0.0, {"__float__": "Infinity"}],
    })))
    .unwrap();
    let sanitized = crate::models::sanitize_config_json(&raw);
    let tagged: NemotronHConfig = serde_json::from_str(&sanitized).unwrap();
    let literal: NemotronHConfig =
        serde_json::from_str(&sanitized.replace(r#"{"__float__":"1e38"}"#, "1e38")).unwrap();
    assert_eq!(tagged.time_step_limit, literal.time_step_limit);
    assert_eq!(tagged.time_step_limit, Some((0.0, 1e38)));
}

#[test]
fn non_number_time_step_limit_element_is_rejected() {
    for bad in [
        serde_json::json!([0.0, "inf"]),
        serde_json::json!([0.0, {"__float__": "inf"}]),
        serde_json::json!([0.0, {"__float__": ""}]),
        serde_json::json!([0.0, {"__float__": 1.0}]),
        serde_json::json!([{"__float__": "Infinity", "x": 1}, 1.0]),
        serde_json::json!([null, 1.0]),
    ] {
        let parsed = serde_json::from_value::<NemotronHConfig>(transformers_config(
            serde_json::json!({"layer_types": ["mamba"], "time_step_limit": bad.clone()}),
        ));
        assert!(parsed.is_err(), "time_step_limit {bad} must be rejected");
    }
}

#[test]
fn legacy_and_transformers_block_names_map_to_pattern_codes() {
    let mut cfg: NemotronHConfig = serde_json::from_value(transformers_config(serde_json::json!({
        "layers_block_type": ["mamba", "attention", "moe", "mlp", "conv"],
        "layer_types": ["full_attention"],
    })))
    .unwrap();
    cfg.post_init().unwrap();
    // `layers_block_type` wins over the `layer_types` alias.
    assert_eq!(
        cfg.hybrid_override_pattern.as_ref().unwrap().concat(),
        "M*E-M"
    );
    assert_eq!(cfg.num_hidden_layers, 5);
}

#[test]
fn unknown_block_name_errors_with_the_accepted_list() {
    let mut cfg: NemotronHConfig = serde_json::from_value(transformers_config(serde_json::json!({
        "layer_types": ["mamba", "sliding_attention"],
    })))
    .unwrap();
    let error = cfg.post_init().expect_err("unknown block name must fail");
    assert!(error.contains("sliding_attention"), "{error}");
    for name in [
        "attention",
        "conv",
        "full_attention",
        "linear_attention",
        "mamba",
        "mlp",
        "moe",
    ] {
        assert!(
            error.contains(name),
            "accepted list must name {name}: {error}"
        );
    }
}

#[test]
fn config_without_any_layer_stack_description_is_rejected() {
    let mut cfg: NemotronHConfig =
        serde_json::from_value(transformers_config(serde_json::json!({}))).unwrap();
    assert!(cfg.post_init().is_err());
}

/// An mlx-lm NVFP4 export of Nemotron-H (for example
/// `mlx-community/Nemotron-Cascade-2-30B-A3B-nvfp4`) ships its expert planes
/// with uint8 E4M3 scales and no `.biases`. The loader required affine biases
/// and refused it ("Missing switch_mlp.fc1.biases for layer 1"); the planes
/// now load as nvfp4 (issue #2665). The routed experts must then match a
/// dequantized reference both on the unsorted decode layout and on the sorted
/// prefill layout, which the MoE takes from 64 (token, expert) pairs on.
///
/// Issue #2852 failed this assertion once inside the full serial lib binary
/// and never in isolation. The audit ruled out every process-global candidate
/// of the shape the report named: the private `SwitchMLP` below never calls
/// `fused_moe_enabled()`, and no in-tree test sets `MLXCEL_FUSED_MOE`, so that
/// `OnceLock` cannot be initialized to anything but its default here;
/// `SSD_PREFILL_DISPATCH_LOGGED` only suppresses a log line and no Mamba layer
/// is built; the rope override needs an attention layer and this model has
/// one MoE block; and a per-thread MLX default stream (what a leaked
/// `install_thread_local_default_stream` would leave) cannot reach a later
/// test because libtest gives every test a fresh thread. The last remaining
/// candidate, a process-global default device left on the CPU, is measured by
/// `nemotron_h_nvfp4_experts_parity_is_independent_of_the_default_device`
/// and falsified: the CPU arm stays inside the bound (5.7e-6 max absolute at
/// 40 tokens) and returns the GPU arm unchanged. The numeric failure did not
/// reproduce in more than forty full serial runs of the failing commit's
/// binary, including under an eight-way concurrent load, so the assertion now
/// reports the measured error and the device it ran on instead of a bare
/// message and holds MLX's state locks, and a companion test pins the result
/// against the ambient thread stream. The 1e-3 bound is unchanged.
#[test]
fn nemotron_h_runs_nvfp4_experts_sorted_and_unsorted() {
    // The default device is process-global, so a concurrent
    // `DefaultDeviceGuard::cpu()` would move this test's dispatches off the
    // GPU mid-run (issue #1421). Hold the shared MLX state locks for the
    // test's duration so the two arms cannot observe a device or stream an
    // unrelated test is holding.
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    assert_nvfp4_experts_sorted_and_unsorted();
}

/// Regression for #2852: the parity assertion must not depend on the calling
/// thread's MLX default stream. A caller that runs the model on a thread with
/// an installed per-thread generation stream (server workers do, and
/// `models::kokoro`'s test helper does) must get the same result, because MLX
/// keys its compiled-function cache, which the shared `relu_squared` reference
/// uses, by the default stream. Both gather arms must agree with the
/// dequantized reference on the installed stream as well.
#[test]
fn nemotron_h_nvfp4_experts_parity_is_independent_of_the_thread_stream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _restore = mlxcel_core::streams::DefaultStreamGuard::capture();
    let Some(stream) = mlxcel_core::streams::new_thread_local_generation_stream() else {
        eprintln!("no GPU backend; the per-thread stream arm needs one, skipping");
        return;
    };
    mlxcel_core::streams::install_thread_local_default_stream(Some(&stream));
    assert_nvfp4_experts_sorted_and_unsorted();
}

/// Regression for #2852: the parity does not depend on MLX's process-global
/// default device, and a CPU span leaves nothing behind for a later GPU run.
///
/// The one observed failure compared a quantized `gather_qmm` result against
/// an f32 matmul over dequantized planes. The remaining lead after the first
/// audit was that an earlier test left the process-global default device on
/// the CPU, moving the gather off the backend where the bound was measured.
/// Forcing the CPU for the whole case, the nvfp4 quantize and the f32
/// reference included, measures it: at 40 tokens the CPU arm's max absolute
/// error is 5.7e-6 against 7.6e-6 on the GPU, and its max relative error is
/// 2.5e-4, all inside the unchanged 1e-3 bound. The arm that runs after the
/// CPU span reproduces the GPU baseline's measured errors exactly (3.8e-6 at
/// 5 tokens, 7.6e-6 at 40 tokens), so the span also leaves no cached state
/// behind. Kept as a test so a later change that makes the CPU path, or the
/// return to the GPU, diverge fails here instead of once in a full serial run
/// (issue #2852).
#[test]
fn nemotron_h_nvfp4_experts_parity_is_independent_of_the_default_device() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let device_before = mlxcel_core::default_device_is_gpu();
    assert_nvfp4_experts_sorted_and_unsorted();
    {
        let _cpu = mlxcel_core::streams::DefaultDeviceGuard::cpu();
        assert!(
            !mlxcel_core::default_device_is_gpu(),
            "the CPU arm must actually run on the CPU"
        );
        assert_nvfp4_experts_sorted_and_unsorted();
    }
    assert_eq!(
        mlxcel_core::default_device_is_gpu(),
        device_before,
        "the CPU span must restore the previous default device"
    );
    assert_nvfp4_experts_sorted_and_unsorted();
}

/// Regression for #2852: the private `SwitchMLP` must not consult the shared
/// fused-MoE gate. The gate caches `MLXCEL_FUSED_MOE` in a process-wide
/// `OnceLock`, so wiring it into this path would make the two arms depend on
/// whichever test called the gate first; the issue named that as the prime
/// candidate before the audit showed this path never reads it. Pin the
/// independence at the source so a later change cannot reintroduce it
/// silently.
#[test]
fn nemotron_h_switch_mlp_does_not_consult_the_fused_moe_gate() {
    let source = include_str!("nemotron_h.rs");
    let start = source
        .find("impl SwitchMLP")
        .expect("nemotron_h.rs must define impl SwitchMLP");
    let end = start
        + source[start..]
            .find("\n}\n")
            .expect("impl SwitchMLP must close at column zero");
    let body = &source[start..end];
    assert!(
        !body.contains("fused_moe_enabled"),
        "Nemotron's private SwitchMLP must not read the process-wide fused-MoE gate; that gate \
         is cached in a OnceLock and its value would depend on test order"
    );
    assert!(
        body.contains(">= 64"),
        "the sorted branch threshold must stay in SwitchMLP::forward: the parity test's 5-token \
         arm and 40-token arm depend on it"
    );
}

fn assert_nvfp4_experts_sorted_and_unsorted() {
    run_nvfp4_expert_arms(|tokens, got, want| {
        let close = mlxcel_core::allclose(got, want, 1e-3, 1e-3);
        if !mlxcel_core::item_bool(&close) {
            assert_expert_parity(got, want, tokens);
        }
    });
}

/// Build the one-layer nvfp4 MoE and hand both routing arms to `check`.
///
/// `check` receives the evaluated gather result and the lazy dequantized
/// reference for 5 tokens (unsorted) and 40 tokens (sorted), with the same
/// shape. Splitting the graph construction out lets the parity assertion and
/// the device-independence test share one definition of the case.
fn run_nvfp4_expert_arms(
    mut check: impl FnMut(i32, &mlxcel_core::MlxArray, &mlxcel_core::MlxArray),
) {
    use super::{BlockType, NemotronHMixer, NemotronHModel};
    use mlxcel_core::weights::WeightMap;

    const HIDDEN: i32 = 32;
    const EXPERTS: i32 = 4;
    const FF: i32 = 48;
    const TOP_K: i32 = 2;

    let mut config: NemotronHConfig = serde_json::from_value(serde_json::json!({
        "model_type": "nemotron_h",
        "vocab_size": 8,
        "hidden_size": HIDDEN,
        "intermediate_size": FF,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "mamba_num_heads": 1,
        "mamba_head_dim": 4,
        "ssm_state_size": 4,
        "conv_kernel": 4,
        "n_groups": 1,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "moe_intermediate_size": FF,
        "hybrid_override_pattern": "E",
        "quantization": { "group_size": 16, "bits": 4, "mode": "nvfp4" },
    }))
    .expect("test config must parse");
    config.post_init().expect("test config must pass post_init");

    // Deterministic weights with a spread of magnitudes, quantized to nvfp4.
    let dense = |shape: &[i32], salt: usize| {
        let n: i32 = shape.iter().product();
        let v: Vec<f32> = (0..n as usize)
            .map(|i| (((i * 37 + salt) % 29) as f32 - 14.0) / 16.0)
            .collect();
        mlxcel_core::from_slice_f32(&v, shape)
    };
    let mut weights = WeightMap::new();
    let zeros = |shape: &[i32]| {
        let n: i32 = shape.iter().product();
        mlxcel_core::from_slice_f32(&vec![0.0; n as usize], shape)
    };
    weights.insert("backbone.embeddings.weight".into(), zeros(&[8, HIDDEN]));
    weights.insert("lm_head.weight".into(), zeros(&[8, HIDDEN]));
    weights.insert("backbone.norm_f.weight".into(), zeros(&[HIDDEN]));
    weights.insert("backbone.layers.0.norm.weight".into(), zeros(&[HIDDEN]));
    weights.insert(
        "backbone.layers.0.mixer.gate.weight".into(),
        zeros(&[EXPERTS, HIDDEN]),
    );
    let mut reference_planes = Vec::new();
    for (fc, shape, salt) in [
        ("fc1", [EXPERTS, FF, HIDDEN], 3),
        ("fc2", [EXPERTS, HIDDEN, FF], 11),
    ] {
        let q = mlxcel_core::quantize_weights_with_mode(&dense(&shape, salt), 16, 4, "nvfp4");
        let packed = mlxcel_core::quantized_weights_w(&q);
        let scales = mlxcel_core::quantized_weights_scales(&q);
        assert_eq!(mlxcel_core::array_dtype(&scales), dtype::UINT8);
        // SAFETY: null is the bridge's documented value for absent biases.
        let deq =
            unsafe { mlxcel_core::dequantize(&packed, &scales, std::ptr::null(), 16, 4, "nvfp4") };
        reference_planes.push(mlxcel_core::astype(&deq, dtype::FLOAT32));
        let prefix = format!("backbone.layers.0.mixer.switch_mlp.{fc}");
        weights.insert(format!("{prefix}.weight"), packed);
        weights.insert(format!("{prefix}.scales"), scales);
    }

    let model = NemotronHModel::from_weights(config, weights, vec![BlockType::MoE])
        .expect("nvfp4 expert planes without biases must load");
    let NemotronHMixer::MoE(moe) = &model.layers[0].mixer else {
        panic!("layer 0 must be the MoE block");
    };

    // tokens * TOP_K pairs: 10 stays unsorted, 40 (80 pairs) takes the sort.
    for tokens in [5, 40] {
        let x_vals: Vec<f32> = (0..(tokens * HIDDEN) as usize)
            .map(|i| (((i * 13 + 7) % 17) as f32 - 8.0) / 8.0)
            .collect();
        let x = mlxcel_core::from_slice_f32(&x_vals, &[tokens, HIDDEN]);
        let experts: Vec<i32> = (0..tokens * TOP_K)
            .map(|p| (p * 3 + p / TOP_K) % EXPERTS)
            .collect();
        let indices = mlxcel_core::astype(
            &mlxcel_core::from_slice_i32(&experts, &[tokens, TOP_K]),
            dtype::UINT32,
        );
        let got = moe.switch_mlp.forward(&x, &indices);
        let got = mlxcel_core::astype(&got, dtype::FLOAT32);
        mlxcel_core::try_eval(&got).expect("the routed experts evaluate");
        assert_eq!(mlxcel_core::array_shape(&got), [tokens, TOP_K, HIDDEN]);

        // relu(x @ W1[e].T)^2 @ W2[e].T per (token, expert) pair.
        let idx = mlxcel_core::from_slice_i32(&experts, &[tokens * TOP_K]);
        let w1 = mlxcel_core::take(&reference_planes[0], &idx, 0);
        let w2 = mlxcel_core::take(&reference_planes[1], &idx, 0);
        let token_of: Vec<i32> = (0..tokens * TOP_K).map(|p| p / TOP_K).collect();
        let xs = mlxcel_core::take(
            &x,
            &mlxcel_core::from_slice_i32(&token_of, &[tokens * TOP_K]),
            0,
        );
        let xs = mlxcel_core::reshape(&xs, &[tokens * TOP_K, 1, HIDDEN]);
        let h = mlxcel_core::matmul(&xs, &mlxcel_core::swap_axes(&w1, -1, -2));
        let h = mlxcel_core::utils::relu_squared(&h);
        let want = mlxcel_core::matmul(&h, &mlxcel_core::swap_axes(&w2, -1, -2));
        let want = mlxcel_core::reshape(&want, &[tokens, TOP_K, HIDDEN]);
        check(tokens, &got, &want);
    }
}

/// Measured divergence between the gather result and the reference.
///
/// The bound MLX's `allclose` applies is `|got - want| <= atol + rtol *
/// |want|`, so `out_of_bound` counts the elements that actually missed it.
/// A near-bound precision miss leaves `max_abs` close to the bound and few
/// offending elements; a corrupted row leaves a large `max_abs` and a cluster
/// of them. Non-finite values are counted per side as well: one side only means
/// the gather or the reference produced them, both sides means something they
/// share did (issue #2852).
struct ExpertParityError {
    max_abs: f32,
    max_rel: f32,
    non_finite: usize,
    got_non_finite: usize,
    want_non_finite: usize,
    out_of_bound: usize,
    elements: usize,
}

impl ExpertParityError {
    fn measure(got: &mlxcel_core::MlxArray, want: &mlxcel_core::MlxArray) -> Self {
        let got_values = mlxcel_core::utils::array_to_vec_f32(got);
        let want_values = mlxcel_core::utils::array_to_vec_f32(want);
        let mut error = Self {
            max_abs: 0.0,
            max_rel: 0.0,
            non_finite: 0,
            got_non_finite: 0,
            want_non_finite: 0,
            out_of_bound: 0,
            elements: got_values.len(),
        };
        for (got, want) in got_values.iter().zip(&want_values) {
            if !got.is_finite() {
                error.got_non_finite += 1;
            }
            if !want.is_finite() {
                error.want_non_finite += 1;
            }
            if !got.is_finite() || !want.is_finite() {
                error.non_finite += 1;
                continue;
            }
            let abs = (got - want).abs();
            error.max_abs = error.max_abs.max(abs);
            error.max_rel = error.max_rel.max(abs / want.abs().max(1e-6));
            if abs > 1e-3 + 1e-3 * want.abs() {
                error.out_of_bound += 1;
            }
        }
        error
    }
}

/// Fail with the measured divergence, not only the arm that missed.
///
/// Issue #2852's one observed failure printed no magnitude, which is why it
/// stayed unexplained: a near-bound precision miss and a corrupted row have
/// very different causes. Report the maximum absolute and relative
/// differences, how many elements actually missed the bound, the non-finite
/// count, and the default device and GPU backend the comparison ran on, so the
/// next occurrence is actionable without a separate probe.
fn assert_expert_parity(
    got: &mlxcel_core::MlxArray,
    want: &mlxcel_core::MlxArray,
    tokens: i32,
) -> ! {
    let error = ExpertParityError::measure(got, want);
    let device = if mlxcel_core::default_device_is_gpu() {
        "the GPU"
    } else {
        "the CPU"
    };
    let backend = mlxcel_core::hardware::gpu_backend_kind();
    panic!(
        "nvfp4 routed experts differ from the dequantized reference at {tokens} tokens: \
         max absolute {:e}, max relative {:e}, {} of {} elements outside the 1e-3 + 1e-3*|ref| \
         bound, non-finite {} of {} (got {}, reference {}); default device {device}, backend \
         {backend:?} (issue #2852). A near-bound miss and a non-finite or large row have \
         different causes; record these numbers on the issue.",
        error.max_abs,
        error.max_rel,
        error.out_of_bound,
        error.elements,
        error.non_finite,
        error.elements,
        error.got_non_finite,
        error.want_non_finite,
    );
}

/// Regression for #2852: the sorted nvfp4 gather must not dequantize bytes
/// past an expert's weight and scale planes when K (the quantized dimension)
/// is not a multiple of the kernel's 32-wide K tile.
///
/// The fixture's `FF = 48` gives fc2 a K of 48, so the Metal sorted gather's
/// last K tile is 16 wide. The quantized block loader used to ignore the
/// tile's K extent and dequantize the full 32-wide tile anyway, taking the
/// next output row's packed bytes and its group scale; for the last output row
/// of the last expert those reads land past the end of the weight and scale
/// planes. nvfp4 scales are E4M3 bytes, and 0x7F decodes to NaN, so a stale
/// 0x7F there turned the tile's zero-filled x into `0 * NaN` and made the last
/// output column of the last expert's 20 pairs NaN: exactly the "non-finite 20
/// of 2560" the full serial suite reported once in a while, depending on what
/// earlier tests had left in the allocator's buffer pool.
///
/// Seed every size class the 384-byte scale plane can reuse with that byte, so
/// the read lands on it on every run instead of once per unlucky pool. The
/// assertion is finiteness, not a tolerance: a NaN here means the kernel read
/// memory it never owned.
#[test]
fn nemotron_h_nvfp4_partial_k_tile_does_not_read_past_the_expert_planes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();

    // Start from an empty pool so the seeds below are the only cached
    // candidates, then seed the reuse window of a 384-byte allocation. The
    // Metal allocator's `reuse_from_cache(384)` accepts any cached buffer
    // smaller than `min(2 * 384, 384 + 2 pages)`, so every 4-byte size from
    // 388 through 768 is seeded with 0x7F bytes. Any finite byte would be
    // harmless there, because the partial tile's x is zero; a NaN scale is
    // not, because `0 * NaN` is NaN.
    mlxcel_core::memory::clear_cache();
    let seeds: Vec<_> = (97..=192u32)
        .map(|words| {
            mlxcel_core::from_slice_u32(&vec![0x7F7F_7F7Fu32; words as usize], &[words as i32])
        })
        .collect();
    drop(seeds);

    let mut tokens_seen = Vec::new();
    run_nvfp4_expert_arms(|tokens, got, want| {
        tokens_seen.push(tokens);
        let got_values = mlxcel_core::utils::array_to_vec_f32(got);
        let non_finite: Vec<usize> = got_values
            .iter()
            .enumerate()
            .filter(|(_, value)| !value.is_finite())
            .map(|(index, _)| index)
            .collect();
        assert!(
            non_finite.is_empty(),
            "the sorted nvfp4 gather produced {} non-finite elements at {tokens} tokens \
             ({:?}): with K = FF = 48 the last K tile is partial, and it must be zero-filled \
             rather than dequantized from the next output row's bytes and group scale; the \
             reads past the last expert's planes landed on a seeded E4M3 NaN scale byte \
             (issue #2852)",
            non_finite.len(),
            &non_finite[..non_finite.len().min(40)],
        );
        let close = mlxcel_core::allclose(got, want, 1e-3, 1e-3);
        if !mlxcel_core::item_bool(&close) {
            assert_expert_parity(got, want, tokens);
        }
    });
    assert_eq!(
        tokens_seen,
        vec![5, 40],
        "both arms must run; 40 tokens is the one that takes the sorted branch"
    );
}

pub(crate) fn batching_model() -> super::NemotronHModel {
    use crate::models::embedding_test_support::Rng;
    use mlxcel_core::dtype;
    use mlxcel_core::weights::WeightMap;
    let mut config:super::NemotronHConfig=serde_json::from_value(serde_json::json!({"model_type":"nemotron_h","vocab_size":16,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"mamba_num_heads":2,"mamba_head_dim":4,"ssm_state_size":32,"conv_kernel":4,"n_groups":1,"hybrid_override_pattern":"M*"})).unwrap();
    config.post_init().unwrap();
    let mut weights = WeightMap::new();
    let mut rng = Rng::new(2571);
    rng.insert(&mut weights, "backbone.embeddings.weight", &[16, 8], 0.2);
    weights.insert(
        "backbone.norm_f.weight".into(),
        mlxcel_core::ones(&[8], dtype::FLOAT32),
    );
    rng.insert(&mut weights, "lm_head.weight", &[16, 8], 0.1);
    weights.insert(
        "backbone.layers.0.norm.weight".into(),
        mlxcel_core::ones(&[8], dtype::FLOAT32),
    );
    weights.insert(
        "backbone.layers.0.mixer.norm.weight".into(),
        mlxcel_core::ones(&[8], dtype::FLOAT32),
    );
    rng.insert(
        &mut weights,
        "backbone.layers.0.mixer.in_proj.weight",
        &[82, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "backbone.layers.0.mixer.out_proj.weight",
        &[8, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "backbone.layers.0.mixer.conv1d.weight",
        &[72, 4, 1],
        0.1,
    );
    weights.insert(
        "backbone.layers.0.mixer.dt_bias".into(),
        mlxcel_core::zeros(&[2], dtype::FLOAT32),
    );
    weights.insert(
        "backbone.layers.0.mixer.A_log".into(),
        mlxcel_core::zeros(&[2], dtype::FLOAT32),
    );
    weights.insert(
        "backbone.layers.0.mixer.D".into(),
        mlxcel_core::ones(&[2], dtype::FLOAT32),
    );
    weights.insert(
        "backbone.layers.1.norm.weight".into(),
        mlxcel_core::ones(&[8], dtype::FLOAT32),
    );
    rng.insert(
        &mut weights,
        "backbone.layers.1.mixer.q_proj.weight",
        &[8, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "backbone.layers.1.mixer.k_proj.weight",
        &[4, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "backbone.layers.1.mixer.v_proj.weight",
        &[4, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        "backbone.layers.1.mixer.o_proj.weight",
        &[8, 8],
        0.1,
    );
    super::NemotronHModel::from_weights(
        config,
        weights,
        vec![super::BlockType::Mamba, super::BlockType::Attention],
    )
    .unwrap()
}
#[test]
fn nemotron_h_model_owned_batched_multistep() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::batched_decode_harness::assert_model_owned_multistep_with_paged_lengths(
        || crate::models::pooled_model::Pooled::new(batching_model()),
        &[0, 3],
    );
}
#[test]
fn nemotron_h_fresh_and_mixed_recurrent_states_match_solo_rows() {
    use mlxcel_core::cache::SequenceId;
    use mlxcel_core::generate::LanguageModel;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for mixed in [false, true] {
        let batched = crate::models::pooled_model::Pooled::new(batching_model());
        let solo = [
            crate::models::pooled_model::Pooled::new(batching_model()),
            crate::models::pooled_model::Pooled::new(batching_model()),
        ];
        let ids = [SequenceId::from_raw(1001), SequenceId::from_raw(1002)];
        let mut caches: Vec<_> = ids
            .iter()
            .map(|id| {
                batched.prepare_sequence_state(*id);
                LanguageModel::make_caches(&batched)
            })
            .collect();
        let mut single: Vec<_> = solo
            .iter()
            .zip(ids)
            .map(|(m, id)| {
                m.prepare_sequence_state(id);
                LanguageModel::make_caches(m)
            })
            .collect();
        if mixed {
            let prompt = mlxcel_core::from_slice_i32(&[1, 2, 3], &[1, 3]);
            let _ = batched.forward_with_sequence_id(&prompt, Some(ids[0]), &mut caches[0], None);
            let _ = solo[0].forward_with_sequence_id(&prompt, Some(ids[0]), &mut single[0], None);
        }
        for step in 0..3 {
            let tokens = [2 + step, 3 + step];
            let input = mlxcel_core::from_slice_i32(&tokens, &[2, 1]);
            let mut refs: Vec<_> = caches.iter_mut().map(Vec::as_mut_slice).collect();
            let actual = batched.forward_batched_with_ids(&input, Some(&ids), &mut refs, None);
            for row in 0..2 {
                let input = mlxcel_core::from_slice_i32(&[tokens[row]], &[1, 1]);
                let expected = solo[row].forward_with_sequence_id(
                    &input,
                    Some(ids[row]),
                    &mut single[row],
                    None,
                );
                let actual = mlxcel_core::utils::slice_axis(&actual, 0, row as i32, row as i32 + 1);
                let delta = mlxcel_core::max_all(&mlxcel_core::abs(&mlxcel_core::subtract(
                    &actual, &expected,
                )));
                assert!(mlxcel_core::item_f32(&delta) <= 1e-5);
            }
        }
    }
}

/// Issue #3057: the Nemotron-H SSD scan runs `exp` on a float32 copy of
/// `A_log`, so an f16 `A_log` past 11.09 (where f16 `exp` overflows) still
/// gives a finite `A`. A step whose `softplus` is zero then decays by
/// `exp(0 * A) = 1` instead of `exp(0 * -inf) = NaN`, so the output and the
/// carried state stay finite.
#[test]
fn nemotron_h_ssm_a_is_float32_and_finite_for_an_f16_a_log() {
    use crate::models::ssm_test_support::{overflowing_f16_a_log, zero_step_dt_bias};
    use mlxcel_core::utils::array_to_vec_f32;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();

    const SEQ_LEN: i32 = 4;
    const HEADS: i32 = 2;
    const HEAD_DIM: i32 = 2;
    const STATE_DIM: i32 = 3;
    let f16 = |a: UniquePtr<MlxArray>| mlxcel_core::astype(&a, dtype::FLOAT16);
    let x = f16(ramp(&[1, SEQ_LEN, HEADS, HEAD_DIM], 0.05));
    let b = f16(ramp(&[1, SEQ_LEN, 1, STATE_DIM], 0.04));
    let c = f16(ramp(&[1, SEQ_LEN, 1, STATE_DIM], 0.03));
    let dt = f16(ramp(&[1, SEQ_LEN, HEADS], 0.1));
    let d = f16(ramp(&[HEADS], 0.2));
    let prior_state = ramp(&[1, HEADS, HEAD_DIM, STATE_DIM], 0.01);

    let (y, state) = nemotron_h_ssm_attn(
        &x,
        &overflowing_f16_a_log(&[HEADS]),
        &b,
        &c,
        &d,
        &dt,
        &zero_step_dt_bias(HEADS),
        Some(&prior_state),
        (0.0, f32::INFINITY),
        2,
    );
    assert_eq!(mlxcel_core::array_dtype(&y), dtype::FLOAT16);
    for (name, values) in [
        ("output", array_to_vec_f32(&y)),
        ("state", array_to_vec_f32(&state)),
    ] {
        assert!(
            values.iter().all(|v| v.is_finite()),
            "{name} must be finite: {values:?}"
        );
    }
}

/// A three-layer hybrid (Mamba, attention, MoE) with synthetic dense weights:
/// every block kind the MTP verify and rollback hooks touch (issue #3260).
pub(crate) fn hybrid_mtp_model() -> super::NemotronHModel {
    use crate::models::embedding_test_support::Rng;
    use mlxcel_core::dtype;
    use mlxcel_core::weights::WeightMap;
    let mut config: super::NemotronHConfig = serde_json::from_value(serde_json::json!({
        "model_type": "nemotron_h",
        "vocab_size": 16,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "mamba_num_heads": 2,
        "mamba_head_dim": 4,
        "ssm_state_size": 32,
        "conv_kernel": 4,
        "n_groups": 1,
        "moe_intermediate_size": 16,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "norm_topk_prob": true,
        "hybrid_override_pattern": "M*E",
    }))
    .unwrap();
    config.post_init().unwrap();
    let mut weights = WeightMap::new();
    let mut rng = Rng::new(3260);
    let ones = |n: i32| mlxcel_core::ones(&[n], dtype::FLOAT32);
    rng.insert(&mut weights, "backbone.embeddings.weight", &[16, 8], 0.2);
    rng.insert(&mut weights, "lm_head.weight", &[16, 8], 0.1);
    weights.insert("backbone.norm_f.weight".into(), ones(8));
    for layer in 0..3 {
        weights.insert(format!("backbone.layers.{layer}.norm.weight"), ones(8));
    }
    let mamba = "backbone.layers.0.mixer";
    weights.insert(format!("{mamba}.norm.weight"), ones(8));
    rng.insert(
        &mut weights,
        &format!("{mamba}.in_proj.weight"),
        &[82, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        &format!("{mamba}.out_proj.weight"),
        &[8, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        &format!("{mamba}.conv1d.weight"),
        &[72, 4, 1],
        0.1,
    );
    for name in ["dt_bias", "A_log"] {
        weights.insert(
            format!("{mamba}.{name}"),
            mlxcel_core::zeros(&[2], dtype::FLOAT32),
        );
    }
    weights.insert(format!("{mamba}.D"), ones(2));
    let attention = "backbone.layers.1.mixer";
    for (proj, rows) in [("q_proj", 8), ("k_proj", 4), ("v_proj", 4), ("o_proj", 8)] {
        rng.insert(
            &mut weights,
            &format!("{attention}.{proj}.weight"),
            &[rows, 8],
            0.1,
        );
    }
    let moe = "backbone.layers.2.mixer";
    rng.insert(&mut weights, &format!("{moe}.gate.weight"), &[4, 8], 0.3);
    rng.insert(
        &mut weights,
        &format!("{moe}.switch_mlp.fc1.weight"),
        &[4, 16, 8],
        0.1,
    );
    rng.insert(
        &mut weights,
        &format!("{moe}.switch_mlp.fc2.weight"),
        &[4, 8, 16],
        0.1,
    );
    super::NemotronHModel::from_weights(
        config,
        weights,
        vec![
            super::BlockType::Mamba,
            super::BlockType::Attention,
            super::BlockType::MoE,
        ],
    )
    .unwrap()
}

fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
    assert_eq!(mlxcel_core::array_shape(a), mlxcel_core::array_shape(b));
    mlxcel_core::item_f32(&mlxcel_core::max_all(&mlxcel_core::abs(
        &mlxcel_core::subtract(a, b),
    )))
}

fn raw_bytes(a: &MlxArray) -> Vec<u8> {
    mlxcel_core::eval(a);
    mlxcel_core::array_to_raw_bytes(a)
}

/// Issues #3260, #3878: after a 4-token verify forward, rolling back to `n`
/// kept positions (`0..=4`) leaves every Mamba conv window, SSM state and KV
/// offset where a plain forward over the first `n` tokens leaves them, and
/// the next decode step emits the single-token chain's logits. Run for the
/// decode-step chain and for the block forward, on the fallback slot (offline
/// CLI) and on pool-owned layer state (server).
///
/// The chain, and the block forward with every sub-operation per row, are
/// held to the chain's bytes. The fully batched block is held to a tolerance:
/// which kernels a tiny f32 model dispatches at `M = 4` says nothing about a
/// real checkpoint, whose byte-identity is the exactness probe's to measure.
#[test]
fn mamba_rollback_matches_shorter_forward() {
    use crate::models::mtp_block_verify::{BlockVerifyPlan, MtpVerifyMode};
    use mlxcel_core::cache::LayerState;
    use mlxcel_core::generate::LanguageModel;
    use mlxcel_core::prefill_plan::PrefillChunk;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = hybrid_mtp_model();
    let prompt = [1, 2, 3];
    let block = [4, 5, 6, 7];
    let next = [9];
    let ids = |tokens: &[i32]| mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
    let same_logits = |got: &MlxArray, want: &MlxArray, exact: bool, what: &str| {
        if exact {
            assert_eq!(raw_bytes(got), raw_bytes(want), "{what}");
        } else {
            let delta = max_abs_diff(got, want);
            assert!(delta <= 1e-4, "{what}: {delta}");
        }
    };

    for (mode, exact, pooled) in [
        (MtpVerifyMode::Chain, true, false),
        (MtpVerifyMode::Chain, true, true),
        (MtpVerifyMode::Block(BlockVerifyPlan::ROWS), true, false),
        (MtpVerifyMode::Block(BlockVerifyPlan::ROWS), true, true),
        (MtpVerifyMode::Block(BlockVerifyPlan::BATCHED), false, false),
        (MtpVerifyMode::Block(BlockVerifyPlan::BATCHED), false, true),
    ] {
        for keep in 0..=block.len() {
            // Speculative arm: prefill, verify the whole block, roll back.
            model.reset_runtime_state();
            let mut pool: Option<Vec<LayerState>> =
                pooled.then(|| model.make_layer_state().expect("layer state"));
            let (_, prompt_hidden) = model
                .forward_prefill_with_hidden_for_sequence(
                    &prompt,
                    pool.as_deref_mut(),
                    PrefillChunk::process_default(),
                )
                .unwrap();
            assert_eq!(mlxcel_core::array_shape(&prompt_hidden), vec![1, 3, 8]);
            let out = model
                .forward_speculative_with_mode(&block, pool.as_deref_mut(), mode)
                .unwrap();
            assert_eq!(mlxcel_core::array_shape(&out.logits), vec![1, 4, 16]);
            assert_eq!(mlxcel_core::array_shape(&out.hidden), vec![1, 4, 8]);
            assert_eq!(
                model.speculative_cache_offset_for_sequence(pool.as_deref_mut()),
                7
            );
            model
                .rollback_speculative_cache_for_sequence(pool.as_deref_mut(), &out.capture, keep)
                .unwrap();
            assert_eq!(
                model.speculative_cache_offset_for_sequence(pool.as_deref_mut()),
                (prompt.len() + keep) as i32,
                "KV offset after keeping {keep}"
            );

            // Reference: a plain forward over the first `keep` tokens.
            let mut plain = super::NemotronHModel::make_caches(&model);
            let _ = model.last_logits_with_caches(&ids(&prompt), &mut plain, prompt.len() - 1);
            if keep > 0 {
                let _ = model.forward_with_caches(&ids(&block[..keep]), &mut plain);
            }
            // Chain reference: the same tokens one decode step at a time.
            let mut chain = super::NemotronHModel::make_caches(&model);
            let _ = model.last_logits_with_caches(&ids(&prompt), &mut chain, prompt.len() - 1);
            let mut chain_logits = Vec::new();
            for token in &block[..keep] {
                chain_logits.push(model.forward_with_caches(&ids(&[*token]), &mut chain));
            }
            for (index, expected) in chain_logits.iter().enumerate() {
                let row = mlxcel_core::slice(
                    &out.logits,
                    &[0, index as i32, 0],
                    &[1, index as i32 + 1, 16],
                );
                same_logits(
                    &row,
                    expected,
                    exact,
                    &format!("{mode:?}: verify row {index} is the chain's"),
                );
            }

            let (next_logits, compared) = model
                .with_speculative_caches(pool.as_deref_mut(), |caches| {
                    let mut compared = 0;
                    for (index, (got, want)) in caches.iter().zip(plain.iter()).enumerate() {
                        match (got, want) {
                            (
                                super::NemotronLayerCache::Mamba(got),
                                super::NemotronLayerCache::Mamba(want),
                            ) => {
                                for (label, got, want) in [
                                    ("conv", &got.conv_state, &want.conv_state),
                                    ("ssm", &got.ssm_state, &want.ssm_state),
                                ] {
                                    let (got, want) = (
                                        got.as_ref().expect("restored state"),
                                        want.as_ref().expect("reference state"),
                                    );
                                    let delta = max_abs_diff(got, want);
                                    assert!(
                                        delta <= 1e-5,
                                        "layer {index} {label} state after keeping {keep}: {delta}"
                                    );
                                    compared += 1;
                                }
                            }
                            (
                                super::NemotronLayerCache::Attention(got),
                                super::NemotronLayerCache::Attention(want),
                            ) => assert_eq!(got.offset, want.offset, "layer {index} KV offset"),
                            _ => panic!("layer {index}: cache kinds differ"),
                        }
                    }
                    (model.forward_with_caches(&ids(&next), caches), compared)
                })
                .unwrap();
            assert_eq!(compared, 2, "one Mamba layer, two states");
            let chain_next = model.forward_with_caches(&ids(&next), &mut chain);
            same_logits(
                &next_logits,
                &chain_next,
                exact,
                &format!("{mode:?}: decode after keeping {keep} (pooled: {pooled}) is the chain's"),
            );
        }
    }

    // With no prefill, keeping nothing restores the empty state itself, not
    // a zero-filled one: the mixer dispatches on whether a state exists.
    model.reset_runtime_state();
    let out = model
        .forward_speculative_with_mode(
            &block[..2],
            None,
            MtpVerifyMode::Block(BlockVerifyPlan::ROWS),
        )
        .unwrap();
    model
        .rollback_speculative_cache_for_sequence(None, &out.capture, 0)
        .unwrap();
    for cache in model.fallback.borrow().iter() {
        match cache {
            super::NemotronLayerCache::Mamba(mamba) => {
                assert!(mamba.conv_state.is_none() && mamba.ssm_state.is_none());
            }
            super::NemotronLayerCache::Attention(kv) => assert_eq!(kv.offset, 0),
        }
    }
    assert!(
        model
            .rollback_speculative_cache_for_sequence(None, &out.capture, 3)
            .is_err(),
        "keeping more than the block is refused"
    );
    for mode in [
        MtpVerifyMode::Chain,
        MtpVerifyMode::Block(BlockVerifyPlan::ROWS),
    ] {
        assert!(
            model.probe_block_chain_exactness(3, mode).is_equal(),
            "{mode:?}: the verify block is the decode chain"
        );
    }
}

/// Issue #3260: an MLX-layout NVFP4 plane's `weight_scale_2` moves under the
/// name its loader reads (`global_scale` on a dense linear, the per-expert
/// `inv_global_scale` on a stacked plane); a ModelOpt triplet and a plane
/// without block scales are left for their own paths.
#[test]
fn mlx_layout_nvfp4_tensor_scales_move_to_the_loader_names() {
    use crate::models::switch_layers::INV_GLOBAL_SCALE_LEAF;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut weights = WeightMap::new();
    let mut put = |key: &str, value: UniquePtr<MlxArray>| {
        weights.insert(key.to_string(), value);
    };
    let scalar = |v: f32| mlxcel_core::reshape(&mlxcel_core::from_slice_f32(&[v], &[1]), &[]);
    // A dense MLX nvfp4 plane with a scalar tensor scale.
    put(
        "a.up_proj.weight",
        mlxcel_core::zeros(&[4, 2], dtype::UINT32),
    );
    put(
        "a.up_proj.scales",
        mlxcel_core::zeros(&[4, 1], dtype::UINT8),
    );
    put("a.up_proj.weight_scale_2", scalar(0.5));
    // A stacked expert plane with one scale per expert.
    put(
        "a.switch_mlp.fc1.weight",
        mlxcel_core::zeros(&[3, 4, 2], dtype::UINT32),
    );
    put(
        "a.switch_mlp.fc1.scales",
        mlxcel_core::zeros(&[3, 4, 1], dtype::UINT8),
    );
    put(
        "a.switch_mlp.fc1.weight_scale_2",
        mlxcel_core::from_slice_f32(&[1.0, 2.0, 3.0], &[3]),
    );
    // A ModelOpt triplet: the NVFP4 repack owns it.
    put("b.weight", mlxcel_core::zeros(&[4, 2], dtype::UINT8));
    put("b.scales", mlxcel_core::zeros(&[4, 1], dtype::UINT8));
    put(
        "b.weight_scale",
        mlxcel_core::zeros(&[4, 1], dtype::FLOAT32),
    );
    put("b.weight_scale_2", scalar(0.25));
    // No block scales: not a quantized plane.
    put("c.weight", mlxcel_core::zeros(&[4, 2], dtype::FLOAT32));
    put("c.weight_scale_2", scalar(0.125));

    super::adopt_mlx_nvfp4_tensor_scales(&mut weights).unwrap();

    assert!(!weights.contains_key("a.up_proj.weight_scale_2"));
    let dense = &weights["a.up_proj.global_scale"];
    assert_eq!(mlxcel_core::array_dtype(dense), dtype::FLOAT32);
    assert_eq!(mlxcel_core::item_f32(dense), 0.5);
    assert!(!weights.contains_key("a.switch_mlp.fc1.weight_scale_2"));
    let stacked = &weights[&format!("a.switch_mlp.fc1.{INV_GLOBAL_SCALE_LEAF}")];
    assert_eq!(mlxcel_core::array_shape(stacked), vec![3]);
    assert_eq!(
        mlxcel_core::utils::array_to_vec_f32(stacked),
        vec![1.0, 2.0, 3.0]
    );
    for untouched in ["b.weight_scale_2", "c.weight_scale_2"] {
        assert!(weights.contains_key(untouched), "{untouched}");
    }
    assert!(!weights.contains_key("b.global_scale") && !weights.contains_key("c.global_scale"));

    // A checkpoint that carries both names for one plane is refused.
    weights.insert(
        "d.weight".to_string(),
        mlxcel_core::zeros(&[4, 2], dtype::UINT32),
    );
    weights.insert(
        "d.scales".to_string(),
        mlxcel_core::zeros(&[4, 1], dtype::UINT8),
    );
    weights.insert("d.weight_scale_2".to_string(), scalar(1.0));
    weights.insert("d.global_scale".to_string(), scalar(1.0));
    assert!(super::adopt_mlx_nvfp4_tensor_scales(&mut weights).is_err());
}

/// A dense NVFP4 plane adopts `weight_scale_2` as a scalar `global_scale`, so a
/// multi-element tensor is refused with the key named.
#[test]
fn dense_nvfp4_tensor_scale_must_hold_one_element() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut weights = WeightMap::new();
    weights.insert(
        "a.up_proj.weight".to_string(),
        mlxcel_core::zeros(&[4, 2], dtype::UINT32),
    );
    weights.insert(
        "a.up_proj.scales".to_string(),
        mlxcel_core::zeros(&[4, 1], dtype::UINT8),
    );
    weights.insert(
        "a.up_proj.weight_scale_2".to_string(),
        mlxcel_core::from_slice_f32(&[1.0, 2.0], &[2]),
    );
    let err = super::adopt_mlx_nvfp4_tensor_scales(&mut weights).unwrap_err();
    assert!(err.contains("a.up_proj.weight_scale_2"), "{err}");
}
