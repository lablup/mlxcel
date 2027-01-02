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

//! Shared Gated Delta Rule implementation for linear attention layers.
//!
//! This module provides the core gated delta net primitives used by models
//! that employ hybrid transformer + linear attention architectures.
//!
//! Used by: Qwen3Next, Qwen3.5, Qwen4-Exp, KimiLinear, KimiK3, Glm5Next (through KimiK3's
//! KDA layer), BailingMoeV3, Raon1Mini, Raon1Nano, OlmoHybrid, Omoikane, Mistral5
//!
//! Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/kernels/gated_delta.py

#[path = "gated_delta_sequence.rs"]
pub mod sequence;

use mlxcel_core::utils::{silu, softplus, stack_arrays};
use mlxcel_core::{MlxArray, UniquePtr, dtype};

/// Longest block the chain-parity ops fallback runs as a sequential loop of
/// fused single steps instead of the chunked scan.
///
/// The chunked scan pays a fixed `C - 1 = 63` Horner matmul steps per layer
/// whatever `T` is, so a 2-row verify block costs the same as a 64-row one
/// (measured on GB10 for `qwen3.5-4b-4bit`, issue #1782: about 4400 launches
/// and a fifth of the device time per verify round, twice that when a partial
/// accept replays the accepted rows through the same scan). Below this bound
/// the `T`-step loop launches fewer kernels, scales with the rows the round
/// actually has, and is bit-identical to `T` single-token decode steps, which
/// is the parity contract the Metal chain-parity kernel keeps and the ops
/// fallback used to forfeit. Every shipped speculative block width is 16 or
/// less; a wider block (or a prefill) keeps the chunked scan.
pub const CHAIN_PARITY_SEQUENTIAL_MAX_T: usize = 32;

/// Chunk length for the chunked parallel prefill scan (`gated_delta_chunked`).
///
/// The scan trades the per-token loop's `O(T)` sequential dependency for an
/// `O(T/C + C)` one: `C`-length intra-chunk work done in parallel across all
/// chunks plus a `T/C`-step inter-chunk state scan. `64` follows the standard
/// delta-rule chunk size and keeps the intra-chunk `C x C` matrices small.
const GATED_DELTA_CHUNK_SIZE: usize = 64;

// Cache.
/// Cache for GatedDeltaNet (linear attention) layers.
/// Stores conv1d state and recurrent SSM state.
///
/// Used by: Qwen3Next, Qwen3.5, Qwen4-Exp, KimiLinear
pub struct GatedDeltaCache {
    pub conv_state: Option<UniquePtr<MlxArray>>, // [batch, kernel-1, conv_dim]
    pub state_cache: Option<UniquePtr<MlxArray>>, // [batch, num_v_heads, head_v_dim, head_k_dim]
    pub offset: i32,
}

impl GatedDeltaCache {
    pub fn new() -> Self {
        Self {
            conv_state: None,
            state_cache: None,
            offset: 0,
        }
    }

    pub fn advance(&mut self, step: i32) {
        self.offset += step;
    }

    pub fn snapshot_into(
        &self,
        snapshot: &mut mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        super::recurrent_snapshot::push_optional(
            snapshot,
            format!("{prefix}.conv_state"),
            &self.conv_state,
        );
        super::recurrent_snapshot::push_optional(
            snapshot,
            format!("{prefix}.state_cache"),
            &self.state_cache,
        );
    }

    pub fn restore_from(
        &mut self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        self.conv_state =
            super::recurrent_snapshot::restore_optional(snapshot, format!("{prefix}.conv_state"));
        self.state_cache =
            super::recurrent_snapshot::restore_optional(snapshot, format!("{prefix}.state_cache"));
        self.offset = snapshot.token_len() as i32;
    }
}

impl Default for GatedDeltaCache {
    fn default() -> Self {
        Self::new()
    }
}

/// The GatedDeltaNet tensors of a linear layer, in snapshot order.
///
/// Used by: Qwen3Next, Qwen3.5, Qwen4-Exp
pub(crate) const GATED_DELTA_SLOTS: [&str; 2] = ["conv_state", "state_cache"];

/// Stack-only guard that temporarily moves `GatedDeltaCache` out of a
/// [`mlxcel_core::cache::RecurrentState`] and puts it back on drop.
/// Zero heap allocation per layer/step.
///
/// Used by: Qwen3Next, Qwen3.5
pub(crate) struct GatedDeltaGuard<'a> {
    state: &'a mut mlxcel_core::cache::RecurrentState,
    cache: GatedDeltaCache,
}

impl<'a> GatedDeltaGuard<'a> {
    pub(crate) fn new(state: &'a mut mlxcel_core::cache::RecurrentState) -> Self {
        let cache = GatedDeltaCache {
            conv_state: state.take(GATED_DELTA_SLOTS[0]),
            state_cache: state.take(GATED_DELTA_SLOTS[1]),
            offset: state.offset,
        };
        Self { state, cache }
    }
}

impl std::ops::Deref for GatedDeltaGuard<'_> {
    type Target = GatedDeltaCache;

    fn deref(&self) -> &GatedDeltaCache {
        &self.cache
    }
}

impl std::ops::DerefMut for GatedDeltaGuard<'_> {
    fn deref_mut(&mut self) -> &mut GatedDeltaCache {
        &mut self.cache
    }
}

impl Drop for GatedDeltaGuard<'_> {
    fn drop(&mut self) {
        self.state
            .put(GATED_DELTA_SLOTS[0], self.cache.conv_state.take());
        self.state
            .put(GATED_DELTA_SLOTS[1], self.cache.state_cache.take());
        self.state.offset = self.cache.offset;
    }
}

/// Uniform cache interface over [`mlxcel_core::cache::LayerState`] (scheduler-owned)
/// and `Qwen3NextCache` (pipeline stage executors, tensor-parallel, DFlash),
/// so decoder layers and speculative rollback run directly on both without a
/// lending adapter (issue #3327).
///
/// Used by: Qwen3Next, Qwen3.5
pub trait HybridLayerCache {
    fn layer_offset(&self) -> i32;
    fn as_attention_mut(&mut self) -> Option<&mut mlxcel_core::layers::KVCache>;
    fn with_gated_delta_mut<R>(&mut self, f: impl FnOnce(&mut GatedDeltaCache) -> R) -> Option<R>;
}

impl HybridLayerCache for mlxcel_core::cache::LayerState {
    fn layer_offset(&self) -> i32 {
        self.offset()
    }

    fn as_attention_mut(&mut self) -> Option<&mut mlxcel_core::layers::KVCache> {
        self.as_kv_mut()
    }

    fn with_gated_delta_mut<R>(&mut self, f: impl FnOnce(&mut GatedDeltaCache) -> R) -> Option<R> {
        let recurrent = self.as_recurrent_mut()?;
        let mut guard = GatedDeltaGuard::new(recurrent);
        Some(f(&mut guard))
    }
}

/// Construct a fresh [`mlxcel_core::cache::LayerState`] for a GatedDeltaNet
/// linear layer with its snapshot slots declared.
///
/// Used by: Qwen3Next, Qwen3.5
pub(crate) fn fresh_gated_delta_layer_state() -> mlxcel_core::cache::LayerState {
    mlxcel_core::cache::LayerState::Recurrent(mlxcel_core::cache::RecurrentState::with_slots(
        &GATED_DELTA_SLOTS,
    ))
}

/// Pack a [`GatedDeltaCache`] into a [`mlxcel_core::cache::LayerState::Recurrent`].
///
/// Used by: Qwen3Next, Qwen3.5
pub(crate) fn gated_delta_into_layer_state(
    delta: GatedDeltaCache,
) -> mlxcel_core::cache::LayerState {
    let mut state = mlxcel_core::cache::RecurrentState::with_slots(&GATED_DELTA_SLOTS);
    state.put(GATED_DELTA_SLOTS[0], delta.conv_state);
    state.put(GATED_DELTA_SLOTS[1], delta.state_cache);
    state.offset = delta.offset;
    mlxcel_core::cache::LayerState::Recurrent(state)
}

// Core Functions.
/// Compute gating values from A_log, a, and dt_bias.
/// g = exp(-exp(A_log.astype(float32)) * softplus(a + dt_bias))
///
/// The gate is float32 on every backend. Upstream promotion makes the bf16
/// softplus term float32 when it meets the float32 `exp(A_log)`, but mlxcel's
/// CUDA build types bf16 with f32 as bf16 (`overlays/cuda/mlx/dtype.cpp`), so
/// the term is cast explicitly, as the #2087/#2093 contract asks. On Metal
/// this is the cast MLX inserts itself, so the graph there is unchanged.
///
/// A bf16 gate is wrong in the regime that matters most: near 1 its step is
/// 2^-8, so a long-memory head's `0.9995` becomes `1.0` (no decay at all),
/// and the error compounds through every token of the recurrence. On CUDA
/// this moved the chunked prefill's output 4 to 13% (relative L2) from a
/// float32 gate on SenseNova-Loop-9B and flipped a confident token in its
/// 4-bit trace (issue #3931). The result also stays float32 rather than
/// being cast back to `a.dtype`, so the state accumulation stays float32.
///
/// Used by: Qwen3Next, Qwen3.5, Qwen4-Exp, KimiLinear, KimiK3 and OlmoHybrid
/// (through [`compute_g_lower_bounded`] with `lower_bound = None`)
pub fn compute_g(a_log: &MlxArray, a: &MlxArray, dt_bias: &MlxArray) -> UniquePtr<MlxArray> {
    let a_plus_dt = mlxcel_core::add(a, dt_bias);
    let sp = mlxcel_core::astype(&softplus(&a_plus_dt), dtype::FLOAT32);
    let a_log_f32 = mlxcel_core::astype(a_log, dtype::FLOAT32);
    let exp_a_log = mlxcel_core::exp(&a_log_f32);
    let neg_product = mlxcel_core::negative(&mlxcel_core::multiply(&exp_a_log, &sp));
    mlxcel_core::exp(&neg_product)
}

/// Gating values with an optional lower bound on the log-gate.
///
/// `lower_bound = None` is [`compute_g`] exactly (the same graph, so the two
/// agree bit for bit). With `lower_bound = Some(lb)` the gate is
///
/// ```text
/// g = exp(lb * sigmoid(exp(A_log[h]) * (a + dt_bias[h, :])))
/// ```
///
/// which is the `safe_gate` / `lower_bound` form of FLA's KDA kernels
/// (`chunk_kda` / `fused_recurrent_kda` with `use_gate_in_kernel=True`), as
/// used by Kimi K3 with the published `gate_lower_bound = -5.0`: the log-gate
/// is bounded to `(lb, 0)`, so `g` stays inside `(e^lb, 1)` no matter how
/// large `a` gets, where the softplus form can decay the state to exactly
/// zero. Computed and returned in float32, like [`compute_g`], so the kernel
/// path behind [`gated_delta_ops`] is unchanged: the gate is a plain
/// `[B, T, H, Dk]` (or `[B, T, H]`) float32 input either way.
///
/// Used by: KimiK3, Glm5Next (through `KimiK3DeltaAttention`), BailingMoeV3,
/// Raon1Mini, Raon1Nano, OlmoHybrid (through
/// [`gated_delta_update_with_options`] with `lower_bound = None`)
pub fn compute_g_lower_bounded(
    a_log: &MlxArray,
    a: &MlxArray,
    dt_bias: &MlxArray,
    lower_bound: Option<f32>,
) -> UniquePtr<MlxArray> {
    let Some(lower_bound) = lower_bound else {
        return compute_g(a_log, a, dt_bias);
    };
    // Upcast `a` before the add (issue #3457). Metal promotes bf16 + f32 to
    // f32 on its own, so this is the cast MLX already inserts there and the
    // output is bit-identical; mlxcel's CUDA overlay types bf16 + f32 as bf16
    // and rounded the sum before this cast.
    let a_plus_dt = mlxcel_core::add(&mlxcel_core::astype(a, dtype::FLOAT32), dt_bias);
    let a_plus_dt = mlxcel_core::astype(&a_plus_dt, dtype::FLOAT32);
    let a_log_f32 = mlxcel_core::astype(a_log, dtype::FLOAT32);
    let exp_a_log = mlxcel_core::exp(&a_log_f32);
    let inner = mlxcel_core::sigmoid(&mlxcel_core::multiply(&exp_a_log, &a_plus_dt));
    mlxcel_core::exp(&mlxcel_core::multiply_scalar(&inner, lower_bound))
}

/// Single recurrent step of the gated delta rule.
///
/// Shapes:
///   - q, k: [B, H, Dk]
///   - v: [B, H, Dv]
///   - g: [B, H] or [B, H, Dk] (float32 from compute_g)
///   - beta: [B, H]
///   - state: [B, H, Dv, Dk] (float32)
///
/// Returns: (y: [B, H, Dv] in q dtype, new_state: [B, H, Dv, Dk] in float32)
///
/// When the state or the gate is float32, every operand is cast to float32
/// before the step, on both the fused and the masked path. Upstream MLX
/// promotes bf16 with f32 to f32 on its own, but mlxcel's CUDA overlay
/// (`overlays/cuda/mlx/dtype.cpp`) types it as bf16, which returned a bf16
/// state and rounded long-memory heads on every decode step (issue #3961).
/// Where promotion already gives float32 the casts are the ones MLX inserts.
///
/// Used by: Qwen3Next, Qwen3.5, Qwen4-Exp, KimiLinear, KimiK3, BailingMoeV3
pub fn gated_delta_step(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    g: &MlxArray,
    beta: &MlxArray,
    state: &MlxArray,
    mask: Option<&MlxArray>,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    // Fast path: no mask (common during decode) — use fused C++ kernel
    // Replaces ~26 FFI round-trips with a single call.
    if mask.is_none() {
        let q_dtype = mlxcel_core::array_dtype(q);
        let mut output = mlxcel_core::UniquePtr::null();
        let mut new_state = mlxcel_core::UniquePtr::null();
        unsafe {
            mlxcel_core::fused_gated_delta_decode_step(
                q,
                k,
                v,
                g,
                beta,
                state,
                q_dtype,
                &mut output,
                &mut new_state,
            );
        }
        return (output, new_state);
    }

    // Slow path: mask present (rare — only during batch dim mismatch recovery)
    let q_dtype = mlxcel_core::array_dtype(q);
    // Same float32 promotion as the fused path's `gated_delta_step_operands`,
    // so the returned state dtype does not depend on whether a mask is set.
    let promote = [q, k, v, g, beta, state]
        .iter()
        .any(|x| mlxcel_core::array_dtype(x) == dtype::FLOAT32);
    let promoted = promote.then(|| (PreciseOperands::new(q, k, v, g, beta), to_float32(state)));
    let (q, k, v, g, beta, state) = match &promoted {
        Some((p, s)) => {
            let (q, k, v, g, beta) = p.refs();
            (q, k, v, g, beta, &**s)
        }
        None => (q, k, v, g, beta, state),
    };
    let old_state = mlxcel_core::copy(state);

    // Decay: state = state * g
    let g_ndim = mlxcel_core::array_ndim(g);
    let decay = if g_ndim == 2 {
        let g1 = mlxcel_core::expand_dims(g, -1);
        mlxcel_core::expand_dims(&g1, -1)
    } else if g_ndim == 3 {
        mlxcel_core::expand_dims(g, -2)
    } else {
        panic!("Unsupported gating shape");
    };

    let mut new_state = mlxcel_core::multiply(state, &decay);

    let k_exp = mlxcel_core::expand_dims(k, -2);
    let kv_mem = mlxcel_core::sum_axis(&mlxcel_core::multiply(&new_state, &k_exp), -1, false);

    let beta_exp = mlxcel_core::expand_dims(beta, -1);
    let delta = mlxcel_core::multiply(&mlxcel_core::subtract(v, &kv_mem), &beta_exp);

    let delta_exp = mlxcel_core::expand_dims(&delta, -1);
    new_state = mlxcel_core::add(&new_state, &mlxcel_core::multiply(&k_exp, &delta_exp));

    let q_exp = mlxcel_core::expand_dims(q, -2);
    let y = mlxcel_core::sum_axis(&mlxcel_core::multiply(&new_state, &q_exp), -1, false);

    // Apply mask
    let m = mask.unwrap();
    let m1 = mlxcel_core::expand_dims(m, 1);
    let m2 = mlxcel_core::expand_dims(&m1, 2);
    let m3 = mlxcel_core::expand_dims(&m2, 3);
    let new_state = mlxcel_core::where_cond(&m3, &new_state, &old_state);

    let y = if mlxcel_core::array_dtype(&y) != q_dtype {
        mlxcel_core::astype(&y, q_dtype)
    } else {
        y
    };

    (y, new_state)
}

/// Ops-based implementation for prompt prefill (sequential loop).
///
/// State is initialized as float32 when not provided, and remains float32
/// across timesteps to prevent underflow/overflow with bfloat16 inputs.
///
/// Shapes:
///   - q, k: [B, T, Hk, Dk]
///   - v: [B, T, Hv, Dv]
///   - g: [B, T, Hv] (scalar) or [B, T, Hv, Dk] (vectorized), float32
///   - beta: [B, T, Hv]
///   - state: [B, Hv, Dv, Dk]
///
/// Returns y with shape [B, T, Hv, Dv] in the query dtype and state with
/// shape [B, Hv, Dv, Dk]. The standard Metal kernel stores state in the
/// query dtype. Use [`gated_delta_ops_precise`] to keep float32 state.
///
/// Used by: Qwen3Next, Qwen3.5, Qwen4-Exp, KimiLinear, KimiK3, BailingMoeV3
pub fn gated_delta_ops(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    g: &MlxArray,
    beta: &MlxArray,
    state: Option<&MlxArray>,
    mask: Option<&MlxArray>,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    gated_delta_ops_with_parity(q, k, v, g, beta, state, mask, false, false)
}

/// [`gated_delta_ops`] with the float32 gate and recurrent state kept as
/// float32 on every path.
///
/// The standard Metal kernel casts a float32 `g` and the incoming state to
/// the activation dtype before the dispatch, and stores the outgoing state in
/// that dtype. In bf16 a decay just below 1 has a step of 2^-8, so `0.998`
/// becomes `0.996` and the error compounds once per token in long-memory
/// heads. This variant skips those casts, as a reference that keeps the log
/// decay and the state in float32 requires.
///
/// Used by: Raon1Mini, Raon1Nano (`raon_rda.rs`), [`gated_delta_product`]
pub fn gated_delta_ops_precise(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    g: &MlxArray,
    beta: &MlxArray,
    state: Option<&MlxArray>,
    mask: Option<&MlxArray>,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    gated_delta_ops_with_parity(q, k, v, g, beta, state, mask, false, true)
}

/// The gated delta rule with `R` rank-1 writes per token (DeltaProduct):
///
/// ```text
/// S = g_t * S;  for r in 0..R: S += beta_tr * (v_tr - S k_tr) k_tr^T;  y_t = S q_t
/// ```
///
/// Each token becomes `R` steps of [`gated_delta_ops_precise`], the decay on
/// the first and `g = 1` on the rest, and only the last step's output is kept.
/// `R = 1` is that function exactly. The caller normalizes `q` and `k`.
///
/// - `q`: `[B, T, H, Dk]`
/// - `k`: `[B, T, H, R, Dk]`, `v`: `[B, T, H, R, Dv]`, `beta`: `[B, T, H, R]`
/// - `g`: `[B, T, H]` float32
///
/// Returns `y` (`[B, T, H, Dv]`) and the float32 state (`[B, H, Dv, Dk]`).
///
/// Used by: Mistral5
pub fn gated_delta_product(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    g: &MlxArray,
    beta: &MlxArray,
    state: Option<&MlxArray>,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let s = mlxcel_core::array_shape(k);
    let (b, t, h, r, dk) = (s[0], s[1], s[2], s[3], s[4]);
    let dv = mlxcel_core::array_shape(v)[4];
    let steps = t * r;
    // [B, T, H, R, D] -> [B, T * R, H, D]
    let flat = |x: &MlxArray, d: i32| {
        mlxcel_core::reshape(
            &mlxcel_core::transpose_axes(x, &[0, 1, 3, 2, 4]),
            &[b, steps, h, d],
        )
    };
    let q = mlxcel_core::broadcast_to(&mlxcel_core::expand_dims(q, 2), &[b, t, r, h, dk]);
    let q = mlxcel_core::reshape(&q, &[b, steps, h, dk]);
    let beta = mlxcel_core::transpose_axes(beta, &[0, 1, 3, 2]);
    let beta = mlxcel_core::reshape(&beta, &[b, steps, h]);
    let g = mlxcel_core::astype(&mlxcel_core::expand_dims(g, 2), dtype::FLOAT32);
    let g = if r > 1 {
        let ones = mlxcel_core::full_f32(&[b, t, r - 1, h], 1.0, dtype::FLOAT32);
        mlxcel_core::concatenate(&g, &ones, 2)
    } else {
        g
    };
    let g = mlxcel_core::reshape(&g, &[b, steps, h]);
    let (y, state) =
        gated_delta_ops_precise(&q, &flat(k, dk), &flat(v, dv), &g, &beta, state, None);
    let y = mlxcel_core::reshape(&y, &[b, t, r, h, dv]);
    let y = mlxcel_core::slice(&y, &[0, 0, r - 1, 0, 0], &[b, t, r, h, dv]);
    (mlxcel_core::reshape(&y, &[b, t, h, dv]), state)
}

/// Body of [`gated_delta_ops`] with the chain-parity switch.
///
/// `chain_parity == true` routes the Metal path through the chain-parity
/// kernel (per-step storage-dtype state rounding, issue #1165) so a `T = K`
/// block is bit-identical to `K` consecutive `T = 1` calls. On the ops
/// fallback (CUDA, CPU) the flag routes an unmasked scalar-gated block of at
/// most [`CHAIN_PARITY_SEQUENTIAL_MAX_T`] rows through the sequential loop of
/// fused single steps, which is the same arithmetic as `T` single-token decode
/// calls of [`gated_delta_step`] and therefore bit-identical to them; a wider
/// block keeps the chunked scan (issue #1782).
///
/// Used by: [`gated_delta_ops`], [`gated_delta_update`],
/// [`gated_delta_update_chain_parity`]
#[allow(clippy::too_many_arguments)]
fn gated_delta_ops_with_parity(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    g: &MlxArray,
    beta: &MlxArray,
    state: Option<&MlxArray>,
    mask: Option<&MlxArray>,
    chain_parity: bool,
    preserve_precision: bool,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let shape = mlxcel_core::array_shape(q);
    let b = shape[0];
    let t = shape[1] as usize;
    let hk = shape[2];
    let dk = shape[3];
    let v_shape = mlxcel_core::array_shape(v);
    let hv = v_shape[2];
    let dv = v_shape[3];

    // Initialize state if not provided; use float32 for numerical precision
    // (prevents underflow/overflow in long sequences when input is bfloat16)
    let current_state = if let Some(s) = state {
        mlxcel_core::copy(s)
    } else {
        mlxcel_core::zeros(&[b, hv, dv, dk], dtype::FLOAT32)
    };

    // Metal kernel path: handles both T=1 and T>1 in a single GPU dispatch.
    // The kernel handles GQA internally via hk_idx = hv_idx / (Hv / Hk),
    // so q and k are passed with their original Hk heads (not repeated).
    if mlxcel_core::gated_delta_kernel_available()
        && supports_metal_gated_delta_kernel(hk, hv, dk, dv)
    {
        let mut output = mlxcel_core::UniquePtr::null();
        let mut new_state = mlxcel_core::UniquePtr::null();
        let mask_ptr: *const mlxcel_core::MlxArray = match mask {
            Some(m) => m as *const mlxcel_core::MlxArray,
            None => std::ptr::null(),
        };
        // SAFETY: Metal kernel reads from valid input arrays, writes to output/new_state.
        // mask_ptr is null when mask is None, which the C++ side handles correctly.
        unsafe {
            if packed_prefill_candidate(t, dk, dv, mask.is_some(), chain_parity)
                && packed_prefill_enabled()
            {
                let packed = mlxcel_core::metal_gated_delta_forward_prefill(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    &current_state,
                    preserve_precision,
                    &mut output,
                    &mut new_state,
                );
                tracing::debug!(t, hk, hv, dk, dv, packed, "Metal gated-delta prefill");
            } else if preserve_precision {
                mlxcel_core::metal_gated_delta_forward_precise(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    &current_state,
                    mask_ptr,
                    &mut output,
                    &mut new_state,
                );
            } else if chain_parity {
                warn_if_chain_parity_forfeited_by_shape(g, mask);
                mlxcel_core::metal_gated_delta_forward_chain_parity(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    &current_state,
                    mask_ptr,
                    &mut output,
                    &mut new_state,
                );
            } else {
                mlxcel_core::metal_gated_delta_forward(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    &current_state,
                    mask_ptr,
                    &mut output,
                    &mut new_state,
                );
            }
        }
        return (output, new_state);
    }

    // Fallback: ops-based path for non-Metal devices and shapes outside the
    // custom kernel contract.
    let mut current_state = current_state;

    // Compute repeat factor for GQA
    let repeat_factor = hv / hk;

    // Repeat q and k if needed (skip copy for repeat_factor=1)
    let q_rep;
    let q_ref = if repeat_factor > 1 {
        q_rep = mlxcel_core::repeat(q, repeat_factor as i32, -2);
        q_rep.as_ref().unwrap()
    } else {
        q
    };
    let k_rep;
    let k_ref = if repeat_factor > 1 {
        k_rep = mlxcel_core::repeat(k, repeat_factor as i32, -2);
        k_rep.as_ref().unwrap()
    } else {
        k
    };

    // Fast path: single-token decode (T=1) -- skip slice+squeeze loop entirely.
    // Directly squeeze the time dimension and call gated_delta_step once.
    if t == 1 {
        let precise = preserve_precision.then(|| PreciseOperands::new(q_ref, k_ref, v, g, beta));
        let (q_ref, k_ref, v, g, beta) = match &precise {
            Some(p) => p.refs(),
            None => (q_ref, k_ref, v, g, beta),
        };
        if preserve_precision {
            current_state = to_float32(&current_state);
        }
        let q_t = mlxcel_core::squeeze_axis(q_ref, 1);
        let k_t = mlxcel_core::squeeze_axis(k_ref, 1);
        let v_t = mlxcel_core::squeeze_axis(v, 1);

        let g_t = mlxcel_core::squeeze_axis(g, 1);

        let beta_t = mlxcel_core::squeeze_axis(beta, 1);

        let mask_t = mask.map(|m| mlxcel_core::squeeze_axis(m, 1));

        let (y, new_state) = gated_delta_step(
            &q_t,
            &k_t,
            &v_t,
            &g_t,
            &beta_t,
            &current_state,
            mask_t.as_deref(),
        );

        // Add back time dimension: [B, Hv, Dv] -> [B, 1, Hv, Dv]
        let y = mlxcel_core::expand_dims(&y, 1);
        return (cast_output(y, q, preserve_precision), new_state);
    }

    // Multi-token path (prefill). On the non-Metal fallback, scalar gating with
    // no mask routes through the chunked parallel scan below; vectorized gating
    // ([B, T, Hv, Dk]) or an explicit batch-recovery mask falls through to the
    // sequential reference loop that follows.
    if mask.is_none() && mlxcel_core::array_ndim(g) == 3 {
        // A chain-parity verify block of at most CHAIN_PARITY_SEQUENTIAL_MAX_T
        // rows takes the sequential loop below: fewer launches than the
        // fixed 63-step scan and bit-identical to T single decode steps.
        if !(chain_parity && t <= CHAIN_PARITY_SEQUENTIAL_MAX_T) {
            return gated_delta_chunked(
                q_ref,
                k_ref,
                v,
                g,
                beta,
                &current_state,
                GATED_DELTA_CHUNK_SIZE,
                b,
                t,
                hv,
                dk,
                dv,
            );
        }
    }

    // Sequential fallback (chain-parity block, vectorized gating, or mask):
    // one step per timestep.
    let precise = preserve_precision.then(|| PreciseOperands::new(q_ref, k_ref, v, g, beta));
    let (q_ref, k_ref, v, g, beta) = match &precise {
        Some(p) => p.refs(),
        None => (q_ref, k_ref, v, g, beta),
    };
    if preserve_precision {
        current_state = to_float32(&current_state);
    }
    let mut ys = Vec::with_capacity(t);
    for t_idx in 0..t {
        let q_t = mlxcel_core::squeeze_axis(
            &mlxcel_core::slice(
                q_ref,
                &[0, t_idx as i32, 0, 0],
                &[b, (t_idx + 1) as i32, hv, dk],
            ),
            1,
        );
        let k_t = mlxcel_core::squeeze_axis(
            &mlxcel_core::slice(
                k_ref,
                &[0, t_idx as i32, 0, 0],
                &[b, (t_idx + 1) as i32, hv, dk],
            ),
            1,
        );
        let v_t = mlxcel_core::squeeze_axis(
            &mlxcel_core::slice(
                v,
                &[0, t_idx as i32, 0, 0],
                &[b, (t_idx + 1) as i32, hv, dv],
            ),
            1,
        );

        let g_ndim = mlxcel_core::array_ndim(g);
        let g_t = if g_ndim == 4 {
            mlxcel_core::squeeze_axis(
                &mlxcel_core::slice(
                    g,
                    &[0, t_idx as i32, 0, 0],
                    &[b, (t_idx + 1) as i32, hv, dk],
                ),
                1,
            )
        } else {
            mlxcel_core::squeeze_axis(
                &mlxcel_core::slice(g, &[0, t_idx as i32, 0], &[b, (t_idx + 1) as i32, hv]),
                1,
            )
        };

        let beta_t = mlxcel_core::squeeze_axis(
            &mlxcel_core::slice(beta, &[0, t_idx as i32, 0], &[b, (t_idx + 1) as i32, hv]),
            1,
        );

        let mask_t = mask.map(|m| {
            mlxcel_core::squeeze_axis(
                &mlxcel_core::slice(m, &[0, t_idx as i32], &[b, (t_idx + 1) as i32]),
                1,
            )
        });

        let (y, new_state) = gated_delta_step(
            &q_t,
            &k_t,
            &v_t,
            &g_t,
            &beta_t,
            &current_state,
            mask_t.as_deref(),
        );

        ys.push(y);
        current_state = new_state;
    }

    // Stack outputs: [B, T, Hv, Dv]
    let y = stack_arrays(&ys, 1);

    (cast_output(y, q, preserve_precision), current_state)
}

/// Float32 copies of the step operands for the `preserve_precision` policy
/// (Qwen4-Exp) on the ops fallback.
///
/// MLX's standard promotion keeps the step in float32 once the state and gate
/// are float32, but mlxcel's CUDA build patches bf16 with f32 to give bf16
/// (`overlays/cuda/mlx/dtype.cpp`), so `state + k * delta` would store a bf16
/// state there (issue #2739). Casting the operands first is exact and gives
/// every backend the float32 step that upstream promotion computes; where the
/// inputs are already float32 the casts are no-ops. [`gated_delta_step`] now
/// promotes the same way for every caller once the state or gate is float32
/// (issue #3961); the policy still differs in casting every operand up even
/// when none of them is float32. The masked step also uses these operands.
struct PreciseOperands {
    q: UniquePtr<MlxArray>,
    k: UniquePtr<MlxArray>,
    v: UniquePtr<MlxArray>,
    g: UniquePtr<MlxArray>,
    beta: UniquePtr<MlxArray>,
}

impl PreciseOperands {
    fn new(q: &MlxArray, k: &MlxArray, v: &MlxArray, g: &MlxArray, beta: &MlxArray) -> Self {
        Self {
            q: to_float32(q),
            k: to_float32(k),
            v: to_float32(v),
            g: to_float32(g),
            beta: to_float32(beta),
        }
    }

    fn refs(&self) -> (&MlxArray, &MlxArray, &MlxArray, &MlxArray, &MlxArray) {
        (&self.q, &self.k, &self.v, &self.g, &self.beta)
    }
}

fn to_float32(x: &MlxArray) -> UniquePtr<MlxArray> {
    if mlxcel_core::array_dtype(x) == dtype::FLOAT32 {
        mlxcel_core::copy(x)
    } else {
        mlxcel_core::astype(x, dtype::FLOAT32)
    }
}

/// The step output in the caller's query dtype when the precise policy ran
/// the step on float32 operands; unchanged otherwise.
fn cast_output(
    y: UniquePtr<MlxArray>,
    q: &MlxArray,
    preserve_precision: bool,
) -> UniquePtr<MlxArray> {
    let q_dtype = mlxcel_core::array_dtype(q);
    if preserve_precision && mlxcel_core::array_dtype(&y) != q_dtype {
        mlxcel_core::astype(&y, q_dtype)
    } else {
        y
    }
}

/// Chunked parallel prefill scan for the gated delta rule (scalar gating).
///
/// Computes the exact same recurrence as the sequential per-token loop, but
/// with `O(T/C + C)` sequential depth instead of `O(T)`. Used for prefill on
/// backends without the fused Metal kernel (CUDA/CPU). `q_ref`/`k_ref` are
/// already GQA-repeated to `Hv` heads; `g` is scalar gating `[B, T, Hv]`.
///
/// Standard delta-rule chunking with gating. Split the sequence into chunks of
/// length `C`. Within a chunk (local positions `r`, incoming state `S`), the
/// reference recurrence is `S_r = g_r S_{r-1} + w_r k_r^T` with
/// `w_r = beta_r (v_r - g_r S_{r-1} k_r)` and output `y_r = S_r q_r`. Writing
/// the cumulative gate `gamma_r = prod_{i<=r} g_i` and the pseudo-values
/// `W = (I + T)^{-1} RHS`, where `T[r,j] = beta_r (gamma_r/gamma_j)(k_r . k_j)`
/// is strictly lower triangular, the chunk becomes:
///   - `Wv = Ainv (beta ⊙ V)`, `R = Ainv (beta·gamma ⊙ K)` (state-independent),
///   - state scan `S_out = gamma_last ⊙ S - S (R^T Kd) + (Wv^T Kd)`,
///   - output `y = (Pmat Wv) + Qeff S^T` with `Pmat[r,j]=(gamma_r/gamma_j)(k_j.q_r)`
///     lower-triangular and `Qeff = gamma ⊙ Q - Pmat R`.
///
/// `Ainv = (I + T)^{-1}` is formed by the finite Neumann series (T is nilpotent).
/// All decay ratios are kept in the log domain and clamped so no entry overflows.
///
/// Used by: Qwen3Next, Qwen3.5, Qwen4-Exp, KimiLinear, KimiK3, BailingMoeV3
#[allow(clippy::too_many_arguments)]
fn gated_delta_chunked(
    q_ref: &MlxArray,
    k_ref: &MlxArray,
    v: &MlxArray,
    g: &MlxArray,
    beta: &MlxArray,
    initial_state: &MlxArray,
    chunk: usize,
    b: i32,
    t: usize,
    hv: i32,
    dk: i32,
    dv: i32,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let q_dtype = mlxcel_core::array_dtype(q_ref);

    let cc = chunk as i32;
    let nn = t.div_ceil(chunk) as i32; // number of chunks
    let t_pad = nn * cc;
    let pad_after = t_pad - t as i32;

    // Scan math runs in float32 (the sequential reference accumulates state in
    // float32); cast the possibly-bf16 inputs up front.
    let qf = mlxcel_core::astype(q_ref, dtype::FLOAT32);
    let kf = mlxcel_core::astype(k_ref, dtype::FLOAT32);
    let vf = mlxcel_core::astype(v, dtype::FLOAT32);
    let betaf = mlxcel_core::astype(beta, dtype::FLOAT32);
    let gf = mlxcel_core::astype(g, dtype::FLOAT32);

    // Pad the time axis to a whole number of chunks. Query/key/value/beta pad
    // with zero (inert tokens); the gate pads with one so padded positions
    // apply no decay. With beta = 0 the padded tokens never update the state,
    // so the post-chunk state equals the state after the last real token and
    // the discarded padded outputs cannot corrupt earlier (causal) positions.
    let (qf, kf, vf, betaf, gf) = if pad_after > 0 {
        let pad4 = [0, 0, 0, pad_after, 0, 0, 0, 0];
        let pad3 = [0, 0, 0, pad_after, 0, 0];
        (
            mlxcel_core::pad(&qf, &pad4, 0.0),
            mlxcel_core::pad(&kf, &pad4, 0.0),
            mlxcel_core::pad(&vf, &pad4, 0.0),
            mlxcel_core::pad(&betaf, &pad3, 0.0),
            mlxcel_core::pad(&gf, &pad3, 1.0),
        )
    } else {
        (qf, kf, vf, betaf, gf)
    };

    // Reshape [B, T_pad, Hv, D] -> [B, Hv, N, C, D] (and [B, T_pad, Hv] gate/beta
    // -> [B, Hv, N, C]) so intra-chunk matmuls batch over (B, Hv, N) and
    // contract the last two axes.
    let to_chunks_4d = |x: &MlxArray| -> UniquePtr<MlxArray> {
        let u = mlxcel_core::unflatten(x, 1, &[nn, cc]); // [B, N, C, Hv, D]
        mlxcel_core::transpose_axes(&u, &[0, 3, 1, 2, 4]) // [B, Hv, N, C, D]
    };
    let to_chunks_3d = |x: &MlxArray| -> UniquePtr<MlxArray> {
        let u = mlxcel_core::unflatten(x, 1, &[nn, cc]); // [B, N, C, Hv]
        mlxcel_core::transpose_axes(&u, &[0, 3, 1, 2]) // [B, Hv, N, C]
    };
    let qc = to_chunks_4d(&qf);
    let kc = to_chunks_4d(&kf);
    let vc = to_chunks_4d(&vf);
    let betac = to_chunks_3d(&betaf);
    let gc = to_chunks_3d(&gf);

    // Log-domain cumulative gate: L[.., r] = sum_{i<=r} log g_i = log gamma_r.
    // Floor the log so an underflowed gate cannot inject -inf.
    let neg_cap = mlxcel_core::multiply_scalar(&mlxcel_core::ones_like(&gc), -60.0);
    let lg = mlxcel_core::maximum(&mlxcel_core::log(&gc), &neg_cap);
    let l = mlxcel_core::cumsum(&lg, -1, false, true); // inclusive cumsum over C
    let gamma = mlxcel_core::exp(&l); // [B, Hv, N, C]

    // Decay-ratio matrix ratio[r, j] = gamma_r/gamma_j = exp(L_r - L_j). Clamp
    // the exponent to <= 0 so no entry overflows; the upper triangle is masked
    // out where used.
    let li = mlxcel_core::expand_dims(&l, -1); // [.., C, 1]
    let lj = mlxcel_core::expand_dims(&l, -2); // [.., 1, C]
    let diff = mlxcel_core::subtract(&li, &lj);
    let diff = mlxcel_core::minimum(&diff, &mlxcel_core::zeros_like(&diff));
    let ratio = mlxcel_core::exp(&diff); // [.., C, C]

    // Triangular masks / identity acting on the last two axes.
    let ones_cc = mlxcel_core::ones(&[cc, cc], dtype::FLOAT32);
    let mask_strict = mlxcel_core::tril(&ones_cc, -1); // r > j
    let mask_incl = mlxcel_core::tril(&ones_cc, 0); // r >= j
    let eye_cc = mlxcel_core::identity(cc, dtype::FLOAT32);

    // kk[r, j] = k_r . k_j ; qk[r, j] = q_r . k_j
    let kt = mlxcel_core::swap_axes(&kc, -1, -2); // [.., Dk, C]
    let kk = mlxcel_core::matmul(&kc, &kt);
    let qk = mlxcel_core::matmul(&qc, &kt);

    let beta_e = mlxcel_core::expand_dims(&betac, -1); // [.., C, 1]
    let gamma_e = mlxcel_core::expand_dims(&gamma, -1); // [.., C, 1]

    // Strictly-lower intra-chunk matrix T[r, j] = beta_r (gamma_r/gamma_j)(k_r . k_j).
    let t_mat = mlxcel_core::multiply(
        &mlxcel_core::multiply(&mlxcel_core::multiply(&beta_e, &ratio), &kk),
        &mask_strict,
    );

    // Ainv = (I + T)^{-1} via the finite Neumann series (T strictly lower, so
    // T^C = 0): sum_{p=0}^{C-1} (-T)^p, computed with C-1 Horner steps.
    let t_shape = mlxcel_core::array_shape(&t_mat);
    let mut ainv = mlxcel_core::broadcast_to(&eye_cc, &t_shape); // [.., C, C]
    for _ in 1..chunk {
        ainv = mlxcel_core::subtract(&eye_cc, &mlxcel_core::matmul(&t_mat, &ainv));
    }

    // Wv = Ainv (beta ⊙ V) ; R = Ainv (beta·gamma ⊙ K).
    let bg_e = mlxcel_core::expand_dims(&mlxcel_core::multiply(&betac, &gamma), -1); // [.., C, 1]
    let wv = mlxcel_core::matmul(&ainv, &mlxcel_core::multiply(&beta_e, &vc)); // [.., C, Dv]
    let r_mat = mlxcel_core::matmul(&ainv, &mlxcel_core::multiply(&bg_e, &kc)); // [.., C, Dk]

    // d_j = gamma_last/gamma_j (<= 1) ; Kd = d ⊙ K.
    let l_last = mlxcel_core::slice(&l, &[0, 0, 0, cc - 1], &[b, hv, nn, cc]); // [.., 1]
    let d_e = mlxcel_core::expand_dims(&mlxcel_core::exp(&mlxcel_core::subtract(&l_last, &l)), -1);
    let kd = mlxcel_core::multiply(&d_e, &kc); // [.., C, Dk]

    // State-scan operators (independent of the incoming state).
    let bmat = mlxcel_core::matmul(&mlxcel_core::swap_axes(&r_mat, -1, -2), &kd); // [.., Dk, Dk]
    let cmat = mlxcel_core::matmul(&mlxcel_core::swap_axes(&wv, -1, -2), &kd); // [.., Dv, Dk]
    let gamma_last = mlxcel_core::exp(&l_last); // [B, Hv, N, 1]

    // Output operators: Pmat[r, j] = (gamma_r/gamma_j)(k_j . q_r) for j <= r.
    let pmat = mlxcel_core::multiply(&mlxcel_core::multiply(&ratio, &qk), &mask_incl);
    let pmat_wv = mlxcel_core::matmul(&pmat, &wv); // [.., C, Dv]
    let qeff = mlxcel_core::subtract(
        &mlxcel_core::multiply(&gamma_e, &qc),
        &mlxcel_core::matmul(&pmat, &r_mat),
    ); // [.., C, Dk]

    // Sequential inter-chunk state scan (N steps). S: [B, Hv, Dv, Dk].
    let mut state = mlxcel_core::astype(initial_state, dtype::FLOAT32);
    let mut ys: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(nn as usize);
    for n in 0..nn {
        let qeff_n = mlxcel_core::squeeze_axis(
            &mlxcel_core::slice(&qeff, &[0, 0, n, 0, 0], &[b, hv, n + 1, cc, dk]),
            2,
        ); // [B, Hv, C, Dk]
        let pmwv_n = mlxcel_core::squeeze_axis(
            &mlxcel_core::slice(&pmat_wv, &[0, 0, n, 0, 0], &[b, hv, n + 1, cc, dv]),
            2,
        ); // [B, Hv, C, Dv]
        let bmat_n = mlxcel_core::squeeze_axis(
            &mlxcel_core::slice(&bmat, &[0, 0, n, 0, 0], &[b, hv, n + 1, dk, dk]),
            2,
        ); // [B, Hv, Dk, Dk]
        let cmat_n = mlxcel_core::squeeze_axis(
            &mlxcel_core::slice(&cmat, &[0, 0, n, 0, 0], &[b, hv, n + 1, dv, dk]),
            2,
        ); // [B, Hv, Dv, Dk]
        let gl_n = mlxcel_core::expand_dims(
            &mlxcel_core::squeeze_axis(
                &mlxcel_core::slice(&gamma_last, &[0, 0, n, 0], &[b, hv, n + 1, 1]),
                2,
            ),
            -1,
        ); // [B, Hv, 1, 1]

        // y_n = Pmat Wv + Qeff S^T
        let y_inter = mlxcel_core::matmul(&qeff_n, &mlxcel_core::swap_axes(&state, -1, -2));
        ys.push(mlxcel_core::add(&pmwv_n, &y_inter));

        // S_out = gamma_last ⊙ S - S B + Cst
        let decayed = mlxcel_core::multiply(&gl_n, &state);
        let corrected = mlxcel_core::matmul(&state, &bmat_n);
        state = mlxcel_core::add(&mlxcel_core::subtract(&decayed, &corrected), &cmat_n);
    }

    // Reassemble outputs [B, Hv, N, C, Dv] -> [B, T, Hv, Dv], dropping padding.
    let y = stack_arrays(&ys, 2); // [B, Hv, N, C, Dv]
    let y = mlxcel_core::reshape(&y, &[b, hv, t_pad, dv]); // [B, Hv, T_pad, Dv]
    let y = mlxcel_core::transpose_axes(&y, &[0, 2, 1, 3]); // [B, T_pad, Hv, Dv]
    let y = if pad_after > 0 {
        mlxcel_core::slice(&y, &[0, 0, 0, 0], &[b, t as i32, hv, dv])
    } else {
        y
    };
    let y = if mlxcel_core::array_dtype(&y) != q_dtype {
        mlxcel_core::astype(&y, q_dtype)
    } else {
        y
    };

    // The final state is not consumed by `y`; schedule it on a long prefill so
    // the scan's full-length inputs are not held until the caches are evaluated.
    mlxcel_core::utils::schedule_prefill_state(&state, t as i32);

    (y, state)
}

/// Return whether the custom Metal gated-delta kernel supports this shape.
///
/// The kernel stores `Dk / 32` values in a compile-time stack array per SIMD
/// lane, so `Dk` must cover at least one full SIMD group and be exactly
/// divisible by 32. Its GQA mapping also requires an integral `Hv / Hk`.
///
/// Used by: Qwen3Next, Qwen3.5, Qwen4-Exp, KimiLinear, KimiK3, BailingMoeV3,
/// `speculative_burst::mtp_capable_target`
/// (the Qwen 3.5 MTP capability gate, issue #1165 hardening)
pub(crate) fn supports_metal_gated_delta_kernel(hk: i32, hv: i32, dk: i32, dv: i32) -> bool {
    hk > 0 && hv > 0 && dv > 0 && dk >= 32 && dk % 32 == 0 && hv >= hk && hv % hk == 0
}

/// Options shared by the gated delta update entry points.
///
/// [`Default`] is the historical behavior: no gate lower bound,
/// `beta = sigmoid(b)`, and the standard Metal/ops state storage policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatedDeltaOptions {
    /// Optional lower bound on the log-gate, see [`compute_g_lower_bounded`].
    pub lower_bound: Option<f32>,
    /// Multiplier applied to `sigmoid(b)`. OLMo Hybrid's
    /// `linear_allow_neg_eigval` passes `2.0`, every other caller `1.0`
    /// (which skips the multiplication entirely).
    pub beta_scale: f32,
    /// Keep the recurrent state and gate in float32 on every dispatch path,
    /// exactly the `StT = f32`, `InT = activation dtype` contract of the
    /// reference OLMo Hybrid kernel.
    pub preserve_precision: bool,
}

impl Default for GatedDeltaOptions {
    fn default() -> Self {
        Self {
            lower_bound: None,
            beta_scale: 1.0,
            preserve_precision: false,
        }
    }
}

/// `sigmoid(b)`, optionally scaled.
///
/// `beta_scale == 1.0` skips the multiply, so the default path stays
/// byte-identical to the pre-options `sigmoid(b)` call.
///
/// Used by: [`gated_delta_update_with_options`],
/// [`gated_delta_update_chain_parity_with_options`]
pub(crate) fn scaled_beta(b: &MlxArray, beta_scale: f32) -> UniquePtr<MlxArray> {
    let beta = mlxcel_core::sigmoid(b);
    if beta_scale == 1.0 {
        beta
    } else {
        mlxcel_core::multiply_scalar(&beta, beta_scale)
    }
}

/// Main gated delta update function.
///
/// Computes beta = sigmoid(b) and g = exp(-exp(A_log.float32) * softplus(a + dt_bias)),
/// then runs the ops-based implementation with float32 state accumulation.
///
/// Used by: Qwen3Next, Qwen3.5, Qwen4-Exp, KimiLinear
pub fn gated_delta_update(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    a: &MlxArray,
    b: &MlxArray,
    a_log: &MlxArray,
    dt_bias: &MlxArray,
    state: Option<&MlxArray>,
    mask: Option<&MlxArray>,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    gated_delta_update_with_options(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state,
        mask,
        GatedDeltaOptions::default(),
    )
}

/// Gated delta update with every per-family option.
///
/// `beta = sigmoid(b) * options.beta_scale` (the multiplication is skipped
/// when the scale is `1.0`), the gate is
/// [`compute_g_lower_bounded`] with `options.lower_bound`, and the dispatch is
/// [`gated_delta_ops_with_parity`] with `options.preserve_precision`.
///
/// [`GatedDeltaOptions::default`] is exactly the historical
/// [`gated_delta_update`], and every existing caller delegates through it with
/// the values it used before, so their graphs and numerics do not move.
///
/// Used by: OlmoHybrid (`beta_scale = 2.0` when `linear_allow_neg_eigval`,
/// `preserve_precision = true`), Qwen3.5 (`preserve_precision` for a loop that
/// asks for it), [`gated_delta_update`],
/// [`gated_delta_update_with_lower_bound`]
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_update_with_options(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    a: &MlxArray,
    b: &MlxArray,
    a_log: &MlxArray,
    dt_bias: &MlxArray,
    state: Option<&MlxArray>,
    mask: Option<&MlxArray>,
    options: GatedDeltaOptions,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let beta = scaled_beta(b, options.beta_scale);
    let g = compute_g_lower_bounded(a_log, a, dt_bias, options.lower_bound);
    gated_delta_ops_with_parity(
        q,
        k,
        v,
        &g,
        &beta,
        state,
        mask,
        false,
        options.preserve_precision,
    )
}

/// Qwen4-Exp keeps decay gates and persistent recurrent state in float32,
/// including when activations use bf16. Other model paths retain their existing
/// state-storage policy.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_update_precise(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    a: &MlxArray,
    b: &MlxArray,
    a_log: &MlxArray,
    dt_bias: &MlxArray,
    state: Option<&MlxArray>,
    mask: Option<&MlxArray>,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let beta = mlxcel_core::sigmoid(b);
    let g = compute_g(a_log, a, dt_bias);
    gated_delta_ops_with_parity(q, k, v, &g, &beta, state, mask, false, true)
}

/// [`gated_delta_update`] with the optional gate lower bound of
/// [`compute_g_lower_bounded`].
///
/// `lower_bound = None` is [`gated_delta_update`] exactly. The bound only
/// changes how the float32 gate is computed before [`gated_delta_ops`], so
/// the Metal kernel path (`supports_metal_gated_delta_kernel`) and the ops
/// fallback are shared with every other caller unchanged.
///
/// Used by: KimiK3 (`gate_lower_bound`), BailingMoeV3 (`kda_lower_bound`),
/// [`gated_delta_update`]
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_update_with_lower_bound(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    a: &MlxArray,
    b: &MlxArray,
    a_log: &MlxArray,
    dt_bias: &MlxArray,
    state: Option<&MlxArray>,
    mask: Option<&MlxArray>,
    lower_bound: Option<f32>,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    gated_delta_update_with_options(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state,
        mask,
        GatedDeltaOptions {
            lower_bound,
            ..GatedDeltaOptions::default()
        },
    )
}

/// Chain-parity variant of [`gated_delta_update`] for the speculative verify
/// and rollback-replay paths (issue #1165).
///
/// The standard Metal kernel carries float32 recurrent state across a `T = K`
/// block and quantizes it to the storage dtype only at the final store, while
/// the classic decode chain quantizes after every token — so a verify block
/// is NOT bit-identical to the single-token chain it must match at
/// temperature 0, and last-ulp state differences flip near-tie argmaxes.
/// This variant rounds the state through the storage dtype at the end of
/// every in-block step, making `T = K` bit-equal to `K` consecutive `T = 1`
/// calls. For `T = 1` it is byte-identical to [`gated_delta_update`].
///
/// Used by: the parity tests; Qwen3.5 calls
/// [`gated_delta_update_chain_parity_with_options`].
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_update_chain_parity(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    a: &MlxArray,
    b: &MlxArray,
    a_log: &MlxArray,
    dt_bias: &MlxArray,
    state: Option<&MlxArray>,
    mask: Option<&MlxArray>,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    gated_delta_update_chain_parity_with_options(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state,
        mask,
        GatedDeltaOptions::default(),
    )
}

/// [`gated_delta_update_chain_parity`] for a layer that runs with options.
///
/// With `preserve_precision` a decode step keeps the state in float32, so a
/// block must too: the precise Metal kernel carries and stores float32 and
/// needs no rounding between steps, and the ops fallback runs a short block as
/// the same precise single steps. The default options are
/// [`gated_delta_update_chain_parity`] exactly.
///
/// Used by: Qwen3.5 and Qwen4-Exp (`preserve_precision`; the verify pass and
/// the rollback replay), [`gated_delta_update_chain_parity`]
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_update_chain_parity_with_options(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    a: &MlxArray,
    b: &MlxArray,
    a_log: &MlxArray,
    dt_bias: &MlxArray,
    state: Option<&MlxArray>,
    mask: Option<&MlxArray>,
    options: GatedDeltaOptions,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let beta = scaled_beta(b, options.beta_scale);
    let g = compute_g_lower_bounded(a_log, a, dt_bias, options.lower_bound);
    gated_delta_ops_with_parity(
        q,
        k,
        v,
        &g,
        &beta,
        state,
        mask,
        chain_parity_enabled(),
        options.preserve_precision,
    )
}

/// Diagnostic escape hatch for the chain-parity kernel:
/// `MLXCEL_GDN_CHAIN_PARITY=0` restores the pre-#1165 block numerics
/// (float32 in-block state carry) on the speculative verify / rollback
/// paths for A/B attribution of the parity kernel's cost and acceptance
/// effect. Default ON — turning it off forfeits the temperature-0
/// byte-identity of speculative output against classic decode.
fn chain_parity_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("MLXCEL_GDN_CHAIN_PARITY")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// The C++ prefill entry also checks the gate rank and storage dtypes.
/// Exclude parity here, before the precise branch drops the parity flag.
///
/// Reached by the families with a scalar gate and Dk 128: Qwen3Next, Qwen3.5,
/// Qwen4-Exp and Omoikane. KimiLinear, KimiK3, Glm5Next, BailingMoeV3 and Raon
/// use a vector gate, and OLMo Hybrid has Dk 96, so they keep the generic
/// kernels.
///
/// Used by: gated_delta_ops_with_parity
fn packed_prefill_candidate(t: usize, dk: i32, dv: i32, masked: bool, chain_parity: bool) -> bool {
    t > 1 && dk == 128 && dv % 8 == 0 && !masked && !chain_parity
}

fn packed_prefill_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("MLXCEL_GDN_PACKED").as_deref() != Ok("0"))
}

/// Warn once when a chain-parity request cannot be honored by shape.
///
/// The C++ dispatch (`metal_gated_delta_forward_impl` in
/// `src/lib/mlxcel-core/cpp/mlx_cxx_kernels.cpp`) only defines the
/// chain-parity kernel variant for the scalar-gate, no-mask shape; a
/// vectorized gate (`g` is 4-dim, `[B, T, Hv, Dk]`) or an explicit mask
/// silently falls through to the standard kernel regardless of the
/// `chain_parity` argument, forfeiting the T=K-block-equals-K-single-steps
/// byte-identity contract with no signal at the call site. Neither shape is
/// reachable from the Qwen 3.5 MTP verify/rollback paths today (`mask =
/// None`, `g` is always 3-dim there), so this has never fired in
/// production; the warning exists so a future caller that adds a mask or a
/// vectorized gate to a chain-parity-requesting path fails loudly instead
/// of silently losing exactness (issue #1165 hardening).
///
/// `eprintln!` rather than `tracing::warn!`: only `mlxcel-server` installs a
/// tracing subscriber unconditionally, the offline `mlxcel` CLI only does so
/// when `RUST_LOG` is set (see `init_cli_tracing` in `src/main.rs`), and this
/// path is reachable from both binaries.
///
/// Mirrors the C++ shape dispatch in `metal_gated_delta_forward_impl`
/// for non-precise parity requests. Packed prefill is never eligible here.
/// `vectorized || has_mask` takes the standard kernel branches
/// (`gated_delta_step_vec[_mask]` / `gated_delta_step_mask`) even when the
/// caller passed `chain_parity = true`; only `!vectorized && !has_mask`
/// reaches the `chain_parity` check and dispatches
/// `gated_delta_step_seqpar`. Pulled out as a pure function (rather than
/// inlined into the warn helper) so the shape predicate is unit-testable
/// without a Metal device or a live `MlxArray`.
fn chain_parity_forfeited_by_shape(vectorized_gate: bool, has_mask: bool) -> bool {
    vectorized_gate || has_mask
}

fn warn_if_chain_parity_forfeited_by_shape(g: &MlxArray, mask: Option<&MlxArray>) {
    let vectorized_gate = mlxcel_core::array_ndim(g) == 4;
    if !chain_parity_forfeited_by_shape(vectorized_gate, mask.is_some()) {
        return;
    }
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        eprintln!(
            "mlxcel: chain-parity gated-delta kernel was requested but the input shape \
             (vectorized_gate={vectorized_gate}, masked={}) is outside the parity kernel's \
             contract; the C++ dispatch silently falls back to the standard kernel, which \
             does NOT guarantee T=K-block byte-identity with K single-token decode steps. \
             The MTP temperature-0 exactness contract is forfeited for this call. See \
             `metal_gated_delta_forward_impl` in src/lib/mlxcel-core/cpp/mlx_cxx_kernels.cpp.",
            mask.is_some()
        );
    });
}

/// Fast RMS normalization without a learned scale, followed by scalar scaling.
///
/// Mirrors mlx-lm's `mx.fast.rms_norm(x, None, eps) * scale` path for linear
/// attention q/k normalization, avoiding the expanded square/mean/sqrt/divide
/// graph on every decode step.
///
/// Used by: normalize_qk
pub(crate) fn scaled_fast_rms_norm_no_weight(
    x: &MlxArray,
    scale: f32,
    eps: f32,
) -> UniquePtr<MlxArray> {
    let normed = mlxcel_core::fast_rms_norm_no_weight(x, eps);
    mlxcel_core::multiply_scalar(&normed, scale)
}

/// The reference l2norm eps of the GDN/KDA q/k normalization,
/// `l2norm(x) = x / sqrt(sum(x^2) + 1e-6)`. Passed as `eps` to
/// [`normalize_qk`].
///
/// Used by: Qwen3Next, Qwen3.5, KimiLinear, KimiK3, BailingMoeV3, OlmoHybrid,
/// GatedDeltaSequence
pub const QK_L2NORM_EPS: f32 = 1e-6;

/// The `rms_norm` eps that makes `inv_scale * rms_norm(x)` equal the
/// reference `l2norm(x) = x / sqrt(sum(x^2) + eps)`.
///
/// `rms_norm` adds its eps to `mean(x^2) = sum(x^2) / D`, so the l2norm eps
/// is divided by `D = inv_scale^-2`. The product runs in f64 from the f32
/// `inv_scale`, as mlx-lm computes it in Python floats.
pub(crate) fn normalize_qk_rms_eps(inv_scale: f32, eps: f32) -> f32 {
    let inv_scale = f64::from(inv_scale);
    (f64::from(eps) * inv_scale * inv_scale) as f32
}

/// L2-normalize the linear-attention q/k and fold the `head_k_dim^-0.5`
/// readout scale into q, mirroring mlx-lm's `gated_delta.normalize_qk`.
///
/// Returns `(inv_scale * l2norm(q), l2norm(k))` over the last axis, computed
/// as `inv_scale^2 * rms_norm(q)` and `inv_scale * rms_norm(k)` with the eps
/// from [`normalize_qk_rms_eps`]. `eps` is the reference l2norm eps
/// ([`QK_L2NORM_EPS`]), not an `rms_norm` eps: handing `1e-6` straight to
/// `rms_norm` makes it `head_k_dim` times too large, which shows on rows whose
/// `sum(x^2)` is near the eps.
///
/// Used by: Qwen3Next, Qwen3.5, KimiLinear, KimiK3, BailingMoeV3, OlmoHybrid,
/// GatedDeltaSequence
pub fn normalize_qk(
    q: &MlxArray,
    k: &MlxArray,
    inv_scale: f32,
    eps: f32,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let rms_eps = normalize_qk_rms_eps(inv_scale, eps);
    let q = scaled_fast_rms_norm_no_weight(q, inv_scale * inv_scale, rms_eps);
    let k = scaled_fast_rms_norm_no_weight(k, inv_scale, rms_eps);
    (q, k)
}

// RMSNorm with optional gating.
/// RMSNorm with optional SwiGLU gating (for GatedDeltaNet output).
/// Gating: silu(gate) * rms_norm(x)
///
/// Used by: Qwen3Next, Qwen3.5, KimiLinear, OlmoHybrid,
/// GatedDeltaSequence
pub struct RMSNormGated {
    weight: UniquePtr<MlxArray>,
    eps: f32,
}

impl RMSNormGated {
    pub fn new(weight: UniquePtr<MlxArray>, eps: f32) -> Self {
        Self { weight, eps }
    }

    pub fn forward(&self, x: &MlxArray, gate: Option<&MlxArray>) -> UniquePtr<MlxArray> {
        let target_dtype = mlxcel_core::array_dtype(x);

        // Reference mlx-lm uses mx.fast.rms_norm here. Keeping this as the
        // fast kernel avoids expanding the gated delta decode graph with
        // square/mean/sqrt/divide/multiply per linear-attention layer.
        let scaled = mlxcel_core::fast_rms_norm(x, &self.weight, self.eps);

        // Apply SwiGLU gating: silu(gate) * x
        // Python mlx-lm promotes the gated path to float32 before restoring the
        // hidden-state dtype so Qwen3Next/Qwen3.5 keep the expected precision.
        if let Some(g) = gate {
            precise_swiglu_gate(&scaled, g, target_dtype)
        } else {
            restore_dtype(scaled, target_dtype)
        }
    }
}

fn restore_dtype(value: UniquePtr<MlxArray>, target_dtype: i32) -> UniquePtr<MlxArray> {
    if mlxcel_core::array_dtype(&value) == target_dtype {
        value
    } else {
        mlxcel_core::astype(&value, target_dtype)
    }
}

fn precise_swiglu_gate(x: &MlxArray, gate: &MlxArray, target_dtype: i32) -> UniquePtr<MlxArray> {
    let gate_f32 = mlxcel_core::astype(gate, dtype::FLOAT32);
    let gate_silu = silu(&gate_f32);
    let x_f32 = mlxcel_core::astype(x, dtype::FLOAT32);
    let product = mlxcel_core::multiply(&gate_silu, &x_f32);
    restore_dtype(product, target_dtype)
}

#[cfg(test)]
#[path = "gated_delta_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "gated_delta_normalize_qk_tests.rs"]
mod normalize_qk_tests;

#[cfg(test)]
#[path = "gated_delta_gate_precision_tests.rs"]
mod gate_precision_tests;

#[cfg(test)]
#[path = "gated_delta_packed_tests.rs"]
mod packed_tests;
