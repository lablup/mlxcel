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

//! Row-invariant dense products for speculative verification (issue #3280).
//!
//! A K-row verify block (DSpark, DFlash, prompt lookup) must produce the
//! logits of K single-token decode steps bit for bit, or the model's
//! block-versus-chain exactness probe declines the drafter. `matmul` cannot
//! give that on Metal: MLX runs one row through gemv and several through
//! gemm, and the two sum in different orders. MLX also folds a batch axis
//! into M when the weight is shared, so reshaping rows into a batch does not
//! help.
//!
//! A model opts in by entering a [`Scope`] around every forward (decode steps
//! and verify blocks alike) and building its dense products with [`dense`]
//! and [`linear`]. Outside a scope both are the plain `matmul` and
//! `UnifiedLinear::forward`, so other models are untouched. Inside one:
//!
//! - With [`Mode::kernel`] on Metal, up to 16 rows take [`matvec`], whose
//!   summation order ignores the row count. Decode and verify both run it,
//!   so they agree, and a block reads each weight once.
//! - Otherwise, inside a verify block ([`Mode::verify_block`]), each row is
//!   multiplied alone (the decode step's own gemv) and the rows are
//!   concatenated: exact, but the weight is read once per row. Quantized
//!   projections always take this path, through [`per_row`].
//!
//! [`per_position`] splits any other product whose kernel MLX picks by the
//! block length (a batched matmul over the positions, for example).
//!
//! Attention is not covered: a model must keep its keys, values and masks
//! laid out so a block's row r sees what decode step r sees (for example, a
//! per-query sink column placed before the keys rather than after the
//! newest one).
//!
//! # CUDA: decode-step kernels for every row
//!
//! [`DecodeRowsScope`] is the CUDA half (issue #4324), separate from
//! [`Scope`]: no model opts in, and decode steps are never touched. With
//! `MLXCEL_SDPA_DETERMINISTIC=1`, [`crate::engine::Engine::verify`] opens it
//! around a verify forward, and the shared layers then split the two products
//! whose kernel MLX picks by the row count: quantized projections into chunks
//! of at most 7 rows, and causal attention into single rows over the keys
//! that row's decode step reads. The shared mask builders leave the mask out
//! there, so families that build it once per forward reach that attention.
//!
//! [`decode_step_linear`] and [`decode_step_dense`] are the same idea for a
//! family that opts in from its own verify forward without the switch (Muse
//! Glimmer's DFlash verify and Inkling 2's DSpark verify, issue #4419): a
//! block's quantized products in groups of at most 7 rows and its dense ones
//! through [`crate::gemv_rows`]. They read no scope; the caller decides when
//! a forward is a CUDA verify block ([`on_cuda`]).

use crate::layers::UnifiedLinear;
use crate::{MlxArray, UniquePtr, dtype, ffi};

/// The widest product [`matvec`] takes, and the widest verify block this
/// module keeps row-invariant.
pub const MAX_ROWS: i32 = 16;

/// Whether [`matvec`] can run here (Metal default device).
pub fn available() -> bool {
    ffi::row_invariant_matvec_available()
}

/// `x [M, K] @ w [N, K]^T` as `[M, N]` in `output_dtype`, with each output's
/// f32 sum ordered by K and N alone, so row `m` of an `M`-row product equals
/// the one-row product of row `m` bit for bit. `1 <= M <= 16`, `K % 4 == 0`;
/// x and w are bf16, f16 or f32. `None` off Metal or outside the contract.
pub fn matvec(x: &MlxArray, w: &MlxArray, output_dtype: i32) -> Option<UniquePtr<MlxArray>> {
    ffi::row_invariant_matvec(x, w, output_dtype).ok()
}

/// Rows up to which [`matvec`] reads a weight in about the time of one row.
const NARROW_ROWS: i32 = 8;

/// `x [.., K] @ w [N, K]^T` scored in f32 from a weight kept in its own dtype,
/// through [`matvec`] in runs of [`NARROW_ROWS`] rows. `matmul` would need an
/// f32 copy of the weight, twice the bytes of a half-precision one. `None`
/// where [`matvec`] cannot run.
///
/// Used by: `models::deepseek_v4` (the MIR head).
pub fn score_f32(x: &MlxArray, w: &MlxArray) -> Option<UniquePtr<MlxArray>> {
    if !available() {
        return None;
    }
    let mut shape = crate::array_shape(x);
    let k = shape.pop()?;
    let rows: i32 = shape.iter().product();
    let flat = crate::reshape(x, &[rows, k]);
    let parts = (0..rows)
        .step_by(NARROW_ROWS as usize)
        .map(|start| {
            let end = (start + NARROW_ROWS).min(rows);
            matvec(
                &crate::utils::slice_axis(&flat, 0, start, end),
                w,
                dtype::FLOAT32,
            )
        })
        .collect::<Option<Vec<_>>>()?;
    let refs: Vec<&MlxArray> = parts.iter().map(|part| &**part).collect();
    shape.push(crate::array_shape(w)[0]);
    Some(crate::reshape(&crate::concatenate_many(&refs, 0), &shape))
}

/// How the products built inside a [`Scope`] are formed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mode {
    /// Route dense products of up to [`MAX_ROWS`] rows through [`matvec`]
    /// when it is [`available`]. Must be the same for the decode step and
    /// the verify block it is compared against.
    pub kernel: bool,
    /// This forward is a verify block (see [`is_verify_block`]): products
    /// the kernel does not take are formed one row at a time.
    pub verify_block: bool,
}

thread_local! {
    static MODE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

fn mode() -> Option<Mode> {
    MODE.with(std::cell::Cell::get)
}

/// Sets the [`Mode`] of the products built while it lives; restores the
/// previous one on drop, so scopes nest.
#[must_use = "the scope ends when the guard is dropped"]
pub struct Scope {
    previous: Option<Mode>,
}

impl Scope {
    pub fn enter(mode: Mode) -> Self {
        Self {
            previous: MODE.with(|cell| cell.replace(Some(mode))),
        }
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        MODE.with(|cell| cell.set(self.previous));
    }
}

/// Whether a forward over `[batch, length, ..]` is a single-sequence verify
/// block: inside the speculative append scope, with 2 to [`MAX_ROWS`]
/// positions. A batched decode step (`length == 1`) is not one.
pub fn is_verify_block(shape: &[i32]) -> bool {
    crate::cache::speculative_append_active()
        && shape.len() >= 2
        && shape[0] == 1
        && (2..=MAX_ROWS).contains(&shape[1])
}

/// Whether a [`Scope`] is open on this thread, for a model whose fused
/// kernels (a compiled MLP, a projection fused with its rotation) would take
/// products the helpers here do not cover: inside a scope it builds the
/// composed form from [`linear_whole_block`] instead, in decode steps and
/// verify blocks alike.
///
/// Used by: `models::llama3::Attention::forward` and `models::llama3::MLP`.
pub fn active() -> bool {
    mode().is_some()
}

/// Whether the products built now take [`matvec`]: a [`Scope`] is open with
/// [`Mode::kernel`] on and the kernel is [`available`].
pub fn kernel_enabled() -> bool {
    mode().is_some_and(|m| m.kernel) && available()
}

/// Whether the products built now belong to a verify block, for callers
/// that split a product the helpers here do not cover.
pub fn in_verify_block() -> bool {
    mode().is_some_and(|m| m.verify_block)
}

/// Inside a verify block, `f` of every leading row of `x [.., D]` alone,
/// concatenated; elsewhere `f(x)`. For products [`dense`] cannot take, such
/// as a quantized projection.
pub fn per_row(x: &MlxArray, f: impl Fn(&MlxArray) -> UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
    let shape = crate::array_shape(x);
    let rows: i32 = shape[..shape.len() - 1].iter().product();
    if !in_verify_block() || !(2..=MAX_ROWS).contains(&rows) {
        return f(x);
    }
    let width = shape[shape.len() - 1];
    let flat = crate::reshape(x, &[rows, width]);
    let parts: Vec<_> = (0..rows)
        .map(|r| f(&crate::utils::slice_axis(&flat, 0, r, r + 1)))
        .collect();
    let refs: Vec<&MlxArray> = parts.iter().map(|p| &**p).collect();
    let y = crate::concatenate_many(&refs, 0);
    let mut out_shape = shape[..shape.len() - 1].to_vec();
    out_shape.push(*crate::array_shape(&y).last().expect("rank >= 1"));
    crate::reshape(&y, &out_shape)
}

/// Inside a verify block, `f` of every position of axis 1 of `x [1, L, ..]`
/// alone, concatenated on axis 1; elsewhere `f(x)`.
pub fn per_position(
    x: &MlxArray,
    f: impl Fn(&MlxArray) -> UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    let length = crate::array_shape(x)[1];
    if !in_verify_block() || !(2..=MAX_ROWS).contains(&length) {
        return f(x);
    }
    let parts: Vec<_> = (0..length)
        .map(|i| f(&crate::utils::slice_axis(x, 1, i, i + 1)))
        .collect();
    let refs: Vec<&MlxArray> = parts.iter().map(|p| &**p).collect();
    crate::concatenate_many(&refs, 1)
}

/// `x [.., K] @ w [N, K]^T`, in f32 when either operand is f32 (as `matmul`
/// promotes); row-invariant inside a [`Scope`] (see the module docs).
pub fn dense(x: &MlxArray, w: &MlxArray) -> UniquePtr<MlxArray> {
    let matmul = |x: &MlxArray| crate::matmul(x, &crate::transpose(w));
    let Some(mode) = mode() else {
        return matmul(x);
    };
    let shape = crate::array_shape(x);
    let rows: i32 = shape[..shape.len() - 1].iter().product();
    if mode.kernel && (1..=MAX_ROWS).contains(&rows) && available() {
        let (xd, wd) = (crate::array_dtype(x), crate::array_dtype(w));
        let out_dtype = if xd == dtype::FLOAT32 || wd == dtype::FLOAT32 {
            dtype::FLOAT32
        } else {
            xd
        };
        let flat = crate::reshape(x, &[rows, shape[shape.len() - 1]]);
        if let Some(y) = matvec(&flat, w, out_dtype) {
            let mut out_shape = shape[..shape.len() - 1].to_vec();
            out_shape.push(crate::array_shape(w)[0]);
            return crate::reshape(&y, &out_shape);
        }
    }
    per_row(x, matmul)
}

/// A projection through [`dense`] when it is a plain bias-free dense layer
/// without an active runtime LoRA; otherwise its own forward through
/// [`per_row`].
pub fn linear(layer: &UnifiedLinear, x: &MlxArray) -> UniquePtr<MlxArray> {
    match layer {
        UnifiedLinear::Regular(linear)
            if linear.bias.is_none() && !layer.has_active_runtime_lora() =>
        {
            dense(x, &linear.weight)
        }
        _ => per_row(x, |x| layer.forward(x)),
    }
}

/// [`linear`] for a model that leaves a quantized projection as one product
/// over the whole block: inside a [`Scope`], a plain bias-free dense layer
/// without an active runtime LoRA goes through [`dense`], anything else
/// through its own forward. MLX's quantized product is already row-invariant
/// unless `qmv_wide` is on (`set_qmv_wide`), and splitting it would read the
/// weight once per row, which a verify round without an exactness gate
/// should not pay (issue #3418). Outside a scope this is the layer's own
/// forward, call for call, so a model that enters the scope only on request
/// is otherwise untouched.
///
/// Used by: the DeepSeek V3 decoder (`models::deepseek_v3`),
/// `models::xing4_0`, DeepSeek V3.2 and V2, Arcee, OLMoE, and
/// [`crate::layers::FusedQKVLinear::forward`] (the Llama-class attention).
pub fn linear_whole_block(layer: &UnifiedLinear, x: &MlxArray) -> UniquePtr<MlxArray> {
    if mode().is_none() {
        return layer.forward(x);
    }
    match layer {
        UnifiedLinear::Regular(linear)
            if linear.bias.is_none() && !layer.has_active_runtime_lora() =>
        {
            dense(x, &linear.weight)
        }
        _ => layer.forward(x),
    }
}

/// Whether [`quantized`] can run here: Metal, on GPU generation 15 or later.
/// Read once per process (the device does not change).
pub fn quantized_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(ffi::row_invariant_qmv_available)
}

/// Rows one row-invariant quantized product takes; [`quantized`] splits a
/// taller block into products of at most this many rows.
pub const QUANTIZED_MAX_ROWS: i32 = 16;

/// `x [.., K]` through the affine quantized projection `layer` with a
/// row-invariant kernel (issue #4185): row r of the result equals the
/// one-row product of row r bit for bit for any row count, and a block of up
/// to [`QUANTIZED_MAX_ROWS`] rows costs about one row's product (taller
/// blocks run as such chunks, which changes no bit). `None` when the layer is
/// not a plain affine quantized projection this kernel takes (dense, a bias,
/// a runtime LoRA, a global scale, scales in another dtype than `x`) or the
/// kernel is not [`quantized_available`]; the caller keeps its own route.
///
/// Both sides of an exactness contract (the verify block and the decode
/// steps it stands for) must route here; mixing it with MLX's own product
/// is not row-invariant.
///
/// Used by: `models::muse_glimmer_numerics::verify_rows::forward_in_row_chunks`.
pub fn quantized(layer: &UnifiedLinear, x: &MlxArray) -> Option<UniquePtr<MlxArray>> {
    let UnifiedLinear::Quantized { weight, bias: None } = layer else {
        return None;
    };
    let biases = weight.biases.as_ref()?;
    let x_dtype = crate::array_dtype(x);
    if weight.mode != "affine"
        || weight.global_scale.is_some()
        || layer.has_active_runtime_lora()
        || crate::array_dtype(&weight.scales) != x_dtype
        || crate::array_dtype(biases) != x_dtype
        || !quantized_available()
    {
        return None;
    }
    let product = |x: &MlxArray| {
        ffi::row_invariant_qmv(
            x,
            &weight.weight,
            &weight.scales,
            biases,
            weight.group_size,
            weight.bits,
        )
        .ok()
    };
    let shape = crate::array_shape(x);
    // A scalar has no K axis, and a leading row count past `i32` cannot be
    // sliced; decline both instead of underflowing or overflowing below.
    let (&width, leading) = shape.split_last()?;
    let rows = leading
        .iter()
        .try_fold(1i32, |rows, &d| rows.checked_mul(d))?;
    if rows <= QUANTIZED_MAX_ROWS {
        return product(x);
    }
    let flat = crate::reshape(x, &[rows, width]);
    let parts = (0..rows)
        .step_by(QUANTIZED_MAX_ROWS as usize)
        .map(|start| {
            let end = start.saturating_add(QUANTIZED_MAX_ROWS).min(rows);
            product(&crate::utils::slice_axis(&flat, 0, start, end))
        })
        .collect::<Option<Vec<_>>>()?;
    let refs: Vec<&MlxArray> = parts.iter().map(|part| &**part).collect();
    let y = crate::concatenate_many(&refs, 0);
    let mut out_shape = leading.to_vec();
    out_shape.push(*crate::array_shape(&y).last()?);
    Some(crate::reshape(&y, &out_shape))
}

/// The most rows MLX's CUDA `QuantizedMatmul` keeps on `qmv`, whose rows are
/// bit-identical to one-row products; from 8 rows it takes `qmm_sm80`, which
/// sums in another order.
const QMV_ROWS: i32 = 7;

thread_local! {
    static DECODE_ROWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether [`DecodeRowsScope`] can open: a CUDA device and a non-zero integer
/// in `MLXCEL_SDPA_DETERMINISTIC`, as MLX's CUDA backend reads it. Read once.
fn decode_rows_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        deterministic_from(std::env::var("MLXCEL_SDPA_DETERMINISTIC").ok().as_deref())
            && crate::hardware::gpu_backend_kind() == crate::hardware::GpuBackendKind::Cuda
    })
}

/// Whether the products built now run on CUDA, where [`decode_step_linear`]
/// and [`decode_step_dense`] were measured (issue #4419): MLX's GPU backend
/// is CUDA and this thread's default device is the GPU. A CUDA build whose
/// default device was moved to the CPU (`MLXCEL_DEVICE=cpu`) is not, and
/// keeps the routes it took before: there `gemv_rows` does not run, so the
/// CUDA routes would multiply every dense row alone.
///
/// Used by: [`long_context_decode_reproducible`], the Muse Glimmer CUDA
/// verify products and DFlash2 widths (`models::muse_glimmer_verify_products`,
/// `models::muse_glimmer::dflash2_verify_widths`), the Inkling 2 CUDA verify
/// block (`models::inkling2::rows`) and its probed widths
/// (`server::batch::dflash_target`).
pub fn on_cuda() -> bool {
    crate::hardware::gpu_backend_kind() == crate::hardware::GpuBackendKind::Cuda
        && ffi::default_device_is_gpu()
}

/// Whether a one-row decode attention past 256 cached positions is
/// bit-reproducible here: everywhere but CUDA, and on CUDA with
/// `MLXCEL_SDPA_DETERMINISTIC=1`. By default MLX's CUDA backend sends that
/// call to cuDNN when its keys are a leading slice of a 256-step cache
/// buffer and to `sdpa_vector` otherwise, and the cuDNN engine rounds
/// differently from call to call (issues #2128, #3898). A block-versus-chain
/// comparison at such a context then measures the kernel choice, not the
/// verify forward.
///
/// Used by: the Muse Glimmer exactness probe's long draw (issue #4419).
pub fn long_context_decode_reproducible() -> bool {
    !on_cuda() || decode_rows_available()
}

/// `f` over consecutive groups of at most `chunk` of the leading rows of
/// `x [.., K]` (flattened to `[rows, K]`), concatenated back into the
/// leading shape of `x`. One group is one call, with no concatenation.
///
/// Used by: [`decode_step_linear`], [`decode_step_dense`].
fn in_row_chunks(
    x: &MlxArray,
    chunk: i32,
    f: impl Fn(&MlxArray) -> UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    let shape = crate::array_shape(x);
    let (&width, leading) = shape.split_last().expect("rank >= 1");
    let rows: i32 = leading.iter().product();
    let chunk = chunk.max(1);
    let flat = crate::reshape(x, &[rows, width]);
    let mut parts: Vec<UniquePtr<MlxArray>> = (0..rows.max(1))
        .step_by(chunk as usize)
        .map(|start| {
            let end = (start + chunk).min(rows);
            f(&crate::utils::slice_axis(&flat, 0, start, end))
        })
        .collect();
    let y = if parts.len() == 1 {
        parts.pop().expect("one part")
    } else {
        let refs: Vec<&MlxArray> = parts.iter().map(|part| &**part).collect();
        crate::concatenate_many(&refs, 0)
    };
    let mut out_shape = leading.to_vec();
    out_shape.push(*crate::array_shape(&y).last().expect("rank >= 1"));
    crate::reshape(&y, &out_shape)
}

/// `layer.forward` over the rows of a CUDA verify block `x [.., K]`, every
/// row with the bytes of that row's own one-row forward (the decode step's
/// call), in as few weight reads as the decode step's kernels allow (issue
/// #4419):
///
/// - a quantized layer in groups of at most 7 rows: MLX's CUDA
///   `QuantizedMatmul` keeps the multirow `qmv` kernel, bit-identical per row
///   to the one-row `qmv`, below 8 rows and takes `qmm_sm80` from 8 (measured
///   on compute capability 12.1; other devices dispatch differently, and
///   there the caller's exactness probe decides);
/// - a dense layer through [`crate::gemv_rows::try_linear`] (one weight read
///   per group of 2 to [`crate::gemv_rows::MAX_ROWS`] rows with the one-row
///   `gemv`'s arithmetic, so a batched window wider than that still reads
///   each weight once per group), one row at a time where that kernel does
///   not apply;
/// - anything else, and a quantized layer with an active runtime LoRA term
///   (a dense product inside its forward), one row at a time.
///
/// The rows are flattened first, so a `[B, L, K]` block is `B * L` rows of
/// one product and MLX's batch folding does not move the kernel boundary.
/// The caller decides when this applies ([`on_cuda`], inside a verify block);
/// nothing here reads a scope. The Qwen4-Exp verify block keeps its own copy
/// of these rules (`models::qwen4_exp_linear::decode_equivalent_projection`).
///
/// Used by: `models::muse_glimmer_numerics::verify_rows::forward_in_row_chunks`
/// and the Inkling 2 verify projections (`models::inkling2::rows`).
pub fn decode_step_linear(layer: &UnifiedLinear, x: &MlxArray) -> UniquePtr<MlxArray> {
    let shape = crate::array_shape(x);
    let rows: i32 = shape[..shape.len().saturating_sub(1)].iter().product();
    if shape.len() < 2 || rows <= 1 {
        return layer.forward(x);
    }
    let forward = |rows: &MlxArray| layer.forward(rows);
    match layer {
        // A runtime LoRA term is a dense product inside the layer's forward,
        // which several rows would take off the one-row `gemv`.
        UnifiedLinear::Quantized { .. } if layer.has_active_runtime_lora() => {
            in_row_chunks(x, 1, forward)
        }
        UnifiedLinear::Quantized { .. } => in_row_chunks(x, QMV_ROWS, forward),
        UnifiedLinear::Regular(_) => in_row_chunks(x, crate::gemv_rows::MAX_ROWS, |group| {
            crate::gemv_rows::try_linear(layer, group)
                .unwrap_or_else(|| in_row_chunks(group, 1, forward))
        }),
        UnifiedLinear::HadamardQuantized { .. } => in_row_chunks(x, 1, forward),
    }
}

/// [`decode_step_linear`] for a bare dense weight: `x [.., K] @ w [N, K]^T`
/// with every row's bytes those of `matmul` of that row alone, through
/// [`crate::gemv_rows::product`] in groups of at most
/// [`crate::gemv_rows::MAX_ROWS`] rows where it applies and one row at a time
/// otherwise.
///
/// Used by: the Inkling 2 router, LM head and message controllers
/// (`models::inkling2::rows`).
pub fn decode_step_dense(x: &MlxArray, w: &MlxArray) -> UniquePtr<MlxArray> {
    let matmul = |x: &MlxArray| crate::matmul(x, &crate::transpose(w));
    let shape = crate::array_shape(x);
    let rows: i32 = shape[..shape.len().saturating_sub(1)].iter().product();
    if shape.len() < 2 || rows <= 1 {
        return matmul(x);
    }
    in_row_chunks(x, crate::gemv_rows::MAX_ROWS, |group| {
        crate::gemv_rows::product(group, w).unwrap_or_else(|| in_row_chunks(group, 1, matmul))
    })
}

/// Non-zero under C's `atoi`, which is how MLX reads its variables: leading
/// spaces and a sign, then digits up to the first other character.
fn deterministic_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim_start();
        let digits = v.strip_prefix(['+', '-']).unwrap_or(v);
        digits
            .chars()
            .take_while(char::is_ascii_digit)
            .any(|c| c != '0')
    })
}

/// While it lives, the quantized projections and causal attention built on
/// this thread give every row of a single-sequence block the kernels its
/// decode step runs (see the module docs).
#[must_use = "the scope ends when the guard is dropped"]
pub struct DecodeRowsScope {
    previous: bool,
}

impl DecodeRowsScope {
    /// Opens the scope for a verify forward over `input` (`[1, L]`, `L >= 2`)
    /// where it applies; `None`, and nothing changes, for any other shape,
    /// off CUDA, or without `MLXCEL_SDPA_DETERMINISTIC=1`.
    ///
    /// Used by: [`crate::engine::Engine::verify`].
    pub fn enter(input: &MlxArray) -> Option<Self> {
        let shape = crate::array_shape(input);
        (shape.len() == 2 && shape[0] == 1 && shape[1] >= 2 && decode_rows_available())
            .then(Self::open)
    }

    fn open() -> Self {
        Self {
            previous: DECODE_ROWS.with(|cell| cell.replace(true)),
        }
    }
}

impl Drop for DecodeRowsScope {
    fn drop(&mut self) {
        DECODE_ROWS.with(|cell| cell.set(self.previous));
    }
}

/// Whether a [`DecodeRowsScope`] is open on this thread.
///
/// Used by: the mask builders in [`crate::utils`], which then leave a plain
/// causal mask to [`crate::causal_attention`].
pub(crate) fn decode_rows() -> bool {
    DECODE_ROWS.with(std::cell::Cell::get)
}

/// The row ranges a quantized product over `x [.., L, K]` runs in: inside a
/// [`DecodeRowsScope`], when the axes before `L` are 1, chunks of at most
/// [`QMV_ROWS`] rows. `None` where the product runs whole.
fn row_chunks(x: &MlxArray) -> Option<Vec<(i32, i32)>> {
    if !decode_rows() {
        return None;
    }
    let shape = crate::array_shape(x);
    let axis = shape.len().checked_sub(2)?;
    let rows = shape[axis];
    if rows <= QMV_ROWS || shape[..axis].iter().any(|&d| d != 1) {
        return None;
    }
    let starts = (0..rows).step_by(QMV_ROWS as usize);
    Some(
        starts
            .map(|start| (start, (start + QMV_ROWS).min(rows)))
            .collect(),
    )
}

/// The quantized product, or per-row chain of them, `f(x)`; inside a
/// [`DecodeRowsScope`], over chunks of at most 7 rows of `x [.., L, K]` when
/// its other axes are 1.
///
/// Used by: `UnifiedLinear::forward`, `QuantizedEmbedding::as_linear`,
/// `compiled_swiglu_mlp`, and the fused MLPs of Gemma and Gemma 2.
pub fn quantized_rows(
    x: &MlxArray,
    f: impl Fn(&MlxArray) -> UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    let Some(chunks) = row_chunks(x) else {
        return f(x);
    };
    let axis = crate::array_shape(x).len() as i32 - 2;
    let parts: Vec<_> = chunks
        .iter()
        .map(|&(start, end)| f(&crate::utils::slice_axis(x, axis, start, end)))
        .collect();
    let refs: Vec<&MlxArray> = parts.iter().map(|part| &**part).collect();
    crate::concatenate_many(&refs, axis)
}

/// Queries, keys and values, `[B, H, L, D]` each.
pub(crate) type Qkv = (
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
);

/// [`quantized_rows`] for a fused launcher that projects `x [B, L, K]` and
/// rotates in one call: `f(chunk, start)` rotates from `start` rows past the
/// block's first position. The launcher stays, because a graph that composes
/// the same ops may round its rotation differently from the decode step.
///
/// Used by: `FusedQKVLinear::forward_split_rope_quantized` (Gemma 2) and
/// `UnifiedLinear::forward_fused_qkv_split_su_scaled_rope` (Phi-3).
pub(crate) fn quantized_qkv_rows(x: &MlxArray, f: impl Fn(&MlxArray, i32) -> Qkv) -> Qkv {
    let Some(chunks) = row_chunks(x) else {
        return f(x, 0);
    };
    let parts: Vec<Qkv> = chunks
        .iter()
        .map(|&(start, end)| f(&crate::utils::slice_axis(x, 1, start, end), start))
        .collect();
    let join = |pick: fn(&Qkv) -> &MlxArray| {
        crate::concatenate_many(&parts.iter().map(pick).collect::<Vec<_>>(), 2)
    };
    (join(|p| &p.0), join(|p| &p.1), join(|p| &p.2))
}

/// Unwindowed causal attention of a block inside a [`DecodeRowsScope`]:
/// `one_row` of every query row alone over the keys and values up to its own
/// position, which is the decode step's call. `None` outside the scope and
/// for a shape that is not one sequence appended to its cache.
///
/// Used by: [`crate::causal_attention`].
pub(crate) fn attention_rows(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    one_row: impl Fn(&MlxArray, &MlxArray, &MlxArray) -> UniquePtr<MlxArray>,
) -> Option<UniquePtr<MlxArray>> {
    if !decode_rows() {
        return None;
    }
    let (q_shape, keys) = (crate::array_shape(q), crate::array_shape(k)[2]);
    let rows = q_shape[2];
    if q_shape[0] != 1 || rows < 2 || keys < rows {
        return None;
    }
    let parts: Vec<_> = (0..rows)
        .map(|r| {
            let seen = keys - rows + r + 1;
            one_row(
                &crate::utils::slice_axis(q, 2, r, r + 1),
                &crate::utils::slice_axis(k, 2, 0, seen),
                &crate::utils::slice_axis(v, 2, 0, seen),
            )
        })
        .collect();
    let refs: Vec<&MlxArray> = parts.iter().map(|part| &**part).collect();
    Some(crate::concatenate_many(&refs, 2))
}

#[cfg(test)]
#[path = "row_invariant_tests.rs"]
mod tests;
