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

//! Decode-equivalent reductions for Qwen4-Exp's gate projections.

use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::{MlxArray, UniquePtr};

/// Rows a quantized projection takes in one call off Metal while every row
/// still gets the bytes of a single-row call. On GB10 (compute capability
/// 12.1, where this was measured) CUDA's `QuantizedMatmul` keeps the multirow
/// `qmv` kernel, which is bit-identical per row to the one-row decode `qmv`,
/// while `M * B < 8` and switches to `qmm_sm80` from 8 rows (`qmv_below` in
/// the mlxcelverse CUDA overlay's `quantized/quantized.cpp`;
/// `TargetQuantization::Affine` in `src/cli/draft_block_policy.rs` records the
/// same boundary). Other devices dispatch differently (on compute capability
/// 9.x `qmm_sm90` can take over from 2 rows, on 10.x `affine_qmv_tc` serves
/// 1 to 64 affine rows), and there the exactness probe decides whether the
/// groups keep decode's bytes. Issue #4228.
const OFF_METAL_ROW_EXACT_QUANTIZED_ROWS: i32 = 7;

/// `linear` applied to every row of `x` exactly as single-row decode applies
/// it (issue #2880). A dense matrix takes `gemv` for one row and `gemm` for
/// several, which reduce in different orders, so a dense projection takes
/// [`dense_rows_decode_equivalent`]: one weight read for the block on CUDA
/// (issue #4336), one row at a time elsewhere. A quantized one takes `qmv`
/// per row below the batch limit: on Metal that covers every verify width,
/// and off Metal a block wider than [`OFF_METAL_ROW_EXACT_QUANTIZED_ROWS`]
/// runs in chunks of at most that many rows (issue #4228). The exactness
/// probe measures the result.
///
/// Used by: the speculative verify block (router, shared-expert gate,
/// hyper-connection mix and injection, the GatedDeltaNet `b` and `a` gate
/// projections, an untied LM head).
pub(super) fn decode_equivalent_projection(
    linear: &UnifiedLinear,
    x: &MlxArray,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    if shape.len() < 2 || shape[shape.len() - 2] <= 1 {
        return linear.forward(x);
    }
    match linear {
        UnifiedLinear::Quantized { .. } => {
            quantized_rows_decode_equivalent(x, |rows| linear.forward(rows))
        }
        UnifiedLinear::Regular(_) => dense_rows_decode_equivalent(linear, x),
        UnifiedLinear::HadamardQuantized { .. } => in_row_chunks(x, 1, |rows| linear.forward(rows)),
    }
}

/// A dense `linear` over the rows of a verify block `x`, every row with the
/// bytes of single-row decode's `matmul`.
///
/// On CUDA `mlxcel_core::gemv_rows` reads each weight row once for up to
/// `gemv_rows::MAX_ROWS` input rows and gives every row the one-row `gemv`'s
/// arithmetic (issue #3912). The ModelOpt NVFP4 pack keeps every projection
/// but the routed experts dense bf16, so before this the verify block read
/// each of those weights once per row and a block of `K` cost about `K`
/// classic steps of dense reads (issue #4336). Where the kernel does not
/// apply (Metal, `MLXCEL_GEMV_ROWS=0`, a dtype mismatch, an active LoRA term,
/// a block wider than its limit) the block runs one row at a time, as
/// before.
///
/// Used by: [`decode_equivalent_projection`], [`verify_rows_projection`],
/// the shared expert of a verify block (`qwen4_exp_moe.rs`).
pub(super) fn dense_rows_decode_equivalent(
    linear: &UnifiedLinear,
    x: &MlxArray,
) -> UniquePtr<MlxArray> {
    if let UnifiedLinear::Regular(dense) = linear
        && !dense.has_active_lora()
        && let Some(y) = mlxcel_core::gemv_rows::product(x, &dense.weight)
    {
        return match &dense.bias {
            Some(bias) => mlxcel_core::add(&y, bias),
            None => y,
        };
    }
    in_row_chunks(x, 1, |rows| linear.forward(rows))
}

/// `linear` over the rows of a verify block `x` off Metal, in the calls
/// that keep single-row decode's arithmetic: quantized in the row groups of
/// [`quantized_rows_decode_equivalent`], dense through
/// [`dense_rows_decode_equivalent`], anything else one row at a time. On
/// Metal, and for a single row, it is the layer's own call.
///
/// Used by: the shared expert of a verify block (`qwen4_exp_moe.rs`).
pub(super) fn off_metal_verify_projection(
    linear: &UnifiedLinear,
    x: &MlxArray,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    if shape.len() < 2 || shape[shape.len() - 2] <= 1 || mlxcel_core::metal_is_available() {
        return linear.forward(x);
    }
    decode_equivalent_projection(linear, x)
}

/// `linear` over the rows of a speculative verify block, off Metal in the
/// calls that keep single-row decode's arithmetic (see [`verify_rows`]). On
/// Metal every projection keeps its single call, which the exactness probe
/// measures there (issue #4228).
///
/// Used by: the GatedDeltaNet input and output projections and the PLE key
/// and value projections of a verify block.
pub(super) fn verify_rows_projection(linear: &UnifiedLinear, x: &MlxArray) -> UniquePtr<MlxArray> {
    verify_rows(
        x,
        matches!(linear, UnifiedLinear::Quantized { .. }),
        |rows| linear.forward(rows),
        |block| match linear {
            UnifiedLinear::Regular(_) => Some(dense_rows_decode_equivalent(linear, block)),
            _ => None,
        },
    )
}

/// `project` (a matmul over the last axis) over the rows of a speculative
/// verify block `x`. Off Metal a `quantized` product runs in the row groups
/// of [`quantized_rows_decode_equivalent`]. Any other product first offers
/// the whole block to `one_read`, which returns the block's rows with
/// decode's bytes in one weight read when it can (a dense weight through
/// `mlxcel_core::gemv_rows` on CUDA, issue #4336), and otherwise runs one row
/// at a time (`gemm` over several rows reduces in another order than
/// decode's `gemv`; the ModelOpt NVFP4 pack keeps every projection but the
/// routed experts dense). On Metal, and for a single row, it is one call.
///
/// Used by: [`verify_rows_projection`], the tied LM head of a verify block
/// (`Qwen4ExpModel::logits_decode_equivalent`).
pub(super) fn verify_rows(
    x: &MlxArray,
    quantized: bool,
    project: impl Fn(&MlxArray) -> UniquePtr<MlxArray>,
    one_read: impl FnOnce(&MlxArray) -> Option<UniquePtr<MlxArray>>,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    if shape.len() < 2 || shape[shape.len() - 2] <= 1 || mlxcel_core::metal_is_available() {
        return project(x);
    }
    if quantized {
        return quantized_rows_decode_equivalent(x, project);
    }
    match one_read(x) {
        Some(out) => out,
        None => in_row_chunks(x, 1, project),
    }
}

/// `project` (a quantized matmul over the last axis) applied to the rows of
/// `x` in calls that keep the single-row decode arithmetic: one call on
/// Metal, chunks of at most [`OFF_METAL_ROW_EXACT_QUANTIZED_ROWS`] rows
/// elsewhere.
///
/// Used by: [`decode_equivalent_projection`], [`verify_rows`].
fn quantized_rows_decode_equivalent(
    x: &MlxArray,
    project: impl Fn(&MlxArray) -> UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    if shape.len() < 2
        || mlxcel_core::metal_is_available()
        || shape[shape.len() - 2] <= OFF_METAL_ROW_EXACT_QUANTIZED_ROWS
    {
        return project(x);
    }
    in_row_chunks(x, OFF_METAL_ROW_EXACT_QUANTIZED_ROWS, project)
}

/// `project` applied to consecutive chunks of at most `chunk` rows of `x`
/// (axis -2), concatenated back in order by one op, so each row is copied
/// once however many chunks there are.
fn in_row_chunks(
    x: &MlxArray,
    chunk: i32,
    project: impl Fn(&MlxArray) -> UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    let axis = shape.len() - 2;
    let rows = shape[axis];
    let mut out: Vec<UniquePtr<MlxArray>> = Vec::new();
    let mut row = 0;
    while row < rows {
        let stop_row = (row + chunk).min(rows);
        let mut start = vec![0; shape.len()];
        let mut stop = shape.clone();
        start[axis] = row;
        stop[axis] = stop_row;
        out.push(project(&mlxcel_core::slice(x, &start, &stop)));
        row = stop_row;
    }
    if out.len() <= 1 {
        return out.pop().expect("at least one row");
    }
    let parts: Vec<&MlxArray> = out
        .iter()
        .map(|part| part.as_ref().expect("a projected chunk"))
        .collect();
    mlxcel_core::concatenate_many(&parts, axis as i32)
}

/// Match mlx-vlm's `_row_invariant_quantized_projection`: each prefill token
/// uses the singleton quantized matrix-vector kernel rather than a batched QMM.
pub(super) fn row_invariant_projection(
    linear: &UnifiedLinear,
    x: &MlxArray,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    let UnifiedLinear::Quantized { weight, bias } = linear else {
        return linear.forward(x);
    };
    if shape.len() != 3
        || shape[1] <= 1
        || weight.bits == 1
        || weight.global_scale.is_some()
        || !weight.runtime_loras.is_empty()
    {
        return linear.forward(x);
    }
    let x = mlxcel_core::contiguous(x, false);
    let x = mlxcel_core::reshape(&x, &[shape[0], shape[1], 1, 1, shape[2]]);
    let w = mlxcel_core::expand_dims(&weight.weight, 0);
    let scales = mlxcel_core::expand_dims(&weight.scales, 0);
    let biases = weight
        .biases
        .as_ref()
        .map(|b| mlxcel_core::expand_dims(b, 0));
    let indices = mlxcel_core::zeros(&[shape[0], shape[1], 1], mlxcel_core::dtype::INT32);
    // SAFETY: nullable pointers reference arrays alive for the entire FFI call.
    // The loader validates packed dimensions and quantization parameters.
    let out = unsafe {
        mlxcel_core::gather_qmm(
            &x,
            &w,
            &scales,
            biases
                .as_ref()
                .map_or(std::ptr::null(), |b| b.as_ref().unwrap() as *const MlxArray),
            std::ptr::null(),
            indices.as_ref().unwrap() as *const MlxArray,
            true,
            weight.group_size,
            weight.bits,
            false,
            &weight.mode,
            std::ptr::null(),
        )
    };
    let width = mlxcel_core::array_shape(&weight.weight)[0];
    let out = mlxcel_core::reshape(&out, &[shape[0], shape[1], width]);
    match bias {
        Some(bias) => mlxcel_core::add(&out, bias),
        None => out,
    }
}

/// Fuse the four GatedDeltaNet decode projections exactly as mlx-vlm does.
/// Prefill still uses the original matrices and its row-invariant gate paths.
pub(super) fn fused_decode_projection(linears: &[&UnifiedLinear]) -> Option<UnifiedLinear> {
    use mlxcel_core::layers::QuantizedWeight;
    let mut parts = Vec::with_capacity(linears.len());
    for linear in linears {
        let UnifiedLinear::Quantized { weight, bias: None } = linear else {
            return None;
        };
        if weight.mode != "affine"
            || weight.global_scale.is_some()
            || !weight.runtime_loras.is_empty()
            || weight.biases.is_none()
            || weight.bits == 1
        {
            return None;
        }
        parts.push(weight);
    }
    let first = *parts.first()?;
    if parts.iter().any(|weight| {
        weight.bits != first.bits
            || weight.group_size != first.group_size
            || mlxcel_core::array_dtype(&weight.scales) != mlxcel_core::array_dtype(&first.scales)
            || mlxcel_core::array_dtype(weight.biases.as_ref().unwrap())
                != mlxcel_core::array_dtype(&first.scales)
    }) {
        return None;
    }
    let join = |arrays: Vec<&MlxArray>| {
        let mut result = mlxcel_core::copy(arrays[0]);
        for array in &arrays[1..] {
            result = mlxcel_core::concatenate(&result, array, 0);
        }
        mlxcel_core::eval(&result);
        result
    };
    let weight = join(parts.iter().map(|w| w.weight.as_ref().unwrap()).collect());
    let scales = join(parts.iter().map(|w| w.scales.as_ref().unwrap()).collect());
    let biases = join(
        parts
            .iter()
            .map(|w| w.biases.as_ref().unwrap().as_ref().unwrap())
            .collect(),
    );
    Some(UnifiedLinear::new(
        QuantizedWeight::new(weight, scales, biases, first.group_size, first.bits),
        None,
    ))
}

/// Whether the tests assert that a verify block's row groups keep
/// single-row decode's bytes on this backend: on Metal (one call per
/// projection, the probe's original home) and on compute capability 12.1,
/// where [`OFF_METAL_ROW_EXACT_QUANTIZED_ROWS`] was measured. Elsewhere (other
/// CUDA devices, ROCm, CPU) the tests print what they measure instead, since
/// production is gated by the exactness probe there (issue #4228).
#[cfg(test)]
pub(super) fn verify_row_groups_measured_exact() -> bool {
    mlxcel_core::metal_is_available()
        || mlxcel_core::cuda_arch::cuda_compute_capability() == Some((12, 1))
}

#[cfg(test)]
#[path = "qwen4_exp_linear_tests.rs"]
mod tests;
