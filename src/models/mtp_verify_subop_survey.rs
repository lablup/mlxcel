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

//! Per-sub-operation block-versus-rows survey for a batched MTP verify
//! (issue #3878), test-only.
//!
//! A batched verify may run a sub-operation over the whole `[.., K, ..]`
//! block only where that gives the bytes `K` single-row calls give. Whether
//! it does is a property of the kernel MLX dispatches at `M = K` against
//! `M = 1` on the running backend, so it is measured: [`survey`] runs one
//! operation both ways on the same rows, counts the differing bytes, and
//! times both arms so a row-identical kernel that still re-reads its weight
//! per row shows up as no saving.
//!
//! Used by: `mellum_mtp_verify_survey_tests`, `nemotron_h_mtp_verify_survey_tests`.

use std::time::Instant;

use mlxcel_core::utils::slice_axis;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::mtp_block_verify::BlockVerifyPlan;

/// A comma-separated `usize` list from the environment.
pub(crate) fn env_list(name: &str, default: &[usize]) -> Vec<usize> {
    std::env::var(name)
        .ok()
        .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
        .unwrap_or_else(|| default.to_vec())
}

/// The block plans named by `MTP_VERIFY_SURVEY_PLANS` (comma-separated;
/// default `batched,row_router,row_rope,row_projections`, the gate's own ladder). `batched` and
/// `rows` are the two extremes; a `+`-joined list of `projections`, `norms`,
/// `rope`, `router`, `mlp` and `head` batches exactly those sub-operations,
/// and a leading `-` batches all but them (`-rope`).
pub(crate) fn plans_from_env() -> Vec<(String, BlockVerifyPlan)> {
    let spec = std::env::var("MTP_VERIFY_SURVEY_PLANS")
        .unwrap_or_else(|_| "batched,row_router,row_rope,row_projections".to_owned());
    spec.split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(|name| {
            let (inverted, fields) = match name.strip_prefix('-') {
                Some(rest) => (true, rest),
                None => (false, name),
            };
            let mut plan = match (name, inverted) {
                ("batched", _) => BlockVerifyPlan::BATCHED,
                ("row_projections", _) => BlockVerifyPlan::ROW_PROJECTIONS,
                ("row_router", _) => BlockVerifyPlan::ROW_ROUTER,
                ("row_rope", _) => BlockVerifyPlan::ROW_ROPE,
                (_, true) => BlockVerifyPlan::BATCHED,
                _ => BlockVerifyPlan::ROWS,
            };
            if !matches!(
                name,
                "batched" | "rows" | "row_projections" | "row_router" | "row_rope"
            ) {
                for field in fields.split('+') {
                    let slot = match field {
                        "projections" => &mut plan.projections,
                        "norms" => &mut plan.norms,
                        "rope" => &mut plan.rope,
                        "router" => &mut plan.router,
                        "mlp" => &mut plan.mlp,
                        "head" => &mut plan.head,
                        other => panic!("MTP_VERIFY_SURVEY_PLANS: unknown sub-operation {other}"),
                    };
                    *slot = !inverted;
                }
            }
            (name.to_owned(), plan)
        })
        .collect()
}

/// Median of `samples`, milliseconds or any other unit.
pub(crate) fn median_of(samples: Vec<f64>) -> f64 {
    median(samples)
}

/// One surveyed operation at one block width.
#[derive(Debug, Clone)]
pub(crate) struct SubopVerdict {
    pub(crate) name: String,
    pub(crate) width: usize,
    /// Rows whose block output differs from the single-row call's.
    pub(crate) differing_rows: usize,
    pub(crate) differing_bytes: usize,
    pub(crate) total_bytes: usize,
    /// Median wall time of one block call, milliseconds.
    pub(crate) block_ms: f64,
    /// Median wall time of `width` single-row calls, milliseconds.
    pub(crate) rows_ms: f64,
}

impl SubopVerdict {
    pub(crate) fn is_equal(&self) -> bool {
        self.differing_bytes == 0
    }

    /// One tab-separated `SUBOP` line.
    pub(crate) fn line(&self) -> String {
        format!(
            "SUBOP\t{}\tK={}\t{}\trows={}\tbytes={}/{}\tblock_ms={:.3}\trows_ms={:.3}\tratio={:.2}",
            self.name,
            self.width,
            if self.is_equal() { "EQUAL" } else { "DIFFERS" },
            self.differing_rows,
            self.differing_bytes,
            self.total_bytes,
            self.block_ms,
            self.rows_ms,
            self.block_ms / self.rows_ms.max(1e-9),
        )
    }
}

fn bytes_of(array: &MlxArray) -> Vec<u8> {
    let array = mlxcel_core::contiguous(array, false);
    mlxcel_core::eval(&array);
    mlxcel_core::array_to_raw_bytes(&array)
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

/// A standalone copy of row `index` of `block` along `axis`. Materialized:
/// MLX picks kernels on contiguity, and a decode step's input is its own
/// buffer, not a strided view of a block.
pub(crate) fn row_of(block: &MlxArray, axis: i32, index: i32) -> UniquePtr<MlxArray> {
    let row = mlxcel_core::contiguous(&slice_axis(block, axis, index, index + 1), false);
    mlxcel_core::eval(&row);
    row
}

/// Survey `op` over `block`, whose rows lie along `axis` (also the row axis
/// of `op`'s output). `op(input, start)` receives either the whole block
/// (`start == 0`) or one row and the row's index, for an operation whose
/// result depends on the position (RoPE).
pub(crate) fn survey(
    name: &str,
    block: &MlxArray,
    axis: i32,
    reps: usize,
    op: impl Fn(&MlxArray, usize) -> UniquePtr<MlxArray>,
) -> SubopVerdict {
    mlxcel_core::eval(block);
    let width = mlxcel_core::array_shape(block)[axis as usize] as usize;
    let rows: Vec<UniquePtr<MlxArray>> = (0..width)
        .map(|index| row_of(block, axis, index as i32))
        .collect();
    survey_with(
        name,
        width,
        axis,
        reps,
        || op(block, 0),
        |index| op(&rows[index], index),
    )
}

/// [`survey`] for an operation whose single-row call does not take a row of
/// the block as its input (a convolution reads a window): `block()` yields
/// the `width`-row output, `row(index)` the single-row call's.
pub(crate) fn survey_with(
    name: &str,
    width: usize,
    axis: i32,
    reps: usize,
    block: impl Fn() -> UniquePtr<MlxArray>,
    row: impl Fn(usize) -> UniquePtr<MlxArray>,
) -> SubopVerdict {
    let block_out = block();
    mlxcel_core::eval(&block_out);
    let mut differing_rows = 0;
    let mut differing_bytes = 0;
    let mut total_bytes = 0;
    for index in 0..width {
        let single = bytes_of(&row(index));
        let batched = bytes_of(&slice_axis(
            &block_out,
            axis,
            index as i32,
            index as i32 + 1,
        ));
        assert_eq!(single.len(), batched.len(), "{name}: row widths differ");
        let differing = single.iter().zip(&batched).filter(|(a, b)| a != b).count();
        differing_rows += usize::from(differing > 0);
        differing_bytes += differing;
        total_bytes += single.len();
    }

    let mut block_ms = Vec::with_capacity(reps);
    let mut rows_ms = Vec::with_capacity(reps);
    for _ in 0..reps.max(1) {
        let start = Instant::now();
        mlxcel_core::eval(&block());
        block_ms.push(start.elapsed().as_secs_f64() * 1e3);
        let start = Instant::now();
        for index in 0..width {
            mlxcel_core::eval(&row(index));
        }
        rows_ms.push(start.elapsed().as_secs_f64() * 1e3);
    }
    SubopVerdict {
        name: name.to_owned(),
        width,
        differing_rows,
        differing_bytes,
        total_bytes,
        block_ms: median(block_ms),
        rows_ms: median(rows_ms),
    }
}
