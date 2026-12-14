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

//! Shared pieces of the batched MTP verify forward (issue #3878).
//!
//! The Mellum and Nemotron-H verify forwards replayed `[bonus] ++ draft` as
//! one single-token decode step per position, which is byte-identical to
//! classic decode by construction and reads every weight once per position.
//! The block forward keeps everything stateful on that per-position path
//! (cache writes, the attention call, Mamba-2 convolution and SSM steps) and
//! may run the stateless per-row operations over the whole block: the
//! projections, norms, RoPE, MoE router, routed experts and LM head. Whether
//! a block call of one of those gives the bytes of `K` single-row calls
//! depends on the kernel MLX picks at `M = K`, so a [`BlockVerifyPlan`] names
//! the ones that are batched, and [`gate_block_width`] picks the most batched
//! plan the family's block-versus-chain probe finds byte-identical on the
//! loaded checkpoint, per width. A width with no such plan keeps the
//! decode-step chain.
//!
//! What that buys is bounded by what the backend keeps row-identical. On
//! CUDA a dense `matmul` is not: one row takes MLX's gemv kernel, several
//! take cuBLASLt, and the two sum in different orders. Dense projections
//! carry most of the weight traffic a block could share (on the Nemotron 3.5
//! Super NVFP4 pack too, whose Mamba, attention, latent, router and head
//! projections are BF16; only its experts are NVFP4, and MLX's `fp_qmv` is
//! row-identical). A batched dense projection therefore goes through
//! [`block_projection`], which on CUDA reads the weight once for the block
//! and gives each row the one-row gemv's bytes (`mlxcel_core::gemv_rows`,
//! issue #3912). Measurements in
//! `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`.
//!
//! Used by: `mellum_mtp_block_verify`, `nemotron_h_mtp_block_verify` and the
//! two families' MTP hooks.

use std::cell::Cell;
use std::sync::OnceLock;

use mlxcel_core::layers::{UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::slice_axis;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::speculative_exactness::{
    BlockChainExactness, ProbeKey, allow_inexact, mtp_exactness_gate,
};

/// Which stateless sub-operations a batched verify runs over the whole block.
/// A `false` field runs that sub-operation one row at a time inside the block
/// forward, with the single-token decode step's own call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockVerifyPlan {
    /// Dense and quantized linear projections (attention q/k/v/o, Mamba
    /// in/out, MoE latent projections).
    pub(crate) projections: bool,
    /// RMS norms, including the gated Mamba norm.
    pub(crate) norms: bool,
    /// The rotary embedding of a block of queries and keys.
    pub(crate) rope: bool,
    /// The MoE router's gate projection, a dense product on every family.
    pub(crate) router: bool,
    /// The feed-forward half past the router: a dense MLP, or the routed
    /// experts' gathers.
    pub(crate) mlp: bool,
    /// The LM head.
    pub(crate) head: bool,
}

impl BlockVerifyPlan {
    /// Every stateless sub-operation over the block.
    pub(crate) const BATCHED: Self = Self {
        projections: true,
        norms: true,
        rope: true,
        router: true,
        mlp: true,
        head: true,
    };

    /// Everything over the block but the MoE router's gate product, the one
    /// dense `matmul` a quantized checkpoint keeps.
    pub(crate) const ROW_ROUTER: Self = Self {
        router: false,
        ..Self::BATCHED
    };

    /// Everything over the block but RoPE and the router: MLX's CUDA RoPE
    /// takes a different kernel for one row than for several (#2191), and a
    /// router's routing past its gate product is the family's own.
    pub(crate) const ROW_ROPE: Self = Self {
        rope: false,
        router: false,
        ..Self::BATCHED
    };

    /// The norms and the routed experts' gathers over the block; the
    /// projections, the router, RoPE and the LM head one row at a time. The
    /// plan for a backend whose batched dense product is not row-identical
    /// and has no [`block_projection`] kernel, or with that kernel turned off
    /// (`MLXCEL_GEMV_ROWS=0`): measured on GB10, a dense `matmul` of `M = K`
    /// rows (every BF16 projection of Mellum and of the Nemotron 3.5 Super
    /// NVFP4 pack, and both LM heads) does not give a row the bytes of the
    /// `M = 1` call, while the norms and the expert gathers are
    /// row-identical.
    pub(crate) const ROW_PROJECTIONS: Self = Self {
        projections: false,
        norms: true,
        rope: false,
        router: false,
        mlp: true,
        head: false,
    };

    /// Every sub-operation one row at a time: the block forward's control
    /// flow with the decode chain's calls.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) const ROWS: Self = Self {
        projections: false,
        norms: false,
        rope: false,
        router: false,
        mlp: false,
        head: false,
    };

    /// The sub-operations both plans batch. A block forward that batches
    /// fewer sub-operations than a proven one is proven too: a sub-operation
    /// run per row is the decode step's own call.
    pub(crate) fn intersect(self, other: Self) -> Self {
        Self {
            projections: self.projections && other.projections,
            norms: self.norms && other.norms,
            rope: self.rope && other.rope,
            router: self.router && other.router,
            mlp: self.mlp && other.mlp,
            head: self.head && other.head,
        }
    }

    /// Whether the plan reads each dense projection and the LM head once per
    /// block rather than once per row: the half of the batching that lowers a
    /// verify forward's cost below the decode chain's on a bandwidth-bound
    /// backend (issue #3912). The B = 1 MTP default requires the full
    /// [`Self::BATCHED`] plan, not just this property (issue #3960; see
    /// [`BlockVerifyWidths::runs_measured_batched_plan`]).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn batches_weight_reads(self) -> bool {
        self.projections && self.head
    }
}

/// How one verify forward runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MtpVerifyMode {
    /// One single-token decode step per position.
    Chain,
    /// One block forward under `plan`.
    Block(BlockVerifyPlan),
}

/// `MLXCEL_MTP_VERIFY_BLOCK`: `0`/`false`/`no`/`off` keeps the decode-step
/// chain for every Mellum and Nemotron-H verify forward. Read once.
pub(crate) fn block_verify_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("MLXCEL_MTP_VERIFY_BLOCK")
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
            })
            .unwrap_or(true)
    })
}

thread_local! {
    static TEST_PLAN: Cell<Option<BlockVerifyPlan>> = const { Cell::new(None) };
    static TEST_FAULT: Cell<bool> = const { Cell::new(false) };
}

/// The plans a model's gate probes, most batched first, stopping at the
/// first that is byte-identical: [`BlockVerifyPlan::BATCHED`], then
/// [`BlockVerifyPlan::ROW_ROUTER`], [`BlockVerifyPlan::ROW_ROPE`] and
/// [`BlockVerifyPlan::ROW_PROJECTIONS`]. A test's installed plan replaces
/// the ladder.
pub(crate) fn candidate_plans() -> Vec<BlockVerifyPlan> {
    match TEST_PLAN.with(Cell::get) {
        Some(plan) => vec![plan],
        None => vec![
            BlockVerifyPlan::BATCHED,
            BlockVerifyPlan::ROW_ROUTER,
            BlockVerifyPlan::ROW_ROPE,
            BlockVerifyPlan::ROW_PROJECTIONS,
        ],
    }
}

/// Install `plan` as this thread's only [`candidate_plans`] entry until the
/// guard drops.
#[cfg(test)]
pub(crate) fn plan_for_test(plan: BlockVerifyPlan) -> impl Drop {
    struct Reset(Option<BlockVerifyPlan>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_PLAN.with(|slot| slot.set(self.0));
        }
    }
    Reset(TEST_PLAN.with(|slot| slot.replace(Some(plan))))
}

/// Make every batched projection on this thread inexact until the guard
/// drops, so a test can watch the gate decline a width.
#[cfg(test)]
pub(crate) fn fault_for_test() -> impl Drop {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_FAULT.with(|slot| slot.set(self.0));
        }
    }
    Reset(TEST_FAULT.with(|slot| slot.replace(true)))
}

/// A batched projection's output, perturbed when a test asked for a fault.
/// One thread-local read in a serving build.
pub(crate) fn batched_projection(out: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
    if TEST_FAULT.with(Cell::get) {
        return mlxcel_core::multiply_scalar(&out, 1.0625);
    }
    out
}

/// `linear` over a whole verify block (`[.., rows, K]`). A dense layer's
/// product goes through `mlxcel_core::gemv_rows`, which on CUDA reads the
/// weight once and gives every row the bytes of the decode step's one-row
/// `matmul`; a quantized layer, or a backend without that kernel, takes the
/// layer's own forward.
pub(crate) fn block_projection(linear: &UnifiedLinear, block: &MlxArray) -> UniquePtr<MlxArray> {
    batched_projection(mlxcel_core::gemv_rows::linear(linear, block))
}

/// `block @ weight^T` for a bare dense weight (a router's gate), as
/// [`block_projection`] forms a dense layer's product.
pub(crate) fn block_dense(block: &MlxArray, weight: &MlxArray) -> UniquePtr<MlxArray> {
    mlxcel_core::gemv_rows::product(block, weight)
        .unwrap_or_else(|| mlxcel_core::matmul(block, &mlxcel_core::transpose(weight)))
}

/// A tied LM head (`embedding.as_linear`) over a whole verify block, as
/// [`block_projection`] forms a dense layer's product.
pub(crate) fn block_tied_head(
    embedding: &UnifiedEmbedding,
    block: &MlxArray,
) -> UniquePtr<MlxArray> {
    batched_projection(mlxcel_core::gemv_rows::tied_head(embedding, block))
}

/// A standalone copy of rows `start..end` of `block` along `axis`. MLX picks
/// kernels on contiguity, and a decode step's operand is its own buffer, not
/// a strided view of a block (the GLM4 MoE Lite verify drifted on exactly
/// that), so every row handed to a decode-shaped call goes through here.
pub(crate) fn rows_of(block: &MlxArray, axis: i32, start: i32, end: i32) -> UniquePtr<MlxArray> {
    mlxcel_core::contiguous(&slice_axis(block, axis, start, end), false)
}

/// `op` over `block` in groups of at most `group` rows along `axis`,
/// concatenated back along the same axis. `op` receives the group and the
/// index of its first row.
pub(crate) fn by_row_groups(
    block: &MlxArray,
    axis: i32,
    group: i32,
    op: impl Fn(&MlxArray, i32) -> UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(block);
    let axis = if axis < 0 {
        shape.len() as i32 + axis
    } else {
        axis
    };
    let rows = shape[axis as usize];
    let group = group.max(1);
    if rows <= group {
        return op(block, 0);
    }
    let parts: Vec<UniquePtr<MlxArray>> = (0..rows)
        .step_by(group as usize)
        .map(|start| {
            op(
                &rows_of(block, axis, start, (start + group).min(rows)),
                start,
            )
        })
        .collect();
    let refs: Vec<&MlxArray> = parts
        .iter()
        .map(|part| part.as_ref().expect("a sub-operation returns an array"))
        .collect();
    mlxcel_core::concatenate_many(&refs, axis)
}

/// `op` over the whole `block` when `batched`, one row at a time otherwise.
pub(crate) fn block_or_rows(
    batched: bool,
    block: &MlxArray,
    axis: i32,
    op: impl Fn(&MlxArray, i32) -> UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    if batched {
        op(block, 0)
    } else {
        by_row_groups(block, axis, 1, op)
    }
}

/// The verify widths one loaded model may run as a block.
///
/// A gate run at width `K` probes every width in `2..=K`, so a pass proves
/// all of them and a failure says nothing about the narrower ones already
/// proven.
#[derive(Debug, Default)]
pub(crate) struct BlockVerifyWidths {
    /// Widest width a probe proved byte-identical (`0`: none).
    proven: Cell<usize>,
    /// Narrowest width a probe declined (`0`: none).
    declined: Cell<usize>,
    /// The plan the proven widths run under: the intersection of every plan
    /// a probe proved.
    plan: Cell<Option<BlockVerifyPlan>>,
}

/// What [`BlockVerifyWidths`] knows about one width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlockWidthVerdict {
    Proven,
    Declined,
    Unknown,
}

impl BlockVerifyWidths {
    pub(crate) fn verdict(&self, width: usize) -> BlockWidthVerdict {
        if width < 2 {
            return BlockWidthVerdict::Declined;
        }
        if width <= self.proven.get() {
            return BlockWidthVerdict::Proven;
        }
        match self.declined.get() {
            0 => BlockWidthVerdict::Unknown,
            declined if width >= declined => BlockWidthVerdict::Declined,
            _ => BlockWidthVerdict::Unknown,
        }
    }

    pub(crate) fn prove(&self, width: usize, plan: BlockVerifyPlan) {
        self.proven.set(self.proven.get().max(width));
        self.plan.set(Some(match self.plan.get() {
            Some(proven) => proven.intersect(plan),
            None => plan,
        }));
    }

    /// The plan proven widths run under, once any width is proven.
    pub(crate) fn plan(&self) -> Option<BlockVerifyPlan> {
        self.plan.get()
    }

    /// The plan a verify block of `width` rows runs under, or `None` when that
    /// width runs the decode-step chain (not proven, or the block verify is
    /// off through `MLXCEL_MTP_VERIFY_BLOCK=0`).
    pub(crate) fn proven_plan(&self, width: usize) -> Option<BlockVerifyPlan> {
        if !block_verify_enabled() || self.verdict(width) != BlockWidthVerdict::Proven {
            return None;
        }
        self.plan.get()
    }

    /// Whether a verify block of `width` rows runs the fully batched plan
    /// ([`BlockVerifyPlan::BATCHED`]), the only rung the B = 1 MTP default
    /// was measured on (issue #3929 on GB10). The lower rungs that still
    /// batch the weight reads ([`BlockVerifyPlan::ROW_ROUTER`],
    /// [`BlockVerifyPlan::ROW_ROPE`]) answer `false` until a measurement
    /// covers them (issue #3960).
    ///
    /// Used by: `NemotronHModel::mtp_verify_batches_weight_reads`.
    pub(crate) fn runs_measured_batched_plan(&self, width: usize) -> bool {
        self.proven_plan(width) == Some(BlockVerifyPlan::BATCHED)
    }

    pub(crate) fn decline(&self, width: usize) {
        if width <= self.proven.get() {
            return;
        }
        let current = self.declined.get();
        if current == 0 || width < current {
            self.declined.set(width);
        }
    }
}

/// Whether MTP may engage at `key.block_size`, deciding on the way whether
/// verify blocks up to that width run batched.
///
/// `probe(mode)` is the family's block-versus-chain probe with the verify
/// forward in `mode`; in [`MtpVerifyMode::Block`] it must cover every width
/// in `2..=key.block_size`. The [`candidate_plans`] are probed most batched
/// first. The first byte-identical one proves the width, and its verdict is
/// the gate's. If none is, the width keeps the chain and the chain's own
/// probe is what the gate records, so a batched divergence costs the
/// speed-up, not MTP. With `MLXCEL_MTP_ALLOW_INEXACT` set the most batched
/// plan is kept even when it diverges and the gate logs the forfeited
/// contract, as it does for every other family.
///
/// The verdict is memoized per key for the process by
/// [`mtp_exactness_gate`]; a second model instance that finds the key cached
/// has proven nothing itself and keeps the chain.
///
/// Used by: `MellumWrapper::mtp_gate_block_width`,
/// `NemotronHModel::mtp_exactness_allows`.
pub(crate) fn gate_block_width(
    family: &'static str,
    widths: &BlockVerifyWidths,
    key: ProbeKey,
    probe: impl Fn(MtpVerifyMode) -> BlockChainExactness,
) -> bool {
    let width = key.block_size as usize;
    let ran = Cell::new(false);
    let allowed = mtp_exactness_gate(key, || {
        ran.set(true);
        if !block_verify_enabled() {
            widths.decline(width);
            return probe(MtpVerifyMode::Chain);
        }
        let mut first = None;
        for plan in candidate_plans() {
            let verdict = probe(MtpVerifyMode::Block(plan));
            if verdict.is_equal() {
                widths.prove(width, plan);
                tracing::info!(
                    block_size = width,
                    ?plan,
                    "{family} MTP verify runs as one block at this width"
                );
                return verdict;
            }
            tracing::info!(
                block_size = width,
                ?plan,
                "{family} batched MTP verify is not byte-identical to the decode chain under \
                 this plan: {}",
                verdict.reason()
            );
            first.get_or_insert((plan, verdict));
        }
        if allow_inexact()
            && let Some((plan, verdict)) = first
        {
            widths.prove(width, plan);
            return verdict;
        }
        widths.decline(width);
        tracing::warn!(
            block_size = width,
            "{family} batched MTP verify is not byte-identical to the decode chain at this \
             width; verify blocks of this width run one decode step per position instead"
        );
        probe(MtpVerifyMode::Chain)
    });
    if !ran.get() && widths.verdict(width) == BlockWidthVerdict::Unknown {
        widths.decline(width);
    }
    allowed
}

/// The mode a verify forward of `width` rows runs in. A width nothing has
/// decided yet runs `gate` first (the family's [`gate_block_width`] call),
/// which a server or CLI has already done at startup for its block size.
///
/// Used by: `MellumWrapper::mtp_verify_mode`,
/// `NemotronHModel::mtp_verify_mode`.
pub(crate) fn verify_mode(
    widths: &BlockVerifyWidths,
    width: usize,
    gate: impl FnOnce(),
) -> MtpVerifyMode {
    if width < 2 || !block_verify_enabled() {
        return MtpVerifyMode::Chain;
    }
    if widths.verdict(width) == BlockWidthVerdict::Unknown {
        gate();
    }
    match (widths.verdict(width), widths.plan()) {
        (BlockWidthVerdict::Proven, Some(plan)) => MtpVerifyMode::Block(plan),
        _ => MtpVerifyMode::Chain,
    }
}

/// The token segments one probe draw verifies, for a gate at `block_size`:
/// for every width in `2..=block_size`, one block that is kept whole and one
/// whose drafts are all rejected. `walk` supplies the tokens in order.
///
/// Used by: the Mellum and Nemotron-H block-versus-chain probes.
pub(crate) fn probe_segments(block_size: usize) -> Vec<(usize, bool)> {
    (2..=block_size)
        .flat_map(|width| [(width, false), (width, true)])
        .collect()
}

/// Tokens [`probe_segments`] consumes at `block_size`.
pub(crate) fn probe_walk_len(block_size: usize) -> usize {
    probe_segments(block_size)
        .iter()
        .map(|(width, _)| width)
        .sum()
}

#[cfg(test)]
#[path = "mtp_block_verify_tests.rs"]
mod tests;
