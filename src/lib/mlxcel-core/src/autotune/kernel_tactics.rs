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

//! Per-row-bucket launch tactics of the in-tree CUDA kernels.
//!
//! The process-wide knobs of [`super::catalog`] hold one value for every
//! launch. The launch parameters here depend on the row count of the launch
//! (a decode step's batch, a prefill chunk's tokens) and on the device, so
//! they are held per (op, geometry, row bucket) in a table the launchers read
//! (`src/lib/mlxcelverse/kernels/kernel_tactics.h`). A tuning profile carries
//! the table as `kernel_tactics`; `mlxcel tune --kernels` measures it with
//! micro-benchmarks ([`super::ops::kernel_tactic_ops`]).
//!
//! An entry only replaces the launcher's built-in rule for its bucket; an
//! explicitly set environment variable for the same knob still wins, and a
//! bucket without an entry keeps the rule.

use serde::{Deserialize, Serialize};

use crate::ffi;

/// Largest row bucket a profile may name: the table holds 24 power-of-two
/// buckets, 1 to 2^23 rows.
pub const MAX_TACTIC_ROWS: u32 = 1 << 23;

/// A launch parameter with a per-row-bucket table entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelOp {
    /// Heads per block of the fused per-head norm + RoPE.
    HeadNormRopeHpb,
    /// FP8 paged decode ring: query heads per CTA.
    PagedRingGroup,
    /// FP8 paged decode ring: KV splits per (row, head group).
    PagedRingSplits,
    /// FP8 paged decode ring: the narrow ring.
    PagedRingNarrow,
    /// FP8 paged decode ring at head dim 256: three warps per CTA.
    PagedRingW3,
    /// Fused Gemma norms: lane layout (1) or a thread per vector (0).
    GemmaNormLane,
    /// Affine 4-bit tensor-core matrix-vector kernel: block layout as
    /// `10 * warps + steps per load`, one value per weight shape (entries use
    /// row bucket 1 and serve every row count).
    AffineQmvLayout,
}

impl KernelOp {
    pub const ALL: [KernelOp; 7] = [
        KernelOp::HeadNormRopeHpb,
        KernelOp::PagedRingGroup,
        KernelOp::PagedRingSplits,
        KernelOp::PagedRingNarrow,
        KernelOp::PagedRingW3,
        KernelOp::GemmaNormLane,
        KernelOp::AffineQmvLayout,
    ];

    /// The op's index in the C++ table (`mlxcel::tactics::Op`).
    #[must_use]
    pub fn id(self) -> i32 {
        match self {
            KernelOp::HeadNormRopeHpb => 0,
            KernelOp::PagedRingGroup => 1,
            KernelOp::PagedRingSplits => 2,
            KernelOp::PagedRingNarrow => 3,
            KernelOp::PagedRingW3 => 4,
            KernelOp::GemmaNormLane => 5,
            KernelOp::AffineQmvLayout => 6,
        }
    }

    /// The name a profile spells the op with.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            KernelOp::HeadNormRopeHpb => "head_norm_rope_hpb",
            KernelOp::PagedRingGroup => "paged_ring_group",
            KernelOp::PagedRingSplits => "paged_ring_splits",
            KernelOp::PagedRingNarrow => "paged_ring_narrow",
            KernelOp::PagedRingW3 => "paged_ring_w3",
            KernelOp::GemmaNormLane => "gemma_norm_lane",
            KernelOp::AffineQmvLayout => "affine_qmv_layout",
        }
    }

    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|op| op.name() == name)
    }

    /// Whether `value` is one the launcher accepts for this op.
    #[must_use]
    pub fn allows(self, value: i32) -> bool {
        match self {
            KernelOp::HeadNormRopeHpb => matches!(value, 1 | 2 | 4 | 8),
            KernelOp::PagedRingGroup => (1..=8).contains(&value),
            KernelOp::PagedRingSplits => (1..=256).contains(&value),
            KernelOp::PagedRingNarrow | KernelOp::PagedRingW3 | KernelOp::GemmaNormLane => {
                matches!(value, 0 | 1)
            }
            KernelOp::AffineQmvLayout => AFFINE_QMV_LAYOUTS.contains(&value),
        }
    }
}

/// Block layouts of the affine 4-bit tensor-core kernel, `10 * warps + steps
/// per load` (`affine_qmv_tc_layout_valid` in the CUDA overlay's qmm/qmv.cu).
pub const AFFINE_QMV_LAYOUTS: [i32; 11] = [21, 22, 41, 42, 81, 82, 83, 84, 161, 162, 321];

/// Geometry key of an N x K weight for [`KernelOp::AffineQmvLayout`]:
/// `((N / 16) << 10) | (K / 128)`, the key the CUDA launcher builds. None when
/// the kernel cannot take the shape or the key does not fit.
#[must_use]
pub fn affine_qmv_geometry(n: usize, k: usize) -> Option<u32> {
    if n == 0 || k == 0 || !n.is_multiple_of(16) || !k.is_multiple_of(128) {
        return None;
    }
    let (bn, bk) = (n / 16, k / 128);
    (bk < 1 << 10 && bn < 1 << 21).then_some(((bn as u32) << 10) | bk as u32)
}

/// Geometry key of a launch that depends on a head count and a head dim
/// (`(heads << 16) | head_dim`), the form the C++ launchers build.
#[must_use]
pub fn geometry(heads_or_group: usize, head_dim: usize) -> u32 {
    ((heads_or_group as u32) << 16) | (head_dim as u32 & 0xffff)
}

/// One table entry: `op` uses `value` for launches of `geometry` whose row
/// count rounds up to `rows`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelTactic {
    pub op: String,
    pub geometry: u32,
    pub rows: u32,
    pub value: i32,
}

impl KernelTactic {
    #[must_use]
    pub fn new(op: KernelOp, geometry: u32, rows: u32, value: i32) -> Self {
        Self {
            op: op.name().to_string(),
            geometry,
            rows,
            value,
        }
    }

    /// The op, when the entry is one the table accepts: a known op, a value
    /// the op allows, a power-of-two row bucket within the table, and a
    /// geometry the C++ side can hold.
    pub fn validate(&self) -> Result<KernelOp, String> {
        let op = KernelOp::from_name(&self.op)
            .ok_or_else(|| format!("unknown kernel tactic op {:?}", self.op))?;
        if !op.allows(self.value) {
            return Err(format!(
                "{} does not take the value {}",
                self.op, self.value
            ));
        }
        if !self.rows.is_power_of_two() || self.rows > MAX_TACTIC_ROWS {
            return Err(format!(
                "{} rows {} is not a power of two up to {MAX_TACTIC_ROWS}",
                self.op, self.rows
            ));
        }
        if self.geometry > i32::MAX as u32 {
            return Err(format!(
                "{} geometry {} is out of range",
                self.op, self.geometry
            ));
        }
        Ok(op)
    }
}

/// Write one entry into the launchers' table. `value` -1 clears the bucket
/// back to the built-in rule.
pub fn set_tactic(op: KernelOp, geometry: u32, rows: u32, value: i32) -> bool {
    ffi::kernel_tactic_set(op.id(), geometry as i32, i64::from(rows), value)
}

/// The table's value for (op, geometry, bucket of `rows`), or -1.
#[must_use]
pub fn get_tactic(op: KernelOp, geometry: u32, rows: u32) -> i32 {
    ffi::kernel_tactic_get(op.id(), geometry as i32, i64::from(rows))
}

/// Clear the whole table.
pub fn clear_tactics() {
    ffi::kernel_tactic_clear();
}

/// Apply a profile's entries. Returns how many were set and a line for each
/// entry that was refused.
pub fn apply_kernel_tactics(entries: &[KernelTactic]) -> (usize, Vec<String>) {
    let mut set = 0;
    let mut refused = Vec::new();
    for e in entries {
        match e.validate() {
            Ok(op) => {
                if set_tactic(op, e.geometry, e.rows, e.value) {
                    set += 1;
                } else {
                    refused.push(format!(
                        "{} geometry {:#x}: the table has no free geometry slot",
                        e.op, e.geometry
                    ));
                }
            }
            Err(why) => refused.push(why),
        }
    }
    (set, refused)
}

#[cfg(test)]
#[path = "kernel_tactics_tests.rs"]
mod kernel_tactics_tests;
