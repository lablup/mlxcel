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

//! The initial-state table of the ACE-Music loop: one row per token position,
//! read from the checkpoint or generated and checked against the reference.

use std::path::Path;

use mlxcel_core::weights::load_safetensors;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use sha2::{Digest, Sha256};

use super::{CONTEXT_POSITIONS, LOOP_DIR, LOOP_INITIAL_STATE, err};

/// Seed of the generated initial-state table.
const INITIAL_STATE_SEED: u64 = 42;

/// The width the pinned rows below belong to.
pub(super) const PINNED_WIDTH: usize = 2048;

/// Position and SHA-256 of the little-endian bf16 bytes of four whole rows of
/// the table Python mlx generates for [`PINNED_WIDTH`]. A generated table must
/// reproduce them.
///
/// The whole table is not pinned: MLX's CPU and Metal backends round 43 of its
/// 50,331,648 values differently (by at most two steps), so one digest over it
/// would refuse a correct table on another backend. These rows are equal on
/// both.
pub(super) const PINNED_ROWS: [(i32, &str); 4] = [
    (
        0,
        "4dc6a64a19afe757211461a85f936fc34a34e2608396e9c81deafa0be7697c6a",
    ),
    (
        1,
        "a223765484f77fb1ddcc1e52f176ff3ac657e3159c5eb97a76fd447bf694c513",
    ),
    (
        12_345,
        "63000b4a1ae1fa8f89baed905b15ba2114c5440239805178e2bc0936e24471f3",
    ),
    (
        24_575,
        "9f96ea3dca795741d4cd12ea6055a6e050f2f50fb59e99be2efa7d74cc1e6e5b",
    ),
];

/// The state the first core entry starts from, one row per token position:
/// the checkpoint's own table when it ships one, else the generated one.
pub(super) fn initial_state(loop_dir: &Path, width: i32) -> Result<UniquePtr<MlxArray>, String> {
    let path = loop_dir.join(LOOP_INITIAL_STATE);
    if path.is_file() {
        let mut weights = load_safetensors(&path).map_err(err)?;
        let table = weights
            .remove("initial_state")
            .ok_or_else(|| err(format!("{} has no tensor initial_state", path.display())))?;
        let shape = mlxcel_core::array_shape(&table);
        let expected = [CONTEXT_POSITIONS as i32, width];
        if shape != expected {
            return Err(err(format!(
                "initial_state has shape {shape:?}, expected {expected:?}"
            )));
        }
        if mlxcel_core::array_dtype(&table) != dtype::BFLOAT16 {
            return Err(err("initial_state must be bfloat16"));
        }
        return Ok(table);
    }
    if width != PINNED_WIDTH as i32 {
        return Err(err(format!(
            "{LOOP_DIR}/{LOOP_INITIAL_STATE} is missing, and a generated initial state can only \
             be checked for hidden size {PINNED_WIDTH}, found {width}"
        )));
    }
    let table = generated_initial_state(width);
    check_pinned_rows(&table)?;
    Ok(table)
}

/// `normal(key 42) / sqrt(width)` in bf16. The division is not replaced by a
/// multiplication with the reciprocal, which rounds some entries differently.
pub(super) fn generated_initial_state(width: i32) -> UniquePtr<MlxArray> {
    let key = mlxcel_core::random_key(INITIAL_STATE_SEED);
    let shape = [CONTEXT_POSITIONS as i32, width];
    // SAFETY: `key` is a live array for the whole call, which only reads it.
    let normal = unsafe { mlxcel_core::random_normal(&shape, dtype::BFLOAT16, &*key) };
    let root = mlxcel_core::full_f32(&[1], f64::from(width).sqrt() as f32, dtype::BFLOAT16);
    mlxcel_core::divide(&normal, &root)
}

/// `Err` when a generated table differs from [`PINNED_ROWS`], which means this
/// build's random generator is not the one the checkpoint was trained with.
pub(super) fn check_pinned_rows(table: &MlxArray) -> Result<(), String> {
    for (row, expected) in PINNED_ROWS {
        let values = mlxcel_core::slice(table, &[row, 0], &[row + 1, i32::MAX]);
        let digest = Sha256::digest(mlxcel_core::array_to_raw_bytes(&values));
        let found: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        if found != expected {
            return Err(err(format!(
                "the generated initial state differs from the reference at position {row}; \
                 provide {LOOP_DIR}/{LOOP_INITIAL_STATE}"
            )));
        }
    }
    Ok(())
}
