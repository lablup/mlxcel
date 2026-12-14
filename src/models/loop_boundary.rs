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

//! The state injection in front of every entry into a looped decoder's core.
//!
//! The first entry of a forward projects the hidden state into a write vector
//! and starts the looped state from a table indexed by absolute token
//! position; every later entry decays the hidden state instead. Each entry
//! then adds the same write vector:
//!
//! ```text
//! first entry:  write = (hidden @ projection.T) * scale;  state = initial[position]
//! later entry:  state = hidden
//! both:         retained = state * decay;  hidden = retained + write
//! ```
//!
//! With an orthogonalization epsilon, the part of `retained` along `write` is
//! removed first, in float32, and the result is cast back.
//!
//! [`LoopBoundary`] holds only weights. What one forward carries between core
//! entries lives in the [`BoundaryPass`] that forward owns, because a server
//! interleaves sequences on one model.
//!
//! Derived from `Boundary` in ACE-Music's `acemusic/lm/flash_loop.py` (Apache
//! License 2.0). See `NOTICE`.
//!
//! Used by: ACE-Music (`ace_music_loop`), through the Qwen 3.5 visit walker

use mlxcel_core::{MlxArray, UniquePtr, dtype};

/// The tensors and settings of a [`LoopBoundary`].
pub(crate) struct LoopBoundaryParams {
    /// `[hidden, hidden]`, applied as `hidden @ projection.T`.
    pub projection: UniquePtr<MlxArray>,
    /// `[hidden]` gain on the projected write vector.
    pub scale: UniquePtr<MlxArray>,
    /// `[hidden]` decay on the retained state.
    pub decay: UniquePtr<MlxArray>,
    /// `[positions, hidden]` state the first entry starts from.
    pub initial: UniquePtr<MlxArray>,
    /// Remove the write direction from the retained state, with this epsilon.
    pub ortho_eps: Option<f32>,
    /// The visits that enter the core, in execution order.
    pub entry_visits: Vec<usize>,
}

/// The boundary of a looped decoder; see the module docs.
pub(crate) struct LoopBoundary {
    projection_t: UniquePtr<MlxArray>,
    scale: UniquePtr<MlxArray>,
    decay: UniquePtr<MlxArray>,
    initial: UniquePtr<MlxArray>,
    ortho_eps: Option<f32>,
    entry_visits: Vec<usize>,
    positions: i32,
}

impl LoopBoundary {
    /// Check the tensor shapes against `hidden` and build the boundary.
    pub(crate) fn new(params: LoopBoundaryParams, hidden: usize) -> Result<Self, String> {
        let width = i32::try_from(hidden).map_err(|_| format!("hidden size {hidden}"))?;
        for (name, tensor, expected) in [
            ("projection", &params.projection, vec![width, width]),
            ("scale", &params.scale, vec![width]),
            ("decay", &params.decay, vec![width]),
        ] {
            let shape = mlxcel_core::array_shape(tensor);
            if shape != expected {
                return Err(format!(
                    "loop boundary {name} has shape {shape:?}, expected {expected:?}"
                ));
            }
        }
        let table = mlxcel_core::array_shape(&params.initial);
        let positions = match table[..] {
            [positions, columns] if positions > 0 && columns == width => positions,
            _ => {
                return Err(format!(
                    "loop boundary initial state has shape {table:?}, expected [positions, {width}]"
                ));
            }
        };
        if params.entry_visits.is_empty() {
            return Err("loop boundary has no core entry".to_string());
        }
        Ok(Self {
            projection_t: mlxcel_core::transpose(&params.projection),
            scale: params.scale,
            decay: params.decay,
            initial: params.initial,
            ortho_eps: params.ortho_eps,
            entry_visits: params.entry_visits,
            positions,
        })
    }

    /// Token positions the initial state covers: the hard context limit.
    pub(crate) fn positions(&self) -> usize {
        self.positions as usize
    }

    /// `Err` when `length` tokens starting at `start` leave the initial state.
    /// A slice past its end would clamp, so this is checked before every use.
    pub(crate) fn check_span(&self, start: i32, length: i32) -> Result<(), String> {
        match start.checked_add(length) {
            Some(end) if start >= 0 && end <= self.positions => Ok(()),
            _ => Err(format!(
                "positions {start}..{} exceed the model's limit of {} tokens",
                i64::from(start) + i64::from(length),
                self.positions
            )),
        }
    }

    /// Start one forward of `length` tokens per row. `starts` holds the
    /// absolute position of the first token: one value for every row, or one
    /// per row. It must be read before any layer advances its cache.
    ///
    /// # Panics
    ///
    /// When a span leaves the initial state. Entry points that can return an
    /// error call [`Self::check_span`] first.
    pub(crate) fn begin(&self, starts: Vec<i32>, length: i32) -> BoundaryPass<'_> {
        for &start in &starts {
            if let Err(reason) = self.check_span(start, length) {
                panic!("loop boundary: {reason}");
            }
        }
        BoundaryPass {
            boundary: self,
            starts,
            length,
            write: None,
        }
    }

    /// The initial state for a forward: `[length, hidden]` for one shared
    /// start, `[rows, length, hidden]` for one start per row.
    fn initial_state(&self, starts: &[i32], length: i32) -> UniquePtr<MlxArray> {
        if let [start] = *starts {
            return mlxcel_core::slice(&self.initial, &[start, 0], &[start + length, i32::MAX]);
        }
        let positions: Vec<i32> = starts
            .iter()
            .flat_map(|&start| start..start + length)
            .collect();
        let indices = mlxcel_core::from_slice_i32(&positions, &[starts.len() as i32, length]);
        mlxcel_core::take(&self.initial, &indices, 0)
    }
}

/// What one forward hands from core entry to core entry.
pub(crate) struct BoundaryPass<'a> {
    boundary: &'a LoopBoundary,
    starts: Vec<i32>,
    length: i32,
    /// The write vector of the first entry, reused by the later ones.
    write: Option<UniquePtr<MlxArray>>,
}

impl BoundaryPass<'_> {
    /// The hidden state visit `visit` should run on, or `None` when no
    /// boundary sits in front of it.
    pub(crate) fn apply(&mut self, visit: usize, hidden: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        let boundary = self.boundary;
        if !boundary.entry_visits.contains(&visit) {
            return None;
        }
        // CUDA promotes mixed f32/bf16 operations to bf16. Widen the
        // boundary operands before they touch a float32 hidden state, not
        // the rounded result. Keep the initial table's own bf16 arithmetic.
        let fp32 = mlxcel_core::array_dtype(hidden) == dtype::FLOAT32;
        let widen = |x: &MlxArray| fp32.then(|| mlxcel_core::astype(x, dtype::FLOAT32));
        let (write, retained) = match self.write.take() {
            None => {
                let projection = widen(&boundary.projection_t);
                let scale = widen(&boundary.scale);
                let projected = mlxcel_core::matmul(
                    hidden,
                    projection.as_deref().unwrap_or(&boundary.projection_t),
                );
                let state = boundary.initial_state(&self.starts, self.length);
                (
                    mlxcel_core::multiply(&projected, scale.as_deref().unwrap_or(&boundary.scale)),
                    mlxcel_core::multiply(&state, &boundary.decay),
                )
            }
            Some(write) => {
                let decay = widen(&boundary.decay);
                (
                    write,
                    mlxcel_core::multiply(hidden, decay.as_deref().unwrap_or(&boundary.decay)),
                )
            }
        };
        let retained = match boundary.ortho_eps {
            Some(eps) => remove_direction(&retained, &write, eps),
            None => retained,
        };
        let retained = widen(&retained).unwrap_or(retained);
        let injected = mlxcel_core::add(&retained, &write);
        self.write = Some(write);
        Some(injected)
    }
}

/// `value` minus its component along `direction`, per position, computed in
/// float32 and returned in the dtype of `value`.
fn remove_direction(value: &MlxArray, direction: &MlxArray, eps: f32) -> UniquePtr<MlxArray> {
    let original = mlxcel_core::array_dtype(value);
    let value = mlxcel_core::astype(value, dtype::FLOAT32);
    let direction = mlxcel_core::astype(direction, dtype::FLOAT32);
    let dot = mlxcel_core::sum_axis(&mlxcel_core::multiply(&value, &direction), -1, true);
    let norm = mlxcel_core::sum_axis(&mlxcel_core::multiply(&direction, &direction), -1, true);
    let eps = mlxcel_core::full_f32(&[1], eps, dtype::FLOAT32);
    let coefficient = mlxcel_core::divide(&dot, &mlxcel_core::add(&norm, &eps));
    let along = mlxcel_core::multiply(&coefficient, &direction);
    mlxcel_core::astype(&mlxcel_core::subtract(&value, &along), original)
}

#[cfg(test)]
#[path = "loop_boundary_tests.rs"]
mod tests;
