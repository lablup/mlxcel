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

//! Step-grown row buffers: the [`KVCache`](super::KVCache) growth scheme for
//! tensors that live outside a `KVCache`.
//!
//! A buffer holds `capacity` rows along one axis, of which the first `len` are
//! valid. An append that fits writes into the spare rows; one that does not
//! first extends the buffer by the append rounded up to `step` rows, the way
//! `KVCache` and mlx-lm grow theirs. A single-row append goes in place
//! (#1959) when [`StepRows`] can prove its own last write produced the buffer
//! and nothing rolled it back since; every other write is MLX's functional
//! `slice_update`, which copies when another holder still shares the buffer.
//!
//! The quantized MLA latent ([`super::latent_quant`]) grows its four buffers
//! through [`grow_rows`] and [`write_rows`]; model-owned recurrent slots that
//! grow per token (GLM-5 Next's sparse latent and indexer pools, issue #3880)
//! use [`StepRows`], which carries the buffer and its in-place proof between
//! steps.

use cxx::UniquePtr;

use super::kv_inplace_write_enabled;
use crate::concatenate;
use crate::ffi::{self, MlxArray};

/// `arr[.., 0..len, ..]` along `axis`.
#[must_use]
pub fn prefix_rows(arr: &MlxArray, axis: usize, len: i32) -> UniquePtr<MlxArray> {
    let stops: Vec<i32> = ffi::array_shape(arr)
        .iter()
        .enumerate()
        .map(|(i, &d)| if i == axis { len } else { d })
        .collect();
    ffi::slice(arr, &vec![0; stops.len()], &stops)
}

/// Rows of `arr` along `axis`, or 0 when `arr` has no such axis.
#[must_use]
pub fn rows_along(arr: &MlxArray, axis: usize) -> i32 {
    ffi::array_shape(arr).get(axis).copied().unwrap_or(0)
}

/// Extend `slot` so it has room for `extra` more rows along `axis`, shaped
/// and typed like `like`, keeping its first `prev` rows.
pub fn grow_rows(
    slot: &mut Option<UniquePtr<MlxArray>>,
    like: &MlxArray,
    axis: usize,
    prev: i32,
    extra: i32,
) {
    let mut pad_shape = ffi::array_shape(like);
    pad_shape[axis] = extra;
    let pad = ffi::zeros(&pad_shape, ffi::array_dtype(like));
    *slot = Some(match slot.as_ref() {
        Some(existing) if prev > 0 => {
            // Normalize to the live prefix first: the buffer can be longer
            // than `prev` after a logical `trim` (issue #1209).
            if rows_along(existing, axis) == prev {
                concatenate(existing, &pad, axis as i32)
            } else {
                concatenate(&prefix_rows(existing, axis, prev), &pad, axis as i32)
            }
        }
        _ => pad,
    });
}

/// Write `rows` into `slot` at `[prev, live_len)` along `axis`.
///
/// # Panics
///
/// When `slot` is empty: grow it with [`grow_rows`] first.
pub fn write_rows(
    slot: &mut Option<UniquePtr<MlxArray>>,
    rows: &MlxArray,
    axis: usize,
    prev: i32,
    live_len: i32,
) {
    let buf = slot.as_ref().expect("grown before the write");
    let stops: Vec<i32> = ffi::array_shape(buf)
        .iter()
        .enumerate()
        .map(|(i, &d)| if i == axis { live_len } else { d })
        .collect();
    let starts: Vec<i32> = (0..stops.len())
        .map(|i| if i == axis { prev } else { 0 })
        .collect();
    *slot = Some(ffi::slice_update(buf, rows, &starts, &stops));
}

/// `n` rounded up to a whole number of `step` rows (at least one step).
#[must_use]
pub fn step_extent(n: i32, step: i32) -> i32 {
    let step = step.max(1);
    (n.max(1) + step - 1) / step * step
}

/// Proof that the next single-row write into a buffer may go in place
/// (#1959): a second handle to the array this buffer's own last write
/// produced, and the valid length right after that write.
///
/// The proof holds only while the buffer is still that array (nothing outside
/// [`StepRows::append`] replaced it) and the next row lands exactly at that
/// length (no rollback since). The row was then never valid for anyone, so a
/// holder sharing the buffer (a prompt-cache snapshot, a restored state) keeps
/// reading the rows it considers valid. Holding the handle keeps its id from
/// being reused.
pub struct OwnWriteMarker {
    handle: UniquePtr<MlxArray>,
    live_len: i32,
}

impl OwnWriteMarker {
    /// Record that `buffer` was just produced by its owner's own write,
    /// leaving `live_len` rows valid.
    #[must_use]
    pub fn new(buffer: &MlxArray, live_len: i32) -> Self {
        Self {
            handle: ffi::array_handle_clone(buffer),
            live_len,
        }
    }

    /// Whether a row written at `prev` into `buffer` may go in place.
    #[must_use]
    pub fn proves_private(&self, buffer: &MlxArray, prev: i32) -> bool {
        self.live_len == prev && ffi::array_same_handle(&self.handle, buffer)
    }
}

/// A buffer grown `step` rows at a time along `axis`, plus the in-place proof
/// of its last write. The valid length is the caller's (a layer's consumed
/// token count, say), passed to every call.
pub struct StepRows {
    /// The buffer; rows past the caller's valid length are spare.
    pub buffer: Option<UniquePtr<MlxArray>>,
    /// Proof that the buffer's next single-row write may go in place.
    pub marker: Option<OwnWriteMarker>,
    axis: usize,
    step: i32,
}

impl StepRows {
    /// An empty buffer along `axis` growing `step` rows at a time.
    #[must_use]
    pub fn new(axis: usize, step: i32) -> Self {
        Self::from_parts(None, None, axis, step)
    }

    /// Rebuild from a buffer and marker kept elsewhere between steps.
    #[must_use]
    pub fn from_parts(
        buffer: Option<UniquePtr<MlxArray>>,
        marker: Option<OwnWriteMarker>,
        axis: usize,
        step: i32,
    ) -> Self {
        Self {
            buffer,
            marker,
            axis,
            step: step.max(1),
        }
    }

    /// Split into `(buffer, marker)` for storage between steps.
    #[must_use]
    pub fn into_parts(self) -> (Option<UniquePtr<MlxArray>>, Option<OwnWriteMarker>) {
        (self.buffer, self.marker)
    }

    /// Rows the buffer holds, valid or spare.
    #[must_use]
    pub fn capacity(&self) -> i32 {
        self.buffer
            .as_deref()
            .map_or(0, |b| rows_along(b, self.axis))
    }

    /// The first `len` rows, or `None` while the buffer is empty.
    #[must_use]
    pub fn valid(&self, len: i32) -> Option<UniquePtr<MlxArray>> {
        let buf = self.buffer.as_deref()?;
        (len > 0).then(|| prefix_rows(buf, self.axis, len))
    }

    /// Append `rows` after the first `prev` valid rows and return the
    /// `prev + n` valid rows.
    ///
    /// # Panics
    ///
    /// When `prev` exceeds the buffer's capacity (a caller bookkeeping bug).
    pub fn append(&mut self, rows: &MlxArray, prev: i32) -> UniquePtr<MlxArray> {
        let n = rows_along(rows, self.axis);
        assert!(
            prev <= self.capacity(),
            "step-grown buffer: {prev} valid rows exceed capacity {}",
            self.capacity()
        );
        if self.buffer.is_none() || prev + n > self.capacity() {
            let extra = step_extent(n, self.step);
            grow_rows(&mut self.buffer, rows, self.axis, prev, extra);
            self.marker = None;
        }
        let live_len = prev + n;
        let private = n == 1
            && kv_inplace_write_enabled()
            && ffi::default_device_is_gpu()
            && match (&self.marker, self.buffer.as_deref()) {
                (Some(m), Some(buf)) => m.proves_private(buf, prev),
                _ => false,
            };
        if private {
            let buf = self.buffer.as_ref().expect("grown above");
            let start: Vec<i32> = (0..ffi::array_shape(buf).len())
                .map(|i| if i == self.axis { prev } else { 0 })
                .collect();
            self.buffer = Some(ffi::inplace_slice_write(buf, rows, &start));
        } else {
            write_rows(&mut self.buffer, rows, self.axis, prev, live_len);
        }
        let buf = self.buffer.as_deref().expect("written above");
        self.marker = Some(OwnWriteMarker::new(buf, live_len));
        prefix_rows(buf, self.axis, live_len)
    }
}
