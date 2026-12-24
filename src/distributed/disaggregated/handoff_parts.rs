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

//! The parts of a handoff payload larger than one transport frame (#4304).
//!
//! The sender splits the payload into ordered [`PART_BYTES`] frames under one
//! ticket and waits for the acknowledgement of each before it sends the next.
//! That keeps at most one part per transfer in the decode node's inbound
//! queue, which reads sockets regardless of how fast the role loop drains it,
//! and it keeps the parts in order even if two of them travel on different
//! pooled connections.

use anyhow::{Context, ensure};
use bytes::Bytes;

use crate::distributed::transport::TransportMessage;

/// Payload bytes of one part. The role loop hashes and copies a part between
/// two decode steps, which holds the active streams for about 0.8 ms per MiB on
/// an M1 Ultra: 25 ms at this size, 47 ms at 64 MiB. Larger parts gain little:
/// 1 GiB over loopback beside a stream with 15 ms steps took 3.0 s at this size
/// and 2.5 s at 64 MiB, and without the steps both took 2.1 s.
pub(super) const PART_BYTES: usize = 32 << 20;

/// What a ticketed payload frame adds to its bytes: two u32 lengths, the
/// fixed-width ticket tag and one u64 shape dimension.
const FRAME_OVERHEAD: usize = 4 + "kv-cache-handoff/v1/".len() + 32 + 1 + 32 + 4 + 8;

/// The largest payload that fits one frame of `max_frame` bytes.
pub(super) fn frame_payload(max_frame: usize) -> usize {
    max_frame.saturating_sub(FRAME_OVERHEAD)
}

/// The bytes of each part but the last. A part's shape has a second dimension.
pub(super) fn part_payload(max_frame: usize) -> usize {
    PART_BYTES.min(frame_payload(max_frame).saturating_sub(8))
}

/// Free `payload` on another thread: unmapping gigabytes takes a while on some
/// systems, and would hold the role loop.
pub(super) fn discard(payload: impl Send + 'static) {
    #[cfg(test)]
    DISCARDED.set(DISCARDED.get() + 1);
    if let Ok(runtime) = tokio::runtime::Handle::try_current() {
        drop(runtime.spawn_blocking(move || drop(payload)));
    }
}

#[cfg(test)]
thread_local! {
    /// Calls of [`discard`] on this thread.
    pub(super) static DISCARDED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Bytes whose last reference may go on the role loop: see [`discard`].
#[derive(Default)]
pub(super) struct OffLoop<T: Default + Send + 'static>(pub T);

impl<T: Default + Send + 'static> Drop for OffLoop<T> {
    fn drop(&mut self) {
        discard(std::mem::take(&mut self.0));
    }
}

/// The received prefix of a payload. It grows with the parts, never from the
/// size the offer claims, and hashes them as they arrive so that no digest of
/// the whole payload stalls the active streams at the end.
#[derive(Default)]
pub(super) struct Assembly {
    bytes: OffLoop<Vec<u8>>,
    hasher: blake3::Hasher,
}

impl Assembly {
    /// Append the part at `shape`, `[bytes, offset]`, and return how much of
    /// the `total` is here. Only the next expected part of at most `limit` bytes
    /// is accepted.
    pub fn append(
        &mut self,
        shape: &[usize],
        part: &[u8],
        limit: usize,
        total: u64,
    ) -> anyhow::Result<u64> {
        let bytes = &mut self.bytes.0;
        let held = bytes.len();
        // The peer chooses the shape's length, so print a bounded piece of it.
        ensure!(
            shape == [part.len(), held] && !part.is_empty(),
            "expected the part at byte {held}, got {} bytes with a {}-dimensional shape {:?}",
            part.len(),
            shape.len(),
            &shape[..shape.len().min(2)]
        );
        ensure!(
            part.len() <= limit,
            "a part of {} bytes exceeds the limit of {limit} bytes",
            part.len()
        );
        let end = held + part.len();
        ensure!(
            end as u64 <= total,
            "the parts exceed the granted {total} bytes"
        );
        if bytes.capacity() < end {
            // Doubling keeps the copies linear, and the clamp keeps the buffer
            // inside the budget the grant charged.
            let target = end.max((2 * held).min(total as usize));
            bytes
                .try_reserve_exact(target - held)
                .context("no memory for the KV parts")?;
        }
        bytes.extend_from_slice(part);
        self.hasher.update(part);
        Ok(end as u64)
    }

    pub fn finish(mut self) -> Whole {
        Whole {
            digest: self.hasher.finalize(),
            bytes: std::mem::take(&mut self.bytes.0),
        }
    }

    #[cfg(test)]
    pub fn capacity(&self) -> usize {
        self.bytes.0.capacity()
    }
}

/// A payload assembled from its parts, with the digest of what arrived.
pub(super) struct Whole {
    pub bytes: Vec<u8>,
    pub digest: blake3::Hash,
}

/// A complete payload to import: one frame, or the assembled parts.
pub(super) enum Payload {
    Frame(TransportMessage),
    Parts { tag: String, whole: Whole },
}

impl From<TransportMessage> for Payload {
    fn from(frame: TransportMessage) -> Self {
        Self::Frame(frame)
    }
}

/// A payload on its way out, one frame or several parts of it at a time.
pub(super) struct Outgoing {
    bytes: Bytes,
    /// Bytes per part, or `None` for a payload that goes as one frame.
    part: Option<usize>,
    sent: usize,
}

impl Outgoing {
    pub fn new(bytes: Bytes, part: Option<usize>) -> Self {
        Self {
            bytes,
            part,
            sent: 0,
        }
    }

    pub fn sent(&self) -> u64 {
        self.sent as u64
    }

    pub fn is_sent(&self) -> bool {
        self.sent == self.bytes.len()
    }

    /// The next frame under `tag`, or `None` once everything is sent.
    pub fn next(&mut self, tag: String) -> Option<TransportMessage> {
        if self.is_sent() {
            return None;
        }
        let start = self.sent;
        self.sent = self
            .part
            .map_or(self.bytes.len(), |part| self.bytes.len().min(start + part));
        let data = self.bytes.slice(start..self.sent);
        let mut shape = vec![data.len()];
        shape.extend(self.part.map(|_| start));
        Some(TransportMessage::TensorData {
            tensor_id: tag,
            shape,
            data,
        })
    }
}
