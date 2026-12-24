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

//! Which peers are still sending (#4374).
//!
//! A frame reaches `recv` only when it is complete, which takes a while for a
//! large one on a slow link. The connection tasks count the bytes as they
//! arrive, so that a node waiting for a frame can tell such a link from a peer
//! that died.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::transport::Received;

#[derive(Default)]
struct Peer {
    connections: usize,
    /// Complete frames that `recv` has not returned.
    waiting: usize,
    /// The size of those with tensor data.
    payload: u64,
    bytes: Arc<AtomicU64>,
}

/// What has arrived from every peer with an open inbound connection, or with a
/// frame that waits.
#[derive(Clone, Default)]
pub(super) struct PeerProgress(Arc<Mutex<HashMap<String, Peer>>>);

impl PeerProgress {
    fn peers(&self) -> MutexGuard<'_, HashMap<String, Peer>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Count a new connection from `peer`, until the result is dropped.
    pub fn connect(&self, peer: &str) -> PeerConnection {
        let mut peers = self.peers();
        let entry = peers.entry(peer.to_owned()).or_default();
        entry.connections += 1;
        PeerConnection {
            bytes: entry.bytes.clone(),
            peer: peer.to_owned(),
            progress: self.clone(),
        }
    }

    pub fn received_from(&self, peer: &str) -> Received {
        let peers = self.peers();
        peers
            .get(peer)
            .map_or_else(Received::default, |peer| Received {
                bytes: peer.bytes.load(Ordering::Relaxed),
                waiting: peer.waiting > 0,
                payload: peer.payload,
            })
    }

    /// Change the entry of `peer`, and forget it once nothing refers to it. The
    /// map therefore stays as small as the number of connections and frames.
    fn release(&self, peer: &str, change: impl FnOnce(&mut Peer)) {
        let mut peers = self.peers();
        if let Some(entry) = peers.get_mut(peer) {
            change(entry);
            if entry.connections == 0 && entry.waiting == 0 {
                peers.remove(peer);
            }
        }
    }
}

/// One inbound connection of a peer.
pub(super) struct PeerConnection {
    bytes: Arc<AtomicU64>,
    peer: String,
    progress: PeerProgress,
}

impl PeerConnection {
    pub fn received(&self, bytes: usize) {
        self.bytes.fetch_add(bytes as u64, Ordering::Relaxed);
    }

    /// Count a complete frame with `payload` bytes of tensor data as waiting,
    /// until the result is dropped.
    pub fn frame(&self, payload: usize) -> WaitingFrame {
        let payload = payload as u64;
        if let Some(entry) = self.progress.peers().get_mut(&self.peer) {
            entry.waiting += 1;
            entry.payload += payload;
        }
        WaitingFrame {
            payload,
            peer: self.peer.clone(),
            progress: self.progress.clone(),
        }
    }
}

/// A complete frame on its way to `recv`. It can outlive its connection.
pub(super) struct WaitingFrame {
    payload: u64,
    peer: String,
    progress: PeerProgress,
}

impl Drop for WaitingFrame {
    fn drop(&mut self) {
        self.progress.release(&self.peer, |peer| {
            peer.waiting -= 1;
            peer.payload -= self.payload;
        });
    }
}

impl Drop for PeerConnection {
    fn drop(&mut self) {
        self.progress
            .release(&self.peer, |peer| peer.connections -= 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_peer_is_counted_while_it_has_a_connection_or_a_frame() {
        let progress = PeerProgress::default();
        let seen = |peer: &str| {
            let Received {
                bytes,
                waiting,
                payload,
            } = progress.received_from(peer);
            (bytes, waiting, payload)
        };
        assert_eq!(seen("a"), (0, false, 0));
        let first = progress.connect("a");
        let second = progress.connect("a");
        let other = progress.connect("b");
        first.received(3);
        second.received(4);
        other.received(10);
        assert_eq!(seen("a"), (7, false, 0));
        drop(first);
        let frames = [second.frame(0), second.frame(5)];
        assert_eq!(seen("a"), (7, true, 5));
        drop(second);
        let [one, two] = frames;
        drop(one);
        assert_eq!(seen("a"), (7, true, 5));
        drop(two);
        assert_eq!(seen("a"), (0, false, 0));
        assert_eq!(seen("b"), (10, false, 0));
        assert_eq!(progress.peers().len(), 1);
    }
}
