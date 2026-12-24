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

#[derive(Default)]
struct Peer {
    connections: usize,
    bytes: Arc<AtomicU64>,
}

/// The bytes received from every peer with an open inbound connection.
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

    /// The bytes received from `peer` on its open connections and on those that
    /// overlapped them, or 0 without one.
    pub fn received_from(&self, peer: &str) -> u64 {
        let peers = self.peers();
        peers
            .get(peer)
            .map_or(0, |peer| peer.bytes.load(Ordering::Relaxed))
    }
}

/// One inbound connection of a peer. A peer without any is forgotten, so the
/// map stays as small as the number of connections.
pub(super) struct PeerConnection {
    bytes: Arc<AtomicU64>,
    peer: String,
    progress: PeerProgress,
}

impl PeerConnection {
    pub fn received(&self, bytes: usize) {
        self.bytes.fetch_add(bytes as u64, Ordering::Relaxed);
    }
}

impl Drop for PeerConnection {
    fn drop(&mut self) {
        let mut peers = self.progress.peers();
        if let Some(peer) = peers.get_mut(&self.peer) {
            peer.connections -= 1;
            if peer.connections == 0 {
                peers.remove(&self.peer);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_peer_is_counted_while_it_has_a_connection() {
        let progress = PeerProgress::default();
        assert_eq!(progress.received_from("a"), 0);
        let first = progress.connect("a");
        let second = progress.connect("a");
        let other = progress.connect("b");
        first.received(3);
        second.received(4);
        other.received(10);
        assert_eq!(progress.received_from("a"), 7);
        drop(first);
        assert_eq!(progress.received_from("a"), 7);
        drop(second);
        assert_eq!(progress.received_from("a"), 0);
        assert_eq!(progress.peers().len(), 1);
    }
}
