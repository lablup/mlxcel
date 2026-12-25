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

//! The received frames of a node, on their way to `recv` (#4429).
//!
//! All connections of a node share one queue, bounded in messages and in bytes,
//! so a slow `recv` holds back the peers instead of collecting their frames. The
//! sources ([`source_key`]) take turns: `recv` gets one frame of each source that
//! has any, however many another source has sent. One source can hold at most
//! [`source_share`] of the queue, so there is room left for the others.
//!
//! A frame without room stays with its connection, which reads nothing more until
//! the frame is queued or received. Such a frame has its turn all the same: it does
//! not need the queue to be received, so no frame of another source can hold it up
//! by taking the room. Frames of one source leave in the order they came here.
//!
//! The connections decode their frames before they come here, so a call of `recv`
//! only takes one, whatever its size: the role loops call it between the steps of
//! their active streams.
//!
//! Memory: the queued frames stay inside the byte limit, and each connection holds
//! at most one more frame.

use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::{Mutex, MutexGuard, PoisonError};

use tokio::sync::{Notify, oneshot};

use super::peer_progress::WaitingFrame;
use super::pending_handshakes::{source_key, source_share};
use super::transport::TransportMessage;

/// The most messages that wait in the queue.
const MAX_MESSAGES: usize = 256;
/// The queue may hold this many times the largest frame (#4304). A source can then
/// have one such frame in the queue and still leave room for others.
const MAX_FRAMES: usize = 2;

/// An amount of queue space.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Space {
    messages: usize,
    bytes: usize,
}

impl Space {
    fn add(&mut self, bytes: usize) {
        self.messages += 1;
        self.bytes += bytes;
    }

    fn remove(&mut self, bytes: usize) {
        self.messages -= 1;
        self.bytes -= bytes;
    }

    /// Whether a frame of `bytes` bytes stays inside `limit`.
    fn has_room(self, bytes: usize, limit: Self) -> bool {
        self.messages < limit.messages
            && self.bytes <= limit.bytes
            && bytes <= limit.bytes - self.bytes
    }
}

/// Lets a connection go on when it is dropped, best without a lock.
type Release = oneshot::Sender<()>;

/// A frame that has no room yet.
struct Waiting<T> {
    bytes: usize,
    frame: T,
    connection: Release,
}

struct Source<T> {
    /// What the queued frames take from the limits.
    held: Space,
    queued: VecDeque<(usize, T)>,
    /// All of them came after the queued ones. At most one per connection.
    waiting: VecDeque<Waiting<T>>,
}

/// The state of the queue. A source is in `sources` and, once, in `turns` while it
/// has a frame.
struct Turns<T> {
    limit: Space,
    share: Space,
    held: Space,
    sources: HashMap<IpAddr, Source<T>>,
    turns: VecDeque<IpAddr>,
    /// The frames without room, of all sources.
    waiting: usize,
    closed: bool,
}

impl<T> Turns<T> {
    fn new(limit: Space) -> Self {
        Self {
            limit,
            share: Space {
                messages: source_share(limit.messages),
                bytes: source_share(limit.bytes),
            },
            held: Space::default(),
            sources: HashMap::new(),
            turns: VecDeque::new(),
            waiting: 0,
            closed: false,
        }
    }

    /// Queue a frame. If there is no room, or an earlier frame of the source waits
    /// for some, it waits too, and its connection until the result ends.
    fn add(&mut self, source: IpAddr, bytes: usize, frame: T) -> Option<oneshot::Receiver<()>> {
        let turns = &mut self.turns;
        let entry = self.sources.entry(source).or_insert_with(|| {
            turns.push_back(source);
            Source {
                held: Space::default(),
                queued: VecDeque::new(),
                waiting: VecDeque::new(),
            }
        });
        if entry.waiting.is_empty()
            && entry.held.has_room(bytes, self.share)
            && self.held.has_room(bytes, self.limit)
        {
            entry.held.add(bytes);
            self.held.add(bytes);
            entry.queued.push_back((bytes, frame));
            return None;
        }
        let (connection, released) = oneshot::channel();
        entry.waiting.push_back(Waiting {
            bytes,
            frame,
            connection,
        });
        self.waiting += 1;
        Some(released)
    }

    /// The next frame of the source whose turn it is, and the connections that may
    /// go on now.
    fn next(&mut self) -> Option<(T, Vec<Release>)> {
        let source = self.turns.pop_front()?;
        let entry = self.sources.get_mut(&source)?;
        let mut released = Vec::new();
        let queued = entry.queued.pop_front();
        let was_queued = queued.is_some();
        let frame = if let Some((bytes, frame)) = queued {
            entry.held.remove(bytes);
            self.held.remove(bytes);
            frame
        } else {
            let first = entry.waiting.pop_front()?;
            self.waiting -= 1;
            released.push(first.connection);
            first.frame
        };
        if entry.queued.is_empty() && entry.waiting.is_empty() {
            self.sources.remove(&source);
        } else {
            self.turns.push_back(source);
        }
        if self.waiting == 0 {
            return Some((frame, released));
        }
        if was_queued {
            // Its room goes to the first that can use it, in the order of turns.
            for turn in 0..self.turns.len() {
                self.queue_waiting(self.turns[turn], &mut released);
            }
        } else {
            // No room came free, but smaller frames may have waited behind this one.
            self.queue_waiting(source, &mut released);
        }
        Some((frame, released))
    }

    /// Queue the waiting frames of `source`, up to the first without room.
    fn queue_waiting(&mut self, source: IpAddr, released: &mut Vec<Release>) {
        let Some(entry) = self.sources.get_mut(&source) else {
            return;
        };
        while let Some(first) = entry.waiting.front()
            && entry.held.has_room(first.bytes, self.share)
            && self.held.has_room(first.bytes, self.limit)
            && let Some(first) = entry.waiting.pop_front()
        {
            entry.held.add(first.bytes);
            self.held.add(first.bytes);
            self.waiting -= 1;
            entry.queued.push_back((first.bytes, first.frame));
            released.push(first.connection);
        }
    }

    /// Give up every frame, and take no more. The connections go on when the
    /// result is dropped, best without a lock: it can be large.
    #[must_use]
    fn close(&mut self) -> HashMap<IpAddr, Source<T>> {
        self.closed = true;
        self.held = Space::default();
        self.waiting = 0;
        self.turns.clear();
        std::mem::take(&mut self.sources)
    }

    #[cfg(test)]
    fn is_clear(&self) -> bool {
        self.held == Space::default()
            && self.waiting == 0
            && self.sources.is_empty()
            && self.turns.is_empty()
    }
}

struct Frame {
    from: String,
    message: TransportMessage,
    /// The frame counts as waiting until `recv` returns it.
    _waiting: WaitingFrame,
}

/// See the module text.
///
/// Used by: `tcp_transport`.
pub(super) struct InboundQueue {
    turns: Mutex<Turns<Frame>>,
    /// A frame came, or the queue closed.
    changed: Notify,
    /// Held by the one `recv` that waits for `changed`.
    receiving: tokio::sync::Mutex<()>,
}

impl InboundQueue {
    pub fn new(max_frame_size: usize) -> Self {
        Self {
            turns: Mutex::new(Turns::new(Space {
                messages: MAX_MESSAGES,
                bytes: max_frame_size.saturating_mul(MAX_FRAMES),
            })),
            changed: Notify::new(),
            receiving: tokio::sync::Mutex::new(()),
        }
    }

    fn turns(&self) -> MutexGuard<'_, Turns<Frame>> {
        self.turns.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Hand over a message from a connection of `address`, and wait until the
    /// connection may read the next frame. `bytes` is the size of the buffer that
    /// the message keeps. False means that the queue is closed.
    pub async fn push(
        &self,
        address: IpAddr,
        from: &str,
        message: TransportMessage,
        bytes: usize,
        waiting: WaitingFrame,
    ) -> bool {
        let frame = Frame {
            from: from.to_owned(),
            message,
            _waiting: waiting,
        };
        let released = {
            let mut turns = self.turns();
            if turns.closed {
                return false;
            }
            turns.add(source_key(address), bytes, frame)
        };
        self.changed.notify_one();
        let Some(released) = released else {
            return true;
        };
        // Ends when the sender is dropped, which is all that happens to it.
        let _ = released.await;
        !self.turns().closed
    }

    /// The next message with its sender, or `None` once the queue is closed. A
    /// cancelled call takes nothing: there is no await after the frame has left.
    pub async fn recv(&self) -> Option<(String, TransportMessage)> {
        let _receiving = self.receiving.lock().await;
        loop {
            let next = {
                let mut turns = self.turns();
                if turns.closed {
                    return None;
                }
                turns.next()
            };
            if let Some((frame, released)) = next {
                drop(released);
                return Some((frame.from, frame.message));
            }
            self.changed.notified().await;
        }
    }

    /// Drop every frame, and end every call of `push` and `recv`.
    pub fn close(&self) {
        let frames = self.turns().close();
        self.changed.notify_one();
        drop(frames);
    }

    /// Queued frames, and frames that wait for room.
    #[cfg(test)]
    pub fn len(&self) -> (usize, usize) {
        let turns = self.turns();
        (turns.held.messages, turns.waiting)
    }

    /// Whether nothing is left of any source.
    #[cfg(test)]
    pub fn is_clear(&self) -> bool {
        self.turns().is_clear()
    }
}

#[cfg(test)]
#[path = "inbound_queue_tests.rs"]
mod tests;
