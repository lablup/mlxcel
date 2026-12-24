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
//! Memory: the queued frames, those being decoded for it included, stay inside the
//! byte limit, and each connection holds at most one more frame.

use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use bytes::BytesMut;
use tokio::sync::{Notify, oneshot};

use super::peer_progress::WaitingFrame;
use super::pending_handshakes::{source_key, source_share};
use super::tcp_frame::deserialize_message;
use super::transport::{MessageKind, TransportMessage};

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
    fn message(bytes: usize) -> Self {
        Self { messages: 1, bytes }
    }

    fn plus(self, other: Self) -> Self {
        Self {
            messages: self.messages + other.messages,
            bytes: self.bytes + other.bytes,
        }
    }

    fn minus(self, other: Self) -> Self {
        Self {
            messages: self.messages - other.messages,
            bytes: self.bytes - other.bytes,
        }
    }

    fn fits(self, limit: Self) -> bool {
        self.messages <= limit.messages && self.bytes <= limit.bytes
    }
}

/// A frame that has no room yet.
struct Waiting<T> {
    bytes: usize,
    frame: T,
    /// Dropped once the connection may go on.
    connection: oneshot::Sender<()>,
}

struct Source<T> {
    /// What this source takes from the limits: its queued frames, and those on
    /// their way into the queue or out of it.
    held: Space,
    queued: VecDeque<(usize, T)>,
    /// All of them came after the queued ones. At most one per connection.
    waiting: VecDeque<Waiting<T>>,
}

/// A frame that left the queue.
struct Next<T> {
    source: IpAddr,
    frame: T,
    from: Left,
}

enum Left {
    /// Its bytes count until [`Turns::release`].
    Queue(usize),
    /// It never had room. Its connection goes on when this is dropped.
    Connection(oneshot::Sender<()>),
}

/// The state of the queue. A source is in `sources` while it has a frame or holds
/// space, and in `turns`, once, while it has a frame.
struct Turns<T> {
    limit: Space,
    share: Space,
    held: Space,
    sources: HashMap<IpAddr, Source<T>>,
    turns: VecDeque<IpAddr>,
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
            closed: false,
        }
    }

    fn source(&mut self, source: IpAddr) -> &mut Source<T> {
        self.sources.entry(source).or_insert_with(|| Source {
            held: Space::default(),
            queued: VecDeque::new(),
            waiting: VecDeque::new(),
        })
    }

    fn has_room(&self, held: Space, bytes: usize) -> bool {
        let new = Space::message(bytes);
        held.plus(new).fits(self.share) && self.held.plus(new).fits(self.limit)
    }

    /// Take room for a frame, unless there is none or an earlier frame of the same
    /// source waits for it. Follow up with [`Self::push`] or [`Self::release`].
    fn reserve(&mut self, source: IpAddr, bytes: usize) -> bool {
        let (held, behind) = self
            .sources
            .get(&source)
            .map_or((Space::default(), false), |s| {
                (s.held, !s.waiting.is_empty())
            });
        if behind || !self.has_room(held, bytes) {
            return false;
        }
        let new = Space::message(bytes);
        self.source(source).held = held.plus(new);
        self.held = self.held.plus(new);
        true
    }

    /// Queue a frame that has its room.
    fn push(&mut self, source: IpAddr, bytes: usize, frame: T) {
        if self.closed {
            return;
        }
        self.enter(source);
        self.source(source).queued.push_back((bytes, frame));
    }

    /// Add a frame that has no room. The result ends when its connection may go on.
    fn wait(&mut self, source: IpAddr, bytes: usize, frame: T) -> oneshot::Receiver<()> {
        let (connection, released) = oneshot::channel();
        self.enter(source);
        self.source(source).waiting.push_back(Waiting {
            bytes,
            frame,
            connection,
        });
        released
    }

    /// A source that gets its first frame takes the last turn.
    fn enter(&mut self, source: IpAddr) {
        let entry = self.source(source);
        if entry.queued.is_empty() && entry.waiting.is_empty() {
            self.turns.push_back(source);
        }
    }

    /// The next frame of the source whose turn it is.
    fn next(&mut self) -> Option<Next<T>> {
        let source = self.turns.pop_front()?;
        let entry = self.source(source);
        let (frame, from) = if let Some((bytes, frame)) = entry.queued.pop_front() {
            (frame, Left::Queue(bytes))
        } else {
            let waiting = entry.waiting.pop_front()?;
            (waiting.frame, Left::Connection(waiting.connection))
        };
        if !(entry.queued.is_empty() && entry.waiting.is_empty()) {
            self.turns.push_back(source);
        } else if entry.held == Space::default() {
            self.sources.remove(&source);
        }
        Some(Next {
            source,
            frame,
            from,
        })
    }

    /// Give back the room of one frame, and hand it to those that wait. Their
    /// connections go on when the result is dropped, best without a lock.
    fn release(&mut self, source: IpAddr, bytes: usize) -> Vec<oneshot::Sender<()>> {
        let mut released = Vec::new();
        if self.closed {
            return released;
        }
        let old = Space::message(bytes);
        self.held = self.held.minus(old);
        let entry = self.source(source);
        entry.held = entry.held.minus(old);
        if entry.held == Space::default() && entry.queued.is_empty() && entry.waiting.is_empty() {
            self.sources.remove(&source);
        }
        for source in std::mem::take(&mut self.turns) {
            self.queue_waiting(source, &mut released);
            self.turns.push_back(source);
        }
        released
    }

    fn queue_waiting(&mut self, source: IpAddr, released: &mut Vec<oneshot::Sender<()>>) {
        while let Some(entry) = self.sources.get(&source)
            && let Some(first) = entry.waiting.front()
            && self.has_room(entry.held, first.bytes)
        {
            let entry = self.source(source);
            let Some(waiting) = entry.waiting.pop_front() else {
                return;
            };
            let Waiting {
                bytes,
                frame,
                connection,
            } = waiting;
            released.push(connection);
            entry.queued.push_back((bytes, frame));
            entry.held = entry.held.plus(Space::message(bytes));
            self.held = self.held.plus(Space::message(bytes));
        }
    }

    /// Drop every frame, which lets all connections go on, and take no more.
    fn close(&mut self) {
        self.closed = true;
        self.held = Space::default();
        self.sources.clear();
        self.turns.clear();
    }
}

struct Frame {
    from: String,
    body: Body,
    /// The frame counts as waiting until `recv` returns it.
    _waiting: WaitingFrame,
}

enum Body {
    Message(TransportMessage),
    /// As it arrived. A decoded copy beside it would need room of its own.
    Payload(MessageKind, BytesMut),
}

/// The room of a frame while it is decoded.
struct Room<'a> {
    queue: &'a InboundQueue,
    source: IpAddr,
    bytes: usize,
}

impl Room<'_> {
    /// Queue `frame` in this room.
    fn fill(self, frame: Frame) {
        self.queue.turns().push(self.source, self.bytes, frame);
        std::mem::forget(self);
    }
}

impl Drop for Room<'_> {
    fn drop(&mut self) {
        let released = self.queue.turns().release(self.source, self.bytes);
        drop(released);
    }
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
    /// Set before the waits end. Spares each message a lock.
    closed: AtomicBool,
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
            closed: AtomicBool::new(false),
        }
    }

    fn turns(&self) -> MutexGuard<'_, Turns<Frame>> {
        self.turns.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Hand over a frame from a connection of `address`, and wait until the
    /// connection may read the next one. False means that the queue is closed. A
    /// frame whose payload is malformed is dropped.
    pub async fn push(
        &self,
        address: IpAddr,
        from: &str,
        frame: (MessageKind, BytesMut),
        waiting: WaitingFrame,
    ) -> bool {
        if let Some(released) = self.accept(source_key(address), from, frame, waiting) {
            // Ends when the sender is dropped, which is all that happens to it.
            let _ = released.await;
        }
        !self.closed.load(Ordering::Relaxed)
    }

    /// Queue a frame, or let it wait for room until the result ends.
    fn accept(
        &self,
        source: IpAddr,
        from: &str,
        (kind, payload): (MessageKind, BytesMut),
        waiting: WaitingFrame,
    ) -> Option<oneshot::Receiver<()>> {
        let bytes = payload.len();
        let frame = |body| Frame {
            from: from.to_owned(),
            body,
            _waiting: waiting,
        };
        let mut turns = self.turns();
        if turns.closed {
            return None;
        }
        if !turns.reserve(source, bytes) {
            let released = turns.wait(source, bytes, frame(Body::Payload(kind, payload)));
            drop(turns);
            self.changed.notify_one();
            return Some(released);
        }
        drop(turns);
        let queue = self;
        let room = Room {
            queue,
            source,
            bytes,
        };
        if let Ok(message) = deserialize_message(kind, &payload) {
            drop(payload);
            room.fill(frame(Body::Message(message)));
            self.changed.notify_one();
        }
        None
    }

    /// The next message with its sender, or `None` once the queue is closed. A
    /// cancelled call takes nothing: there is no await after the frame has left.
    pub async fn recv(&self) -> Option<(String, TransportMessage)> {
        let _receiving = self.receiving.lock().await;
        loop {
            let mut _released = Vec::new();
            let next = {
                let mut turns = self.turns();
                if turns.closed {
                    return None;
                }
                let next = turns.next();
                // A decoded message leaves with its caller.
                if let Some(next) = &next
                    && let (Body::Message(_), Left::Queue(bytes)) = (&next.frame.body, &next.from)
                {
                    _released = turns.release(next.source, *bytes);
                }
                next
            };
            let Some(Next {
                source,
                frame,
                from,
            }) = next
            else {
                self.changed.notified().await;
                continue;
            };
            let (kind, payload) = match frame.body {
                Body::Message(message) => return Some((frame.from, message)),
                Body::Payload(kind, payload) => (kind, payload),
            };
            // Both are held until the frame is decoded, so that nothing takes its
            // place in memory before.
            let queue = self;
            let (_room, _connection) = match from {
                Left::Queue(bytes) => {
                    let room = Room {
                        queue,
                        source,
                        bytes,
                    };
                    (Some(room), None)
                }
                Left::Connection(connection) => (None, Some(connection)),
            };
            let message = deserialize_message(kind, &payload);
            drop(payload);
            if let Ok(message) = message {
                return Some((frame.from, message));
            }
        }
    }

    /// Drop every frame, and end every call of `push` and `recv`.
    pub fn close(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.turns().close();
        self.changed.notify_one();
    }

    /// Queued messages, and frames that wait for room.
    #[cfg(test)]
    pub fn len(&self) -> (usize, usize) {
        let turns = self.turns();
        let waiting = turns.sources.values().map(|s| s.waiting.len()).sum();
        (turns.held.messages, waiting)
    }

    /// Whether nothing is left of any source.
    #[cfg(test)]
    pub fn is_clear(&self) -> bool {
        let turns = self.turns();
        turns.held == Space::default() && turns.sources.is_empty() && turns.turns.is_empty()
    }
}

#[cfg(test)]
#[path = "inbound_queue_tests.rs"]
mod tests;
