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

use std::time::Duration;

use bytes::Bytes;

use super::super::peer_progress::PeerProgress;
use super::super::tcp_frame::serialize_message;
use super::*;

fn source(n: u8) -> IpAddr {
    IpAddr::from([10, 0, 0, n])
}

const LIMIT: Space = Space {
    messages: 8,
    bytes: 200,
};

/// What a connection task does with its frame. The receiver is there while the
/// frame waits.
fn arrive(
    turns: &mut Turns<u32>,
    from: IpAddr,
    bytes: usize,
    id: u32,
) -> Option<oneshot::Receiver<()>> {
    if turns.reserve(from, bytes) {
        turns.push(from, bytes, id);
        return None;
    }
    Some(turns.wait(from, bytes, id))
}

/// What `recv` does.
fn take(turns: &mut Turns<u32>) -> Option<u32> {
    let next = turns.next()?;
    if let Left::Queue(bytes) = next.from {
        turns.release(next.source, bytes);
    }
    Some(next.frame)
}

fn waits(released: &mut oneshot::Receiver<()>) -> bool {
    released.try_recv() == Err(oneshot::error::TryRecvError::Empty)
}

fn assert_clear<T>(turns: &Turns<T>) {
    assert_eq!(turns.held, Space::default());
    assert!(turns.sources.is_empty() && turns.turns.is_empty());
}

/// Each source with a frame gets one through per round.
#[test]
fn sources_take_turns() {
    let mut turns = Turns::new(LIMIT);
    let mut flood: Vec<_> = (0..20)
        .filter_map(|id| arrive(&mut turns, source(1), 1, id))
        .collect();
    assert_eq!(flood.len(), 20 - 6);
    arrive(&mut turns, source(2), 1, 100);
    arrive(&mut turns, source(3), 1, 200);
    arrive(&mut turns, source(2), 1, 101);
    let order: Vec<_> = std::iter::from_fn(|| take(&mut turns)).collect();
    assert_eq!(order[..7], [0, 100, 200, 1, 101, 2, 3]);
    assert_eq!(order[7..], (4..20).collect::<Vec<_>>());
    assert!(flood.iter_mut().all(|released| !waits(released)));
    assert_clear(&turns);
}

/// A source that comes back after each frame does not overtake the others.
#[test]
fn a_returning_source_takes_the_last_turn() {
    let mut turns = Turns::new(LIMIT);
    for n in 1..=3 {
        arrive(&mut turns, source(n), 1, n.into());
    }
    let mut order = Vec::new();
    for _ in 0..6 {
        let id = take(&mut turns).unwrap();
        order.push(id);
        arrive(&mut turns, source(id as u8), 1, id);
    }
    assert_eq!(order, [1, 2, 3, 1, 2, 3]);
}

/// One source gets three quarters of the messages and of the bytes, and the rest
/// is there for another at once.
#[test]
fn one_source_leaves_room_for_another() {
    for (bytes, fit) in [(1, 6), (50, 3), (100, 1)] {
        let mut turns = Turns::new(LIMIT);
        let mut late: Vec<_> = (0..10)
            .filter_map(|id| arrive(&mut turns, source(1), bytes, id))
            .collect();
        assert_eq!(turns.held.messages, fit);
        assert!(late.iter_mut().all(waits));
        assert!(arrive(&mut turns, source(2), 50, 100).is_none());
        // Room that comes free goes to the one that waited longest.
        assert_eq!(take(&mut turns), Some(0));
        assert_eq!(
            late.iter_mut()
                .filter_map(|w| (!waits(w)).then_some(()))
                .count(),
            1
        );
        assert!(!waits(&mut late[0]));
        assert_eq!(turns.sources[&source(1)].held.messages, fit);
    }
}

/// A frame as large as allowed is received in its turn, though others hold too
/// much for it to ever fit. Meanwhile it lets no later frame of its own source
/// pass, and holds up no other source.
#[test]
fn a_large_frame_needs_no_room_to_be_received() {
    let mut turns = Turns::new(LIMIT);
    for id in 0..3 {
        arrive(&mut turns, source(1), 50, id);
    }
    let mut large = arrive(&mut turns, source(2), 100, 100).unwrap();
    let mut behind = arrive(&mut turns, source(2), 1, 101).unwrap();
    assert!(arrive(&mut turns, source(3), 1, 200).is_none());
    assert_eq!(take(&mut turns), Some(0));
    // Keep the first source at its share.
    arrive(&mut turns, source(1), 50, 3);
    assert!(waits(&mut large) && waits(&mut behind));

    let next = turns.next().unwrap();
    assert_eq!((next.source, next.frame), (source(2), 100));
    // The connection reads on once the frame is out of its hands.
    assert!(waits(&mut large));
    assert!(matches!(next.from, Left::Connection(_)));
    drop(next.from);
    assert!(!waits(&mut large));

    let rest: Vec<_> = std::iter::from_fn(|| take(&mut turns)).collect();
    assert_eq!(rest, [200, 1, 101, 2, 3]);
    assert_clear(&turns);
}

/// A frame that is decoded for the queue, or was taken from it and is not decoded
/// yet, still has its room, and the source is kept until that is returned.
#[test]
fn room_counts_until_it_is_released() {
    let mut turns = Turns::new(LIMIT);
    assert!(turns.reserve(source(1), 100));
    assert!(!turns.reserve(source(1), 100));
    assert!(turns.next().is_none());
    turns.push(source(1), 100, 1);
    assert!(turns.next().is_some());
    assert!(!turns.reserve(source(1), 100));
    turns.release(source(1), 100);
    assert_clear(&turns);
}

/// Closing releases every connection, and nothing that was under way comes back.
#[test]
fn a_closed_queue_keeps_nothing() {
    let mut turns = Turns::new(LIMIT);
    assert!(turns.reserve(source(1), 100));
    let mut waiting = arrive(&mut turns, source(1), 100, 1).unwrap();
    arrive(&mut turns, source(2), 1, 2);
    turns.close();
    assert!(!waits(&mut waiting));
    turns.push(source(1), 100, 3);
    turns.release(source(2), 1);
    assert_clear(&turns);
}

const MAX_FRAME: usize = 1000;

fn message(id: usize, bytes: usize) -> TransportMessage {
    TransportMessage::Control {
        operation: id.to_string(),
        payload: Bytes::from(vec![0; bytes]),
    }
}

/// `push` as a connection task calls it.
async fn push(
    queue: &InboundQueue,
    progress: &PeerProgress,
    n: u8,
    id: usize,
    bytes: usize,
) -> bool {
    let peer = source(n).to_string();
    let (kind, payload) = serialize_message(&message(id, bytes));
    let waiting = progress.connect(&peer).frame(0);
    let frame = (kind, BytesMut::from(&payload[..]));
    queue.push(source(n), &peer, frame, waiting).await
}

async fn received(queue: &InboundQueue) -> usize {
    let next = tokio::time::timeout(Duration::from_secs(20), queue.recv());
    match next.await.expect("nothing to receive") {
        Some((_, TransportMessage::Control { operation, .. })) => operation.parse().unwrap(),
        other => panic!("{other:?}"),
    }
}

/// Cancelled calls of `recv` lose no frame and no turn, and several at once share
/// the frames.
#[tokio::test]
async fn a_cancelled_receive_loses_nothing() {
    let queue = InboundQueue::new(MAX_FRAME);
    let progress = PeerProgress::default();
    for id in 0..50 {
        for quiet in 0..2 {
            let wait = tokio::time::timeout(Duration::from_millis(quiet), queue.recv());
            assert!(wait.await.is_err());
        }
        assert!(push(&queue, &progress, 1, 2 * id, 1).await);
        assert!(push(&queue, &progress, 2, 2 * id + 1, 1).await);
        let (one, two) = tokio::join!(received(&queue), received(&queue));
        assert_eq!((one, two), (2 * id, 2 * id + 1));
        assert!(queue.is_clear());
    }
}

/// A frame counts as waiting from its arrival to its receipt, also while it has no
/// room, and also when its connection task is gone.
#[tokio::test]
async fn a_frame_without_room_counts_and_survives_its_connection() {
    let queue = InboundQueue::new(MAX_FRAME);
    let progress = PeerProgress::default();
    let peer = source(1).to_string();
    assert!(push(&queue, &progress, 1, 0, MAX_FRAME - 5).await);
    let second = push(&queue, &progress, 1, 1, MAX_FRAME - 5);
    let second = tokio::time::timeout(Duration::from_millis(20), second);
    assert!(second.await.is_err());
    assert_eq!(queue.len(), (1, 1));
    assert_eq!(received(&queue).await, 0);
    assert!(progress.received_from(&peer).waiting);
    assert_eq!(received(&queue).await, 1);
    assert!(!progress.received_from(&peer).waiting);
    assert!(queue.is_clear());
}

/// A malformed payload costs its connection nothing and is never received, with
/// room and without.
#[tokio::test]
async fn malformed_frames_are_skipped() {
    let queue = InboundQueue::new(MAX_FRAME);
    let progress = PeerProgress::default();
    let malformed = |bytes: usize| {
        let waiting = progress.connect("x").frame(0);
        let frame = (MessageKind::Control, BytesMut::from(&vec![0xff; bytes][..]));
        queue.push(source(1), "x", frame, waiting)
    };
    assert!(malformed(MAX_FRAME).await);
    assert!(queue.is_clear());
    assert!(push(&queue, &progress, 1, 0, MAX_FRAME - 5).await);
    let receive = async {
        assert_eq!(received(&queue).await, 0);
        assert_eq!(received(&queue).await, 1);
    };
    let (skipped, (), last) = tokio::join!(malformed(MAX_FRAME), receive, async {
        push(&queue, &progress, 1, 1, MAX_FRAME - 5).await
    });
    assert!(skipped && last);
    assert!(queue.is_clear());
}

/// Closing ends every call, and the frames no longer count as waiting.
#[tokio::test]
async fn closing_ends_every_wait() {
    let queue = InboundQueue::new(MAX_FRAME);
    let progress = PeerProgress::default();
    let (one, two, ()) = tokio::join!(queue.recv(), queue.recv(), async {
        tokio::task::yield_now().await;
        queue.close();
    });
    assert!(one.is_none() && two.is_none());

    let queue = InboundQueue::new(MAX_FRAME);
    assert!(push(&queue, &progress, 1, 0, MAX_FRAME - 5).await);
    let (went_on, ()) = tokio::join!(push(&queue, &progress, 1, 1, MAX_FRAME - 5), async {
        tokio::task::yield_now().await;
        assert_eq!(queue.len(), (1, 1));
        queue.close();
    });
    assert!(!went_on && queue.is_clear());
    assert!(!progress.received_from(&source(1).to_string()).waiting);
    assert!(!push(&queue, &progress, 1, 2, 1).await);
}
