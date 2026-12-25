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

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;

use super::super::peer_progress::PeerProgress;
use super::*;

/// Every wait ends after this at the latest, so that a lost wakeup fails a test
/// instead of hanging it.
const LIMIT_OF_WAITS: Duration = Duration::from_secs(20);

async fn soon<T>(what: &str, wait: impl Future<Output = T>) -> T {
    let ended = tokio::time::timeout(LIMIT_OF_WAITS, wait).await;
    ended.unwrap_or_else(|_| panic!("{what} never ended"))
}

fn source(n: u8) -> IpAddr {
    IpAddr::from([10, 0, 0, n])
}

const LIMIT: Space = Space {
    messages: 8,
    bytes: 200,
};

fn take(turns: &mut Turns<u32>) -> Option<u32> {
    turns.next().map(|(frame, _)| frame)
}

fn waits(released: &mut oneshot::Receiver<()>) -> bool {
    released.try_recv() == Err(oneshot::error::TryRecvError::Empty)
}

/// Each source with a frame gets one through per round.
#[test]
fn sources_take_turns() {
    let mut turns = Turns::new(LIMIT);
    let mut flood: Vec<_> = (0..20)
        .filter_map(|id| turns.add(source(1), 1, id))
        .collect();
    assert_eq!(flood.len(), 20 - 6);
    let _others = [(2, 100), (3, 200), (2, 101)].map(|(n, id)| turns.add(source(n), 1, id));
    let order: Vec<_> = std::iter::from_fn(|| take(&mut turns)).collect();
    assert_eq!(order[..7], [0, 100, 200, 1, 101, 2, 3]);
    assert_eq!(order[7..], (4..20).collect::<Vec<_>>());
    assert!(flood.iter_mut().all(|released| !waits(released)));
    assert!(turns.is_clear());
}

/// A source that comes back after each frame does not overtake the others.
#[test]
fn a_returning_source_takes_the_last_turn() {
    let mut turns = Turns::new(LIMIT);
    for n in 1..=3 {
        assert!(turns.add(source(n), 1, n.into()).is_none());
    }
    let mut order = Vec::new();
    for _ in 0..6 {
        let id = take(&mut turns).unwrap();
        order.push(id);
        assert!(turns.add(source(id as u8), 1, id).is_none());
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
            .filter_map(|id| turns.add(source(1), bytes, id))
            .collect();
        assert_eq!(turns.held.messages, fit);
        assert!(late.iter_mut().all(waits));
        assert!(turns.add(source(2), 50, 100).is_none());
        // Room that comes free goes to the one that waited longest, whose
        // connection goes on once the result is dropped.
        let (first, released) = turns.next().unwrap();
        assert_eq!((first, released.len()), (0, 1));
        assert!(late.iter_mut().all(waits));
        drop(released);
        assert!(!waits(&mut late[0]) && late[1..].iter_mut().all(waits));
        assert_eq!(turns.sources[&source(1)].held.messages, fit);
    }
}

/// A frame as large as allowed is received in its turn, though others hold too
/// much for it to ever fit. Meanwhile it lets no later frame of its own source
/// pass, and holds up no other source. Those behind it that fit are queued as soon
/// as it is gone.
#[test]
fn a_large_frame_needs_no_room_to_be_received() {
    let mut turns = Turns::new(LIMIT);
    for id in 0..3 {
        assert!(turns.add(source(1), 50, id).is_none());
    }
    let mut large = turns.add(source(2), 100, 100).unwrap();
    let mut behind = turns.add(source(2), 1, 101).unwrap();
    assert!(turns.add(source(3), 1, 200).is_none());
    assert_eq!(take(&mut turns), Some(0));
    // Keep the first source at its share.
    assert!(turns.add(source(1), 50, 3).is_none());
    assert!(waits(&mut large) && waits(&mut behind));

    assert_eq!(take(&mut turns), Some(100));
    assert!(!waits(&mut large) && !waits(&mut behind));
    assert_eq!((turns.waiting, turns.held.messages), (0, 5));

    let rest: Vec<_> = std::iter::from_fn(|| take(&mut turns)).collect();
    assert_eq!(rest, [200, 1, 101, 2, 3]);
    assert!(turns.is_clear());
}

/// Closing releases every connection and drops every frame.
#[test]
fn a_closed_queue_keeps_nothing() {
    let mut turns = Turns::new(LIMIT);
    assert!(turns.add(source(1), 100, 0).is_none());
    let mut waiting = turns.add(source(1), 100, 1).unwrap();
    assert!(turns.add(source(2), 1, 2).is_none());
    drop(turns.close());
    assert!(!waits(&mut waiting));
    assert!(turns.is_clear());
}

const MAX_FRAME: usize = 1000;

fn message(id: impl ToString) -> TransportMessage {
    TransportMessage::Control {
        operation: id.to_string(),
        payload: Bytes::new(),
    }
}

fn id<T: std::str::FromStr<Err: std::fmt::Debug>>(message: TransportMessage) -> T {
    match message {
        TransportMessage::Control { operation, .. } => operation.parse().unwrap(),
        other => panic!("{other:?}"),
    }
}

/// `push` as the task of the only connection of source `n` calls it.
async fn push(
    queue: &InboundQueue,
    progress: &PeerProgress,
    n: u8,
    id: usize,
    bytes: usize,
) -> bool {
    let peer = source(n).to_string();
    let waiting = progress.connect(&peer).frame(0);
    queue
        .push(source(n), &peer, message(id), bytes, waiting)
        .await
}

async fn received(queue: &InboundQueue) -> usize {
    let next = soon("recv", queue.recv()).await;
    id(next.expect("the queue closed").1)
}

/// The queue counts a source like the connection limits do: an IPv6 host has a
/// whole /64, and an IPv4 address can arrive mapped to IPv6.
#[tokio::test]
async fn addresses_of_one_source_share_its_turns() {
    let queue = InboundQueue::new(MAX_FRAME);
    let progress = PeerProgress::default();
    for (order, address) in [
        "2001:db8::1",
        "2001:db8::2:1",
        "::ffff:10.0.0.1",
        "10.0.0.1",
        "2001:db8:0:1::1",
    ]
    .iter()
    .enumerate()
    {
        let waiting = progress.connect(address).frame(0);
        let push = queue.push(
            address.parse().unwrap(),
            address,
            message(order),
            1,
            waiting,
        );
        assert!(soon("push", push).await);
    }
    let mut order = Vec::new();
    for _ in 0..5 {
        order.push(received(&queue).await);
    }
    assert_eq!(order, [0, 2, 4, 1, 3]);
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
        assert!(soon("push", push(&queue, &progress, 1, 2 * id, 1)).await);
        assert!(soon("push", push(&queue, &progress, 2, 2 * id + 1, 1)).await);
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
    assert!(soon("push", push(&queue, &progress, 1, 0, MAX_FRAME)).await);
    let second = push(&queue, &progress, 1, 1, MAX_FRAME);
    let second = tokio::time::timeout(Duration::from_millis(20), second);
    assert!(second.await.is_err());
    assert_eq!(queue.len(), (1, 1));
    assert_eq!(received(&queue).await, 0);
    assert!(progress.received_from(&peer).waiting);
    assert_eq!(received(&queue).await, 1);
    assert!(!progress.received_from(&peer).waiting);
    assert!(queue.is_clear());
}

/// A connection without room does not go on before its frame is queued, or received
/// if it never fits.
#[tokio::test]
async fn a_push_without_room_waits() {
    for (bytes, first) in [(MAX_FRAME, Some(0)), (3 * MAX_FRAME, None)] {
        let queue = InboundQueue::new(MAX_FRAME);
        let progress = PeerProgress::default();
        if let Some(id) = first {
            assert!(soon("push", push(&queue, &progress, 1, id, MAX_FRAME)).await);
        }
        let mut second = std::pin::pin!(push(&queue, &progress, 1, 1, bytes));
        for _ in 0..10 {
            tokio::select! {
                biased;
                _ = &mut second => panic!("the connection went on without room"),
                () = tokio::task::yield_now() => {}
            }
        }
        assert_eq!(received(&queue).await, first.unwrap_or(1));
        assert!(soon("push", second).await);
        assert_eq!(queue.len(), (first.map_or(0, |_| 1), 0));
    }
}

/// A `recv` that already waits wakes up for a frame that no queue could hold.
#[tokio::test]
async fn a_frame_without_room_wakes_the_receiver() {
    let queue = InboundQueue::new(MAX_FRAME);
    let progress = PeerProgress::default();
    let (first, pushed) = tokio::join!(
        biased;
        received(&queue),
        soon("push", push(&queue, &progress, 1, 7, 3 * MAX_FRAME))
    );
    assert!(first == 7 && pushed);
    assert!(queue.is_clear());
}

/// Closing ends every call, and the frames no longer count as waiting.
#[tokio::test]
async fn closing_ends_every_wait() {
    let queue = InboundQueue::new(MAX_FRAME);
    let progress = PeerProgress::default();
    let both = async { tokio::join!(queue.recv(), queue.recv()) };
    let ((one, two), ()) = tokio::join!(soon("recv", both), async {
        tokio::task::yield_now().await;
        queue.close();
    });
    assert!(one.is_none() && two.is_none());

    let queue = InboundQueue::new(MAX_FRAME);
    assert!(soon("push", push(&queue, &progress, 1, 0, MAX_FRAME)).await);
    let second = soon("push", push(&queue, &progress, 1, 1, MAX_FRAME));
    let (went_on, ()) = tokio::join!(second, async {
        tokio::task::yield_now().await;
        assert_eq!(queue.len(), (1, 1));
        queue.close();
    });
    assert!(!went_on && queue.is_clear());
    assert!(!progress.received_from(&source(1).to_string()).waiting);
    assert!(!soon("push", push(&queue, &progress, 1, 2, 1)).await);
}

/// A task that hands over frames of connection `c`, which are `(c, sequence)`,
/// until the queue closes or `frames` are through.
fn connection(
    queue: &Arc<InboundQueue>,
    progress: &PeerProgress,
    c: usize,
    frames: usize,
) -> tokio::task::JoinHandle<()> {
    let (queue, progress) = (Arc::clone(queue), progress.clone());
    tokio::spawn(async move {
        let peer = c.to_string();
        let connection = progress.connect(&peer);
        for sequence in 0..frames {
            let bytes = [1, 1, 1, 300, 900][(sequence * 7 + c) % 5];
            let message = message(c * 1_000_000 + sequence);
            let frame = connection.frame(0);
            let address = source((c % 5) as u8);
            if !queue.push(address, &peer, message, bytes, frame).await {
                return;
            }
        }
    })
}

/// On several threads, with receivers that give up at any point, every frame
/// arrives once and in the order of its connection.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_connections_lose_and_reorder_nothing() {
    const CONNECTIONS: usize = 16;
    const FRAMES: usize = 200;
    for _ in 0..20 {
        let queue = Arc::new(InboundQueue::new(MAX_FRAME));
        let progress = PeerProgress::default();
        let connections: Vec<_> = (0..CONNECTIONS)
            .map(|c| connection(&queue, &progress, c, FRAMES))
            .collect();
        let mut seen = HashMap::<usize, usize>::new();
        for n in 0..CONNECTIONS * FRAMES {
            let next = async {
                loop {
                    if n % 3 > 0 {
                        break received(&queue).await;
                    }
                    tokio::select! {
                        biased;
                        next = queue.recv() => break id(next.unwrap().1),
                        () = tokio::task::yield_now() => {}
                    }
                }
            };
            let next: usize = soon("a frame", next).await;
            let (c, sequence) = (next / 1_000_000, next % 1_000_000);
            let expected = seen.entry(c).or_default();
            assert_eq!(*expected, sequence, "connection {c}");
            *expected += 1;
        }
        for connection in connections {
            soon("a connection", connection).await.unwrap();
        }
        assert!(queue.is_clear());
    }
}

/// A frame that comes just as `recv` finds the queue empty still wakes it, though no
/// other frame follows. The gap is a few nanoseconds wide, so this tries often, with
/// the frame a little later each time.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_frame_in_the_last_moment_wakes_the_receiver() {
    const FRAMES: usize = 20_000;
    let queue = Arc::new(InboundQueue::new(MAX_FRAME));
    let taken = Arc::new(AtomicUsize::new(0));
    let receiver = {
        let (queue, taken) = (Arc::clone(&queue), Arc::clone(&taken));
        tokio::spawn(async move {
            while queue.recv().await.is_some() {
                taken.fetch_add(1, Ordering::Release);
            }
        })
    };
    let progress = PeerProgress::default();
    let connection = progress.connect("x");
    let mut start = std::time::Instant::now();
    for n in 0..FRAMES {
        while taken.load(Ordering::Acquire) < n {
            assert!(start.elapsed() < LIMIT_OF_WAITS, "frame {n} never arrived");
            std::hint::spin_loop();
        }
        for _ in 0..n % 100 {
            std::hint::spin_loop();
        }
        start = std::time::Instant::now();
        let push = queue.push(source(1), "x", message(n), 1, connection.frame(0));
        assert!(push.await);
    }
    queue.close();
    soon("recv", receiver).await.unwrap();
}

/// A queue that closes at any moment ends every call and keeps nothing. The frames
/// of a round are few enough to fit in memory if nothing held the connections back.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn closing_under_load_leaves_nothing() {
    const FRAMES: usize = 500;
    for round in 0..100 {
        let queue = Arc::new(InboundQueue::new(MAX_FRAME));
        let progress = PeerProgress::default();
        let taken = Arc::new(AtomicUsize::new(0));
        let mut tasks: Vec<_> = (0..12)
            .map(|c| connection(&queue, &progress, c, FRAMES))
            .collect();
        for _ in 0..3 {
            let (queue, taken) = (Arc::clone(&queue), Arc::clone(&taken));
            tasks.push(tokio::spawn(async move {
                while queue.recv().await.is_some() {
                    taken.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }
        let some = async {
            while taken.load(Ordering::Relaxed) < round {
                tokio::task::yield_now().await;
            }
        };
        soon("the first receives", some).await;
        queue.close();
        for task in tasks {
            soon("a task", task).await.unwrap();
        }
        assert!(queue.is_clear());
        assert!((0..12).all(|c| !progress.received_from(&c.to_string()).waiting));
    }
}
