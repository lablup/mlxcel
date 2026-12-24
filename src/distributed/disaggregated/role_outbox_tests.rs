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

//! The queues of the decode role's outbox (#4385), over the in-process
//! transport and a paused clock.

use super::*;
use crate::distributed::disaggregated::native_handoff::Request;
use crate::distributed::mock_transport::{MockRouter, MockTransport, MockTransportConfig};

fn ticket(nonce: u128) -> Ticket {
    let request = Request {
        router_epoch: 1,
        id: 1,
        tenant: [0; 32],
    };
    Ticket {
        epoch: 1,
        nonce,
        attempt: 1,
        request,
    }
}

/// A frame named `id` with `size` bytes.
fn frame(id: &str, size: usize) -> Result<TransportMessage> {
    Ok(TransportMessage::Control {
        operation: id.to_owned(),
        payload: vec![0; size].into(),
    })
}

fn name((_, message): (String, TransportMessage)) -> String {
    let TransportMessage::Control { operation, .. } = message else {
        panic!("not a control frame")
    };
    operation
}

/// A peer with room for `buffer` frames.
async fn peer(net: &MockRouter, name: &str, buffer: usize) -> MockTransport {
    let config = MockTransportConfig {
        channel_buffer: buffer,
        ..Default::default()
    };
    MockTransport::new(name.to_owned(), net.clone(), config).await
}

/// A node whose sends take `latency`.
async fn node(net: &MockRouter, latency: Duration) -> Arc<MockTransport> {
    let config = MockTransportConfig {
        latency,
        ..Default::default()
    };
    Arc::new(MockTransport::new("node".to_owned(), net.clone(), config).await)
}

/// The result frames of request `id`.
fn stream(id: u64) -> After {
    After::Stream(SequenceId::from_raw(id), id)
}

fn ends(sent: &[Sent]) -> Vec<(After, bool)> {
    let ends = sent.iter();
    ends.map(|sent| (sent.after, sent.error.is_none()))
        .collect()
}

/// A healthy peer gets everything in one call and in order, whatever another
/// peer does. The one that hangs fails as a whole at one deadline.
#[tokio::test(start_paused = true)]
async fn a_peer_that_hangs_delays_no_other() {
    let net = MockRouter::new();
    let node = node(&net, Duration::ZERO).await;
    let hangs = peer(&net, "hangs", 1).await;
    let healthy = peer(&net, "healthy", 16).await;
    let mut outbox = Outbox::new(node.clone());
    let start = Instant::now();
    let (first, second) = (stream(1), stream(2));
    let until = std::time::Instant::now() + Duration::from_secs(60);
    let import = After::Import {
        ticket: ticket(2),
        until,
    };
    outbox.push("hangs", first, frame("0", 1));
    outbox.push("hangs", After::Answer, frame("1", 1));
    outbox.push("hangs", After::Grant(ticket(1)), frame("2", 1));
    outbox.push("hangs", import, frame("3", 1));
    outbox.push("hangs", second, frame("4", 1));
    for i in 0..5 {
        outbox.push("healthy", After::Grant(ticket(3)), frame(&i.to_string(), 1));
    }
    // The first frame filled the only slot of the peer that hangs. A grant that
    // was delivered is not reported.
    let sent = outbox.progress().await;
    assert_eq!(ends(&sent), [(first, true)]);
    for i in 0..5 {
        assert_eq!(name(healthy.recv().await.unwrap()), i.to_string());
    }
    assert_eq!(start.elapsed(), Duration::ZERO);

    let all = all_ends(&mut outbox).await;
    assert!(all.iter().all(|(ended, ..)| *ended == REPLY_LIMIT));
    let lost: Vec<_> = all.iter().map(|(_, after, ok)| (*after, *ok)).collect();
    let expected = [
        (After::Grant(ticket(1)), false),
        (import, false),
        (second, false),
    ];
    assert_eq!(lost, expected);
    assert_eq!(outbox.bytes(), 0);
    // It gets a new chance with the next frame.
    assert_eq!(name(hangs.recv().await.unwrap()), "0");
    outbox.push("hangs", After::Answer, frame("5", 1));
    outbox.drain().await;
    assert_eq!(name(hangs.recv().await.unwrap()), "5");
}

/// A send that fails at once takes only the rest of its own stream with it.
#[tokio::test(start_paused = true)]
async fn a_lost_frame_ends_only_its_stream() {
    let net = MockRouter::new();
    let node = node(&net, Duration::from_secs(1)).await;
    let router = peer(&net, "router", 16).await;
    let mut outbox = Outbox::new(node.clone());
    let (lost, other) = (stream(1), stream(2));
    net.partition_node("router").await;
    outbox.push("router", lost, frame("a1", 1));
    outbox.push("router", other, frame("b1", 1));
    outbox.push("router", lost, frame("a2", 1));
    outbox.push("router", After::Answer, frame("c", 1));
    outbox.wait().await;
    assert_eq!(ends(&outbox.progress().await), [(lost, false)]);
    net.heal_node("router").await;
    outbox.wait().await;
    assert_eq!(ends(&outbox.progress().await), [(other, true)]);
    outbox.drain().await;
    for expected in ["b1", "c"] {
        assert_eq!(name(router.recv().await.unwrap()), expected);
    }
    assert_eq!(router.received_count(), 2);
    assert_eq!(outbox.bytes(), 0);
}

/// An acknowledgement is not sent past the end of its grant, and the frames
/// behind it still are.
#[tokio::test(start_paused = true)]
async fn an_import_acknowledgement_ends_with_its_grant() {
    let net = MockRouter::new();
    let node = node(&net, Duration::from_secs(2)).await;
    let prefill = peer(&net, "prefill", 16).await;
    let mut outbox = Outbox::new(node.clone());
    let start = Instant::now();
    let import = After::Import {
        ticket: ticket(1),
        until: std::time::Instant::now() + Duration::from_millis(500),
    };
    outbox.push("prefill", import, frame("imported", 1));
    outbox.push("prefill", After::Answer, frame("next", 1));
    outbox.wait().await;
    assert!(start.elapsed() < Duration::from_secs(1));
    assert_eq!(ends(&outbox.progress().await), [(import, false)]);
    outbox.drain().await;
    assert_eq!(name(prefill.recv().await.unwrap()), "next");
}

/// One peer cannot queue more than its share. What does not fit fails at once.
#[tokio::test(start_paused = true)]
async fn the_queue_of_a_peer_is_bounded() {
    let net = MockRouter::new();
    let node = node(&net, Duration::ZERO).await;
    let hangs = peer(&net, "hangs", 1).await;
    let mut outbox = Outbox::new(node.clone());
    outbox.push("hangs", After::Answer, frame("0", 1));
    assert!(outbox.progress().await.is_empty());
    let size = (1 << 20) - FRAME_OVERHEAD;
    for i in 1..=4 {
        outbox.push("hangs", After::Grant(ticket(i)), frame("fits", size));
    }
    assert!(outbox.progress().await.is_empty());
    assert_eq!(outbox.bytes(), PEER_BYTES);
    outbox.push("hangs", After::Grant(ticket(9)), frame("over", 0));
    let refused = outbox.progress().await;
    assert_eq!(ends(&refused), [(After::Grant(ticket(9)), false)]);
    assert_eq!(outbox.bytes(), PEER_BYTES);
    // The others are still delivered once the peer reads again.
    let read = async {
        for _ in 0..5 {
            hangs.recv().await.unwrap();
        }
    };
    tokio::join!(outbox.drain(), read);
    assert_eq!(outbox.bytes(), 0);
}

/// At the bound for all peers, the one that has been hanging longest makes way,
/// by size and by number.
#[tokio::test(start_paused = true)]
async fn the_peer_that_hangs_longest_makes_way() {
    for (peers, size) in [(TOTAL_BYTES / PEER_BYTES, PEER_BYTES), (MAX_PEERS, 1 << 10)] {
        let net = MockRouter::new();
        let node = node(&net, Duration::ZERO).await;
        let healthy = peer(&net, "healthy", 16).await;
        let mut hanging = Vec::new();
        for i in 0..peers {
            let name = format!("hangs{i}");
            hanging.push(peer(&net, &name, 1).await);
            node.send(&name, frame("filler", 0).unwrap()).await.unwrap();
        }
        let mut outbox = Outbox::new(node.clone());
        for i in 0..peers {
            let after = After::Grant(ticket(i as u128));
            let message = frame("x", size - FRAME_OVERHEAD);
            outbox.push(&format!("hangs{i}"), after, message);
            assert!(outbox.progress().await.is_empty());
            tokio::time::advance(Duration::from_millis(1)).await;
        }
        outbox.push("healthy", After::Answer, frame("answer", 1));
        let evicted = outbox.progress().await;
        assert_eq!(ends(&evicted), [(After::Grant(ticket(0)), false)]);
        assert_eq!(name(healthy.recv().await.unwrap()), "answer");
        assert!(outbox.bytes() <= TOTAL_BYTES && outbox.queues.len() < peers);
    }
}

/// The end of a role loop does not wait for every frame of a slow peer.
#[tokio::test(start_paused = true)]
async fn the_last_delivery_is_bounded() {
    let net = MockRouter::new();
    let node = node(&net, Duration::from_secs(2)).await;
    let slow = peer(&net, "slow", 16).await;
    let mut outbox = Outbox::new(node.clone());
    for _ in 0..10 {
        outbox.push("slow", After::Result, frame("x", 1));
    }
    let start = Instant::now();
    outbox.drain().await;
    assert_eq!(start.elapsed(), ANSWER_LIMIT);
    assert_eq!(outbox.bytes(), 0);
    for _ in 0..2 {
        slow.recv().await.unwrap();
    }
}

/// How long until each frame that is reported ended, and whether it was
/// delivered.
async fn all_ends(outbox: &mut Outbox) -> Vec<(Duration, After, bool)> {
    let start = Instant::now();
    let mut all = Vec::new();
    while !outbox.queues.is_empty() || !outbox.sent.is_empty() {
        outbox.wait().await;
        let sent = ends(&outbox.progress().await);
        all.extend(
            sent.iter()
                .map(|(after, ok)| (start.elapsed(), *after, *ok)),
        );
    }
    all
}

/// An answer does not wait longer than its limit for the frames before it,
/// whether they are delivered late or fail late.
#[tokio::test(start_paused = true)]
async fn an_answer_behind_slow_frames_ends_at_its_limit() {
    for (delay, succeed) in [(2900, true), (2300, false)] {
        let net = MockRouter::new();
        let node = node(&net, Duration::ZERO).await;
        let _slow = peer(&net, "slow", 64).await;
        net.slow_sends("slow", Duration::from_millis(delay), succeed);
        let mut outbox = Outbox::new(node.clone());
        for id in 0..10 {
            outbox.push("slow", stream(id), frame("x", 1));
        }
        let now = Instant::now().into_std();
        let import = After::Import {
            ticket: ticket(1),
            until: now + Duration::from_secs(60),
        };
        let short = After::Import {
            ticket: ticket(2),
            until: now + Duration::from_secs(1),
        };
        for after in [import, short, After::Grant(ticket(3))] {
            outbox.push("slow", after, frame("answer", 1));
        }
        let all = all_ends(&mut outbox).await;
        let end = |after| {
            let mut ends = all.iter().filter(|(_, other, _)| *other == after);
            let end = ends.next().expect("reported");
            assert!(ends.next().is_none(), "reported once");
            (end.0.as_millis(), end.2)
        };
        assert_eq!(end(import), (3000, false));
        assert_eq!(end(short), (1000, false));
        assert_eq!(end(After::Grant(ticket(3))), (3000, false));
        for id in 0..10 {
            let (ended, delivered) = end(stream(id));
            assert_eq!(delivered, succeed);
            // The results behind it are not lost with it.
            assert_eq!(
                ended,
                if succeed {
                    2900 * (u128::from(id) + 1)
                } else {
                    ended.min(3000)
                }
            );
        }
    }
}

/// A peer that refuses every frame late is given up as a whole, and one that
/// takes them slowly gets all.
#[tokio::test(start_paused = true)]
async fn a_peer_is_lost_when_nothing_was_delivered_for_the_limit() {
    let net = MockRouter::new();
    let node = node(&net, Duration::ZERO).await;
    let slow = peer(&net, "slow", 64).await;
    let _refuses = peer(&net, "refuses", 64).await;
    net.slow_sends("refuses", Duration::from_millis(2300), false);
    net.slow_sends("slow", Duration::from_secs(1), true);
    let mut outbox = Outbox::new(node.clone());
    for id in 0..8 {
        outbox.push("refuses", stream(id), frame("x", 1));
        outbox.push("slow", stream(8 + id), frame(&id.to_string(), 1));
    }
    let all = all_ends(&mut outbox).await;
    assert_eq!(all.len(), 16);
    for (ended, after, delivered) in all {
        let After::Stream(_, id) = after else {
            panic!("{after:?}")
        };
        assert_eq!(delivered, id >= 8);
        assert!(
            delivered || ended <= REPLY_LIMIT,
            "{id} ended after {ended:?}"
        );
    }
    for id in 0..8 {
        assert_eq!(name(slow.recv().await.unwrap()), id.to_string());
    }
}

/// A send goes on while the role loop does something else, such as a long
/// decode step.
#[test]
fn a_send_needs_no_second_turn() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let net = MockRouter::new();
        let node = node(&net, Duration::ZERO).await;
        let healthy = peer(&net, "new", 16).await;
        net.slow_sends("new", Duration::from_millis(1), true);
        let mut outbox = Outbox::new(node.clone());
        outbox.push("new", After::Answer, frame("first", 1));
        outbox.progress().await;
        let (tx, delivered) = std::sync::mpsc::channel();
        tokio::spawn(async move { tx.send(healthy.recv().await.unwrap()) });
        // Blocks this thread like a decode step.
        let first = delivered.recv_timeout(REPLY_LIMIT);
        assert_eq!(name(first.expect("delivered meanwhile")), "first");
    });
}

/// A long queue for a fast peer takes many turns, and does not use up what else
/// the role loop may do in one.
#[tokio::test(start_paused = true)]
async fn one_turn_sends_a_few_frames_to_each_peer() {
    let net = MockRouter::new();
    let node = node(&net, Duration::ZERO).await;
    let fast = peer(&net, "fast", 1000).await;
    let mut outbox = Outbox::new(node.clone());
    for _ in 0..500 {
        outbox.push("fast", After::Answer, frame("x", 1));
    }
    outbox.progress().await;
    assert_eq!(node.sent_count(), FRAMES_PER_POLL as u64);
    for _ in 0..10 {
        outbox.progress().await;
    }
    assert!(tokio::task::coop::has_budget_remaining());
    // A loop with nothing else to do goes on by itself.
    outbox.drain().await;
    assert_eq!(node.sent_count(), 500);
    assert_eq!(name(fast.recv().await.unwrap()), "x");
}
