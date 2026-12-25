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
use crate::distributed::disaggregated::serving_protocol::{ResultFrame, RouterEpoch};
use crate::distributed::mock_transport::{MockRouter, MockTransport, MockTransportConfig};
use crate::distributed::tcp_transport::{TcpTransport, TcpTransportConfig};
use crate::distributed::test_log::Log;

const EPOCH: RouterEpoch = RouterEpoch::for_tests(1);

fn ticket(nonce: u128) -> Ticket {
    let request = Request {
        router_epoch: EPOCH,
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
    let request = RequestKey {
        router_epoch: EPOCH,
        request_id: id,
    };
    After::Stream(SequenceId::from_raw(id), request)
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
    while !outbox.queues.is_empty() || !outbox.ended.sent.is_empty() {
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
        let After::Stream(_, request) = after else {
            panic!("{after:?}")
        };
        let id = request.request_id;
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

/// An acknowledgement that was delivered while the role loop did something else
/// is not taken back to make room, and its peer gives way without a loss.
#[tokio::test(start_paused = true)]
async fn a_delivered_frame_is_not_lost_to_the_bound() {
    let net = MockRouter::new();
    let node = node(&net, Duration::ZERO).await;
    let _healthy = peer(&net, "healthy", 16).await;
    let prefill = peer(&net, "prefill", 16).await;
    net.slow_sends("prefill", Duration::from_millis(10), true);
    let import = After::Import {
        ticket: ticket(0),
        until: Instant::now().into_std() + Duration::from_secs(60),
    };
    let mut outbox = Outbox::new(node.clone());
    outbox.push("prefill", import, frame("imported", 1));
    assert!(outbox.progress().await.is_empty());
    let mut hanging = Vec::new();
    for i in 1..MAX_PEERS {
        let name = format!("hangs{i}");
        hanging.push(peer(&net, &name, 1).await);
        node.send(&name, frame("filler", 0).unwrap()).await.unwrap();
        let after = After::Grant(ticket(i as u128));
        outbox.push(&name, after, frame("x", 1));
    }
    // The acknowledgement has been under way for longest.
    tokio::time::advance(Duration::from_millis(1)).await;
    assert!(outbox.progress().await.is_empty());
    assert_eq!(name(prefill.recv().await.unwrap()), "imported");
    tokio::task::yield_now().await;
    outbox.push("healthy", After::Answer, frame("answer", 1));
    assert_eq!(ends(&outbox.progress().await), [(import, true)]);
}

/// Whether the frame may have arrived decides who hears of a failure.
#[tokio::test(start_paused = true)]
async fn a_failure_tells_whether_the_send_had_begun() {
    let net = MockRouter::new();
    let node = node(&net, Duration::ZERO).await;
    let _refuses = peer(&net, "refuses", 16).await;
    net.slow_sends("refuses", REPLY_LIMIT, false);
    let mut outbox = Outbox::new(node.clone());
    for id in 0..3 {
        outbox.push("refuses", stream(id), frame("x", 1));
    }
    outbox.wait().await;
    let begun = outbox.progress().await;
    let begun: Vec<_> = begun.iter().map(|sent| (sent.after, sent.begun)).collect();
    let expected = [(stream(0), true), (stream(1), false), (stream(2), false)];
    assert_eq!(begun, expected);
}

/// The log reports answers as dropped only if some were. The deadline that
/// passes can be that of an answer which was delivered.
#[tokio::test(start_paused = true)]
async fn only_dropped_answers_are_logged_as_dropped() {
    for dropped in [false, true] {
        let (log, _collecting) = Log::collect();
        let net = MockRouter::new();
        let node = node(&net, Duration::ZERO).await;
        let _slow = peer(&net, "slow", 16).await;
        net.slow_sends("slow", Duration::from_secs(2), true);
        let mut outbox = Outbox::new(node.clone());
        outbox.push("slow", After::Answer, frame("answer", 1));
        for id in 0..2 {
            outbox.push("slow", stream(id), frame("x", 1));
        }
        if dropped {
            outbox.push("slow", After::Answer, frame("late", 1));
        }
        assert!(all_ends(&mut outbox).await.iter().all(|(.., ok)| *ok));
        let log = log.text();
        assert_eq!(log.contains("waited too long"), dropped, "{log}");
    }
}

/// One host with many peers that hang cannot take the place of a peer on another
/// host, by number or by size: neither past its share nor past the total.
#[tokio::test(start_paused = true)]
async fn the_host_that_holds_the_most_makes_way() {
    for (limit, size) in [(MAX_PEERS, 1 << 10), (TOTAL_BYTES / PEER_BYTES, PEER_BYTES)] {
        let net = MockRouter::new();
        let node = node(&net, Duration::ZERO).await;
        let mut hanging = Vec::new();
        let mut outbox = Outbox::new(node.clone());
        let share = source_share(limit);
        // The one that hangs longest, then one host up to its share and one past
        // it, and then other hosts up to the total and one past that.
        let single = |i: usize| format!("10.0.{}.{}:1", 1 + i / 250, 1 + i % 250);
        let crowd = (0..=share).map(|i| format!("10.9.9.9:{}", 1 + i));
        let others = (1..=limit - share).map(single);
        let peers: Vec<_> = std::iter::once(single(0))
            .chain(crowd)
            .chain(others)
            .collect();
        for name in &peers {
            hanging.push(peer(&net, name, 1).await);
            node.send(name, frame("filler", 0).unwrap()).await.unwrap();
        }
        for (i, name) in peers.iter().enumerate() {
            let after = After::Grant(ticket(i as u128));
            outbox.push(name, after, frame("x", size - FRAME_OVERHEAD));
            let lost = ends(&outbox.progress().await);
            let expected = match i {
                i if i == 1 + share => vec![(After::Grant(ticket(1)), false)],
                i if i == 1 + limit => vec![(After::Grant(ticket(2)), false)],
                _ => vec![],
            };
            assert_eq!(lost, expected, "after {i} of {limit}");
            tokio::time::advance(Duration::from_millis(1)).await;
        }
        assert!(outbox.queues.contains_key(&single(0)));
    }
}

/// Many hosts with one peer that hangs do not cost a host with two healthy ones
/// a send that has just begun. A host past its share gives up its own peers, even
/// if another send has been running for longer.
#[tokio::test(start_paused = true)]
async fn a_send_that_hangs_makes_way_before_a_new_one() {
    let healthy = ["10.9.9.9:1", "10.9.9.9:2"];
    let hosts = |i: usize| format!("10.0.{}.{}:1", 1 + i / 250, 1 + i % 250);
    let ports = |i: usize| format!("10.0.0.1:{}", 1 + i);
    for crowd in [&hosts as &dyn Fn(usize) -> String, &ports] {
        let one_host = crowd(0) == ports(0);
        let net = MockRouter::new();
        let node = node(&net, Duration::ZERO).await;
        let mut hanging = Vec::new();
        let count = if one_host { 1000 } else { MAX_PEERS - 1 };
        let names: Vec<_> = (0..count).map(crowd).collect();
        for name in names.iter().map(String::as_str).chain(healthy) {
            hanging.push(peer(&net, name, 1).await);
            node.send(name, frame("filler", 0).unwrap()).await.unwrap();
        }
        let mut outbox = Outbox::new(node.clone());
        let begin = async |outbox: &mut Outbox| {
            for name in healthy {
                outbox.push(name, After::Result, frame("tokens", 1));
                outbox.progress().await;
            }
        };
        if one_host {
            begin(&mut outbox).await;
        }
        for name in &names {
            outbox.push(name, After::Answer, frame("x", 1));
            outbox.progress().await;
            tokio::time::advance(Duration::from_millis(2)).await;
        }
        if !one_host {
            tokio::time::advance(HANGING).await;
            begin(&mut outbox).await;
            assert!(!outbox.queues.contains_key(&names[0]));
            assert!(outbox.queues.contains_key(&names[1]));
        }
        for name in healthy {
            assert!(outbox.queues.contains_key(name), "{name}, {one_host}");
        }
    }
}

/// The router of a stream whose last tokens are lost while the node stops hears
/// that the request ended.
#[tokio::test(start_paused = true)]
async fn a_stream_lost_in_the_last_delivery_gets_its_end() {
    let net = MockRouter::new();
    let node = node(&net, Duration::ZERO).await;
    let router = peer(&net, "router", 16).await;
    net.slow_sends("router", Duration::from_secs(1), false);
    let mut outbox = Outbox::new(node.clone());
    for _ in 0..2 {
        outbox.push("router", stream(7), frame("tokens", 1));
    }
    let start = Instant::now();
    let recovers = async {
        tokio::time::sleep(Duration::from_millis(500)).await;
        net.slow_sends("router", Duration::ZERO, true);
    };
    tokio::join!(outbox.drain(), recovers);
    assert_eq!(start.elapsed(), Duration::from_secs(1));
    let end = router
        .recv()
        .now_or_never()
        .expect("the router gets an end");
    let (_, message) = end.unwrap();
    let TransportMessage::Control { payload, .. } = message else {
        panic!("not a control frame")
    };
    let end = ResultFrame::decode(&payload).unwrap();
    assert_eq!((end.request_id, end.done), (7, true));
    assert!(end.error.unwrap().contains("could not deliver"));
    assert_eq!(router.received_count(), 1);
}

/// The queues of lost routers can hold a frame each of very many streams.
#[test]
fn many_lost_streams_are_reported_quickly() {
    let mut ended = Ended::default();
    let start = std::time::Instant::now();
    for _ in 0..2 {
        for id in 0..(TOTAL_BYTES / FRAME_OVERHEAD) as u64 {
            ended.report("lost", stream(id), Some("lost"), false);
        }
    }
    // Comparing each with all others takes minutes.
    assert!(start.elapsed() < Duration::from_secs(5));
    assert_eq!(ended.sent.len(), TOTAL_BYTES / FRAME_OVERHEAD);
}

/// Many peers with long queues share what one turn sends, and none has to wait
/// for the queue of another to end.
#[tokio::test(start_paused = true)]
async fn one_turn_sends_a_bounded_number_of_frames() {
    const PEERS: usize = 40;
    const EACH: usize = 100;
    let net = MockRouter::new();
    let node = node(&net, Duration::ZERO).await;
    let mut outbox = Outbox::new(node.clone());
    let mut peers = Vec::new();
    for i in 0..PEERS {
        let name = format!("peer{i}");
        peers.push(peer(&net, &name, EACH).await);
        for _ in 0..EACH {
            outbox.push(&name, After::Answer, frame("x", 1));
        }
    }
    let round = (PEERS * FRAMES_PER_POLL).div_ceil(TOTAL_PER_POLL);
    for turn in 1..=round {
        outbox.progress().await;
        assert_eq!(node.sent_count(), (turn * TOTAL_PER_POLL) as u64);
    }
    for peer in &peers {
        assert!(peer.recv().now_or_never().is_some(), "a peer was left out");
    }
    outbox.drain().await;
    assert_eq!(node.sent_count(), (PEERS * EACH) as u64);
}

/// A peer stops reading in the middle of a frame that no socket buffer holds.
/// The send ends at its limit, or with its queue, and closes the connection. The
/// next frame arrives whole on a new one.
#[tokio::test]
async fn a_frame_cut_off_on_tcp_does_not_damage_the_next() {
    use tokio::io::AsyncReadExt;
    const SIZE: usize = 3 << 20;
    let limit = Duration::from_secs(20);
    let bind = |address: &str| {
        TcpTransport::bind(TcpTransportConfig {
            bind_address: address.to_owned(),
            ..Default::default()
        })
    };
    for at_limit in [true, false] {
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.set_reuseaddr(true).unwrap();
        socket.set_recv_buffer_size(8 << 10).unwrap();
        socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let listener = socket.listen(1).unwrap();
        let peer = listener.local_addr().unwrap().to_string();
        let node = Arc::new(bind("127.0.0.1:0").await.unwrap());
        let mut outbox = Outbox::new(node);
        outbox.push(&peer, stream(1), frame("cut", SIZE));
        assert!(outbox.progress().await.is_empty());
        let accepted = tokio::time::timeout(limit, listener.accept()).await;
        let (mut first, _) = accepted.expect("connects").unwrap();
        first.read_u8().await.expect("the frame has begun");
        drop(listener);
        if at_limit {
            // From here on only the limit can pass.
            tokio::time::pause();
            let sent = tokio::time::timeout(limit, async {
                outbox.wait().await;
                outbox.progress().await
            });
            let sent = sent.await.expect("ends at the limit");
            tokio::time::resume();
            assert_eq!(ends(&sent), [(stream(1), false)]);
        } else {
            outbox.queues.clear();
        }
        let mut rest = Vec::new();
        let closed = tokio::time::timeout(limit, first.read_to_end(&mut rest)).await;
        closed.expect("the connection is closed").unwrap();
        assert!(rest.len() < SIZE, "the frame was not cut off");

        let listens_again = bind(&peer).await.unwrap();
        outbox.push(&peer, After::Result, frame("whole", SIZE));
        let arrived = tokio::time::timeout(limit, listens_again.recv());
        let ((), arrived) = tokio::join!(outbox.drain(), arrived);
        let (_, message) = arrived.expect("arrives").unwrap();
        assert_eq!(message.payload_size(), SIZE);
        assert_eq!(name((peer, message)), "whole");
    }
}
