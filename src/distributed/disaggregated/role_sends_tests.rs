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

//! Peers of the decode role that cannot be reached or stopped reading (#4385),
//! through the real role loop on the synthetic model of `role_shutdown_tests`.
//!
//! The clock is paused, and only a loop that waits lets it jump to the next
//! deadline. So a clock that stands still while tokens arrive proves that the
//! active stream did not wait for the other peer.

use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use futures::FutureExt;
use tokio::sync::Notify;
use tokio::time::Instant;

use super::role_import_tests::{
    FRAME, ROWS, STEPS, StepHook, ask, beside, budget, cancel_from_router, epoch, granted,
    live_blocks, long_prefilled, on_host, send_kv, silent,
};
use super::role_parts_tests::{
    Prefilled, SMALL_FRAME, native, request, reserve_parts, run_paused, split,
};
use super::role_shutdown::RoleShutdown;
use super::role_shutdown_tests::{
    ENDLESS, LONG_DRAIN, ROUTER, endpoint, metadata, next_control, next_result, node, prefilled,
    terminal,
};
use super::{
    After, Control, DecodeStream, GenerateEvent, MAX_UNSENT, Outbox, Phase, REPLY_LIMIT,
    ResultFrame, Ticket, native_handoff,
};
use crate::distributed::disaggregated::nixl::Policy;
use crate::distributed::disaggregated::serving::ServingMode;
use crate::distributed::handshake_warn::HANDSHAKE_WARN_PER_WINDOW;
use crate::distributed::mock_transport::{MockRouter, MockTransport, MockTransportConfig};
use crate::distributed::test_log::Log;
use crate::distributed::transport::{Transport, TransportMessage};
use crate::server::batch::scheduler::cycle_llama_scheduler_for_tests;
use crate::server::model_provider::{GenerationResult, StopKind, TokenMeta};

const SLOW: &str = "127.0.0.1:9871";
const LOST: &str = "127.0.0.1:9872";
const OTHER: &str = "127.0.0.1:9873";

async fn with_buffer(net: &MockRouter, name: &str, buffer: usize) -> MockTransport {
    let config = MockTransportConfig {
        channel_buffer: buffer,
        ..Default::default()
    };
    MockTransport::new(name.to_owned(), net.clone(), config).await
}

/// A router that never holds up a send.
async fn healthy_router(net: &MockRouter) -> MockTransport {
    with_buffer(net, ROUTER, 1 << 20).await
}

/// Take the one free slot of `peer`, so that the next send to it hangs.
async fn stall(peer: &str, by: &MockTransport) {
    let filler = Control::Probe(0).encode().unwrap();
    by.send(peer, filler).await.unwrap();
}

/// [`terminal`], or a failure when an idle node never ends the request.
async fn ended_within(router: &MockTransport, id: u64) -> ResultFrame {
    let limit = Duration::from_secs(60);
    let ended = tokio::time::timeout(limit, terminal(router, id)).await;
    ended.expect("the request ends")
}

/// Hand off `kv` as request `id`, whose tokens go to `router`.
async fn stream_to(
    prefill: &MockTransport,
    id: u64,
    router: &str,
    max_tokens: u64,
    kv: &Prefilled,
) {
    stream_within(prefill, id, router, max_tokens, kv, FRAME).await;
}

/// [`stream_to`] a decode node with another frame cap.
async fn stream_within(
    prefill: &MockTransport,
    id: u64,
    router: &str,
    max_tokens: u64,
    kv: &Prefilled,
    max_frame: usize,
) {
    let sent = hand_off(prefill, id, router, max_tokens, kv, max_frame).await;
    sent.expect("the handoff is imported");
}

async fn hand_off(
    prefill: &MockTransport,
    id: u64,
    router: &str,
    max_tokens: u64,
    (kv, feedback): &Prefilled,
    max_frame: usize,
) -> anyhow::Result<()> {
    let mut meta = metadata(id, max_tokens);
    router.clone_into(&mut meta.reply_to);
    native_handoff::Transfer {
        request: native_handoff::Request {
            tenant: *blake3::hash(router.as_bytes()).as_bytes(),
            ..request(id)
        },
        layout: [7; 32],
        prompt: 4,
        metadata: &meta,
        feedback: *feedback,
        bytes: kv.clone().into(),
        max_frame,
    }
    .send(prefill, "decode", &mut Default::default(), Policy::Tcp)
    .await
}

/// A name would have to be looked up on the threads that parse the imports, and
/// such a lookup outlives its send. Routers name the address they listen on.
#[test]
fn a_handoff_that_names_no_router_address_is_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    run_paused(async {
        let net = Default::default();
        let prefill = endpoint(&net, "prefill").await;
        beside(&net, &mut scheduler, native(FRAME), async {
            for name in ["router.example:9870", "localhost:9870", "127.0.0.1", ""] {
                let sent = hand_off(&prefill, 1, name, 5, &short, FRAME).await;
                assert!(sent.is_err(), "{name:?} was accepted");
            }
            for address in [ROUTER, "[::1]:9870"] {
                let router = endpoint(&net, address).await;
                stream_to(&prefill, 1, address, 5, &short).await;
                assert_eq!(terminal(&router, 1).await.error, None);
            }
        })
        .await;
    });
}

fn of_stream_1(result: &ResultFrame) {
    assert_eq!((result.request_id, &result.error), (1, &None));
    assert!(!result.done);
}

/// Wait for `count` new tokens of stream 1. Nothing else may arrive.
async fn tokens(router: &MockTransport, count: usize) {
    while let Some(message) = router.recv().now_or_never() {
        let (_, payload) = super::control_parts(message.unwrap().1).unwrap();
        of_stream_1(&ResultFrame::decode(&payload).unwrap());
    }
    let mut seen = 0;
    while seen < count {
        let result = next_result(router).await;
        of_stream_1(&result);
        seen += result.tokens.len();
    }
}

/// Every row but that of stream 1 can be granted.
async fn other_rows_are_free(peer: &MockTransport, epoch: u128, kv: &Prefilled) {
    for id in 100..99 + ROWS {
        ask(peer, epoch, id, kv, true).await;
        granted(peer).await;
    }
    // A grant without a free row would have cost this peer an earlier one.
    let probe = Control::Probe(1).encode().unwrap();
    peer.send("decode", probe).await.unwrap();
    let answer = next_control(peer).await;
    assert!(matches!(answer, Control::Capabilities(1, ..)), "{answer:?}");
}

/// Get a grant for request 2, stop reading, and send the whole KV. Returns once
/// the acknowledgement is due.
async fn import_unheard(peer: &MockTransport, by: &MockTransport, kv: &Prefilled) -> Ticket {
    let epoch = epoch(peer).await;
    ask(peer, epoch, 2, kv, true).await;
    let ticket = granted(peer).await;
    stall(&peer.local_addr().unwrap(), by).await;
    let (last, mut steps) = (Rc::new(Notify::new()), 0);
    let _hook = {
        let last = Rc::clone(&last);
        StepHook::set(move || {
            steps += 1;
            if steps == STEPS {
                last.notify_one();
            }
        })
    };
    send_kv(peer, ticket, kv).await;
    last.notified().await;
    ticket
}

/// A prefill node is gone when its import ends. The active stream does not
/// notice, and after the deadline of the acknowledgement the import is undone.
/// The peer may have it all the same, so the router hears of the end.
#[test]
fn a_lost_prefill_node_does_not_pause_the_active_stream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    let kv = long_prefilled(&mut scheduler);
    let before = live_blocks(&mut scheduler);
    run_paused(async {
        let net = Default::default();
        let router = healthy_router(&net).await;
        let prefill = endpoint(&net, "prefill").await;
        let gone = with_buffer(&net, "gone", 1).await;
        beside(&net, &mut scheduler, native(FRAME), async {
            stream_to(&prefill, 1, ROUTER, ENDLESS, &short).await;
            let start = Instant::now();
            import_unheard(&gone, &prefill, &kv).await;
            tokens(&router, 50).await;
            assert_eq!(start.elapsed(), Duration::ZERO, "the stream waited");

            tokio::time::advance(REPLY_LIMIT).await;
            let mut frames = 0;
            let ended = loop {
                let result = next_result(&router).await;
                if result.request_id == 2 {
                    break result;
                }
                of_stream_1(&result);
                frames += 1;
                assert!(frames < 500, "the router still waits for request 2");
            };
            assert!(ended.done && ended.error.is_some());
            let epoch = epoch(&prefill).await;
            other_rows_are_free(&prefill, epoch, &kv).await;
            tokens(&router, 5).await;
        })
        .await;
    });
    assert_eq!(live_blocks(&mut scheduler), before);
}

/// A row whose acknowledgement is on its way does not decode, and nobody else
/// gets its place in the batch. It starts once the acknowledgement was delivered.
#[test]
fn a_row_starts_after_its_acknowledgement_was_delivered() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    let kv = long_prefilled(&mut scheduler);
    run_paused(async {
        let net = Default::default();
        let router = healthy_router(&net).await;
        let prefill = endpoint(&net, "prefill").await;
        let late = endpoint(&net, "late").await;
        let slow = with_buffer(&net, SLOW, 1).await;
        beside(&net, &mut scheduler, native(FRAME), async {
            stream_to(&prefill, 1, ROUTER, ENDLESS, &short).await;
            let ticket = import_unheard(&slow, &prefill, &kv).await;
            tokens(&router, 50).await;
            let epoch = epoch(&prefill).await;
            for id in 10..8 + ROWS {
                ask(&prefill, epoch, id, &kv, true).await;
                granted(&prefill).await;
            }
            ask(&late, epoch, 20, &kv, true).await;
            tokens(&router, 50).await;
            assert!(late.recv().now_or_never().is_none(), "the row was taken");
            // A repeat of the payload gets no second answer.
            send_kv(&slow, ticket, &kv).await;
            tokens(&router, 50).await;

            assert!(matches!(next_control(&slow).await, Control::Probe(0)));
            assert!(matches!(
                next_control(&slow).await,
                Control::Status(t, Phase::Imported) if t == ticket
            ));
            let mut reply = Vec::new();
            loop {
                let result = next_result(&router).await;
                assert_eq!(result.error, None);
                if result.request_id == 2 {
                    reply.extend(result.token_ids);
                    if result.done {
                        break;
                    }
                }
            }
            assert_eq!(reply, [13, 14, 15, 0, 1, 2, 3]);
            granted(&late).await;
            assert!(slow.recv().now_or_never().is_none(), "a second answer");
        })
        .await;
    });
}

/// The router cancels a request whose import waits for its acknowledgement: the
/// import is undone at once, and the router hears no more of it.
#[test]
fn a_cancellation_undoes_an_unacknowledged_import() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    let kv = long_prefilled(&mut scheduler);
    let before = live_blocks(&mut scheduler);
    run_paused(async {
        let net = Default::default();
        let router = healthy_router(&net).await;
        let prefill = endpoint(&net, "prefill").await;
        let slow = with_buffer(&net, SLOW, 1).await;
        beside(&net, &mut scheduler, native(FRAME), async {
            stream_to(&prefill, 1, ROUTER, ENDLESS, &short).await;
            import_unheard(&slow, &prefill, &kv).await;
            tokens(&router, 5).await;
            cancel_from_router(&router, 2).await;
            let epoch = epoch(&prefill).await;
            other_rows_are_free(&prefill, epoch, &kv).await;
            for _ in 0..2 {
                next_control(&slow).await;
            }
            tokens(&router, 20).await;
        })
        .await;
    });
    assert_eq!(live_blocks(&mut scheduler), before);
}

/// The active stream needs the blocks of an import whose acknowledgement is
/// under way. The prefill node then hears of a success, so the decode node tells
/// the router that the request failed.
#[test]
fn an_import_lost_after_its_acknowledgement_is_reported_to_the_router() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let kv = long_prefilled(&mut cycle_llama_scheduler_for_tests());
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    let before = live_blocks(&mut scheduler);
    // Enough for the import and the stream so far, and no more.
    let budget = before + STEPS + 6;
    scheduler
        .pool_for_tests()
        .set_paged_block_budget(Some(budget));
    run_paused(async {
        let net = Default::default();
        let router = healthy_router(&net).await;
        let prefill = endpoint(&net, "prefill").await;
        let slow = with_buffer(&net, SLOW, 1).await;
        beside(&net, &mut scheduler, native(FRAME), async {
            stream_to(&prefill, 1, ROUTER, 32 * 9, &short).await;
            let ticket = import_unheard(&slow, &prefill, &kv).await;
            let finished = terminal(&router, 1).await;
            assert_eq!(finished.error, None);
            next_control(&slow).await;
            assert!(matches!(
                next_control(&slow).await,
                Control::Status(t, Phase::Imported) if t == ticket
            ));
            let error = ended_within(&router, 2)
                .await
                .error
                .expect("an error result");
            assert!(error.contains("needed the KV blocks"), "{error}");
        })
        .await;
    });
    assert_eq!(live_blocks(&mut scheduler), before);
}

/// Count the lines of `log` with `text`: all, and those at warn.
fn lines(log: &str, text: &str) -> (usize, usize) {
    let found = log.lines().filter(|line| line.contains(text));
    let warned = found.clone().filter(|line| line.contains(" WARN "));
    (found.count(), warned.count())
}

/// One peer can cause a refusal or a failed answer with every frame. The log
/// has them all at debug, and few as warnings.
#[test]
fn a_flood_of_bad_frames_does_not_fill_the_log() {
    const FLOOD: usize = 40;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (log, _collecting) = Log::collect();
    let kv = long_prefilled(&mut cycle_llama_scheduler_for_tests());
    let mut scheduler = cycle_llama_scheduler_for_tests();
    run_paused(async {
        let net = Default::default();
        let peer = with_buffer(&net, "peer", 1 << 10).await;
        let gone = with_buffer(&net, "gone", 1 << 10).await;
        beside(&net, &mut scheduler, native(FRAME), async {
            let epoch = epoch(&peer).await;
            ask(&peer, epoch, 2, &kv, true).await;
            let ticket = granted(&peer).await;
            // The node does not run before this peer is gone.
            for _ in 0..FLOOD {
                let probe = Control::Probe(1).encode().unwrap();
                gone.send("decode", probe).await.unwrap();
            }
            drop(gone);
            for _ in 0..FLOOD {
                let unknown = TransportMessage::Control {
                    operation: "unknown".to_owned(),
                    payload: Vec::new().into(),
                };
                // Not the length that was offered.
                let short = ticket.payload(vec![0].into());
                let read = Control::Read(ticket, String::new()).encode().unwrap();
                // Its error repeats the name.
                let forged = format!("\nWARN forged {}", "x".repeat(1 << 13));
                let forged = TransportMessage::Control {
                    operation: native_handoff::OP.to_owned(),
                    payload: serde_json::json!({ forged: 1 }).to_string().into(),
                };
                for frame in [unknown, short, read, forged] {
                    peer.send("decode", frame).await.unwrap();
                }
            }
            until_taken(&peer).await;
        })
        .await;
    });
    let log = log.text();
    let forged = log.lines().filter(|line| line.contains("WARN forged"));
    let forged: Vec<_> = forged.collect();
    assert_eq!(forged.len(), FLOOD);
    let one_line = |line: &&str| line.contains("invalid native handoff") && line.len() < 2048;
    assert!(forged.iter().all(one_line));
    for (text, expected) in [
        ("invalid native handoff", 2 * FLOOD),
        ("native handoff import refused", FLOOD),
        ("NIXL read rejected", FLOOD),
        ("frame for gone not delivered", FLOOD),
    ] {
        let (all, warned) = lines(&log, text);
        assert_eq!(all, expected, "{text}");
        // The minute of the budget may end during the test.
        assert!(
            warned <= 2 * HANDSHAKE_WARN_PER_WINDOW as usize,
            "{text}: {warned}"
        );
    }
}

/// Wait until the decode node has taken every frame of `peer` so far.
async fn until_taken(peer: &MockTransport) {
    let probe = Control::Probe(1).encode().unwrap();
    peer.send("decode", probe).await.unwrap();
    while !matches!(next_control(peer).await, Control::Capabilities(..)) {}
}

/// A peer that never reads its answers keeps asking.
#[test]
fn repeated_probes_of_an_unreachable_peer_do_not_pause_the_active_stream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    run_paused(async {
        let net = Default::default();
        let router = healthy_router(&net).await;
        let prefill = endpoint(&net, "prefill").await;
        let blocked = with_buffer(&net, "blocked", 1).await;
        beside(&net, &mut scheduler, native(FRAME), async {
            stream_to(&prefill, 1, ROUTER, ENDLESS, &short).await;
            stall("blocked", &prefill).await;
            let start = Instant::now();
            for attempt in 0..50 {
                let probe = Control::Probe(attempt).encode().unwrap();
                blocked.send("decode", probe).await.unwrap();
                tokens(&router, 5).await;
            }
            assert_eq!(start.elapsed(), Duration::ZERO, "the stream waited");
            epoch(&prefill).await;
        })
        .await;
    });
}

/// A sender that cannot hear that its part arrived loses its grant after the
/// deadline, without a pause of the active stream.
#[test]
fn an_unheard_part_acknowledgement_does_not_pause_the_active_stream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    run_paused(async {
        let net = Default::default();
        let router = healthy_router(&net).await;
        let prefill = endpoint(&net, "prefill").await;
        let half = with_buffer(&net, "half", 1).await;
        beside(&net, &mut scheduler, native(SMALL_FRAME), async {
            stream_within(&prefill, 1, ROUTER, ENDLESS, &short, SMALL_FRAME).await;
            let ticket = reserve_parts(&half, &short).await;
            stall("half", &prefill).await;
            let mut parts = split(&short.0, ticket).into_iter();
            let start = Instant::now();
            half.send("decode", parts.next().unwrap()).await.unwrap();
            tokens(&router, 50).await;
            assert_eq!(start.elapsed(), Duration::ZERO, "the stream waited");
            tokio::time::advance(REPLY_LIMIT).await;
            tokens(&router, 5).await;
            assert!(matches!(next_control(&half).await, Control::Probe(0)));
            half.send("decode", parts.next().unwrap()).await.unwrap();
            assert!(matches!(next_control(&half).await, Control::Reject(21)));
        })
        .await;
    });
}

/// One router stopped reading or cannot be reached. Its streams are cancelled,
/// and those of the other one go on without a pause.
#[test]
fn a_lost_router_loses_only_its_own_streams() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    let kv = long_prefilled(&mut scheduler);
    let before = live_blocks(&mut scheduler);
    for unreachable in [false, true] {
        run_paused(async {
            let net = MockRouter::new();
            let router = healthy_router(&net).await;
            let prefill = endpoint(&net, "prefill").await;
            let lost = with_buffer(&net, LOST, 1).await;
            if unreachable {
                net.partition_node(LOST).await;
            } else {
                stall(LOST, &prefill).await;
            }
            beside(&net, &mut scheduler, native(FRAME), async {
                stream_to(&prefill, 1, ROUTER, ENDLESS, &short).await;
                let start = Instant::now();
                for id in [2, 3] {
                    stream_to(&prefill, id, LOST, ENDLESS, &short).await;
                }
                tokens(&router, 50).await;
                assert_eq!(start.elapsed(), Duration::ZERO, "the stream waited");
                if !unreachable {
                    tokio::time::advance(REPLY_LIMIT).await;
                    tokens(&router, 5).await;
                    // It reads again, and hears at once that both have ended.
                    assert!(matches!(next_control(&lost).await, Control::Probe(0)));
                    let mut ended = Vec::new();
                    for _ in 0..2 {
                        let end = soon(&router, next_result(&lost)).await;
                        assert!(end.done && end.error.unwrap().contains("could not deliver"));
                        ended.push(end.request_id);
                    }
                    ended.sort_unstable();
                    assert_eq!(ended, [2, 3]);
                }
                let epoch = epoch(&prefill).await;
                other_rows_are_free(&prefill, epoch, &kv).await;
                tokens(&router, 5).await;
            })
            .await;
            assert!(lost.recv().now_or_never().is_none());
        });
        assert_eq!(live_blocks(&mut scheduler), before);
    }
}

/// A router that reads late gets every token in order, in a few larger frames.
#[test]
fn the_tokens_for_a_slow_router_share_frames() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    run_paused(async {
        let net = Default::default();
        let router = healthy_router(&net).await;
        let prefill = endpoint(&net, "prefill").await;
        let slow = with_buffer(&net, SLOW, 1).await;
        beside(&net, &mut scheduler, native(FRAME), async {
            stall(SLOW, &prefill).await;
            stream_to(&prefill, 2, SLOW, 100, &short).await;
            stream_to(&prefill, 1, ROUTER, ENDLESS, &short).await;
            // The slow one has ended long before this one gets here.
            tokens(&router, 200).await;
            assert!(matches!(next_control(&slow).await, Control::Probe(0)));
            let (mut next, mut frames) = (1, 0);
            loop {
                let result = next_result(&slow).await;
                assert_eq!((result.request_id, result.error), (2, None));
                frames += 1;
                if result.done {
                    assert_eq!(result.generated_tokens, Some(99));
                    break;
                }
                assert_eq!(result.start_sequence, next);
                next += result.tokens.len() as u64;
            }
            assert_eq!((next, frames), (100, 3));
        })
        .await;
    });
}

/// What a stream may hold back is bounded: past it the stream ends with an error
/// that its router gets if it reads again.
#[test]
fn a_stream_past_its_unsent_limit_ends() {
    run_paused(async {
        let net = Default::default();
        let decode = endpoint(&net, "decode").await;
        let slow = with_buffer(&net, SLOW, 1).await;
        stall(SLOW, &decode).await;
        let (tx, rx) = std::sync::mpsc::channel();
        let mut stream = DecodeStream::new(metadata(2, 8).key(), SLOW.to_owned(), rx, None);
        let mut outbox = Outbox::new(Arc::new(decode));
        let id = mlxcel_core::cache::SequenceId::from_raw(1);
        let mut flush = |text: String| {
            let token = GenerateEvent::Token(text, TokenMeta::default());
            tx.send(token).unwrap();
            stream.flush(id, &mut outbox)
        };
        assert!(flush("a".into()));
        assert!(flush("b".repeat(MAX_UNSENT / 2)));
        assert!(!flush("c".repeat(MAX_UNSENT / 2)));
        let read = async {
            next_control(&slow).await;
            terminal(&slow, 2).await
        };
        let ((), ended) = tokio::join!(outbox.drain(), read);
        assert!(ended.error.unwrap().contains("too slowly"));
    });
}

/// A stop while an acknowledgement is under way. Inside the drain the row still
/// runs to its end. At the bound the router hears that the request ended.
#[test]
fn a_stop_keeps_an_import_that_is_being_acknowledged() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    prefilled(&mut scheduler);
    let kv = long_prefilled(&mut scheduler);
    let before = live_blocks(&mut scheduler);
    for drain in [LONG_DRAIN, Duration::ZERO] {
        run_paused(async {
            let net = Default::default();
            let router = healthy_router(&net).await;
            let filler = endpoint(&net, "filler").await;
            let slow = with_buffer(&net, SLOW, 1).await;
            let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
            decode.native = Some(native(FRAME));
            let shutdown = RoleShutdown {
                drain,
                ..Default::default()
            };
            let peers = async {
                let ticket = import_unheard(&slow, &filler, &kv).await;
                shutdown.stop.cancel();
                let start = Instant::now();
                if drain.is_zero() {
                    let ended = ended_within(&router, 2).await;
                    assert!(ended.error.unwrap().contains("shutting down"));
                    return start;
                }
                // The loop has nothing to do but to wait for the delivery.
                tokio::time::sleep(Duration::from_secs(1)).await;
                next_control(&slow).await;
                assert!(matches!(
                    next_control(&slow).await,
                    Control::Status(t, Phase::Imported) if t == ticket
                ));
                let ended = terminal(&router, 2).await;
                assert_eq!((ended.error, ended.generated_tokens), (None, Some(7)));
                start
            };
            let (status, start) = tokio::join!(
                decode.run_decode_role_networked(&mut scheduler, &shutdown),
                peers
            );
            status.expect("a requested stop is not an error");
            assert!(start.elapsed() < Duration::from_secs(5));
        });
        assert_eq!(live_blocks(&mut scheduler), before);
        assert!(!scheduler.decode_handoff_step(), "a row was left active");
    }
}

/// Let `time` pass beside the active streams, in steps in which the sends go on.
async fn pass(time: Duration) {
    let step = Duration::from_millis(100);
    for _ in 0..time.as_millis() / step.as_millis() {
        tokio::time::advance(step).await;
        for _ in 0..3 {
            tokio::task::yield_now().await;
        }
    }
}

/// `what`, or a failure when stream 1 gets many tokens before it. The clock stands
/// still beside an active stream, so a timeout would not end.
async fn soon<T>(router: &MockTransport, what: impl Future<Output = T>) -> T {
    tokio::select! {
        biased;
        what = what => what,
        () = tokens(router, 500) => panic!("it is still waiting"),
    }
}

/// The acknowledgement of an import waits behind tokens for the same node, whose
/// sends are slow or fail late. It is given up in time, and the next import runs.
#[test]
fn an_acknowledgement_behind_slow_results_does_not_hold_the_next_import() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    let kv = long_prefilled(&mut scheduler);
    for (delay, succeed) in [(2900, true), (2300, false)] {
        run_paused(async {
            let net = MockRouter::new();
            let router = healthy_router(&net).await;
            let prefill = endpoint(&net, "prefill").await;
            let slow = with_buffer(&net, SLOW, 64).await;
            beside(&net, &mut scheduler, native(FRAME), async {
                stream_to(&prefill, 1, ROUTER, ENDLESS, &short).await;
                let epoch = epoch(&slow).await;
                ask(&slow, epoch, 2, &kv, true).await;
                let ticket = granted(&slow).await;
                net.slow_sends(SLOW, Duration::from_millis(delay), succeed);
                for id in [3, 4] {
                    stream_to(&prefill, id, SLOW, ENDLESS, &short).await;
                }
                send_kv(&slow, ticket, &kv).await;
                tokens(&router, 100).await;
                pass(REPLY_LIMIT + Duration::from_millis(200)).await;
                soon(&router, stream_to(&prefill, 5, OTHER, ENDLESS, &short)).await;
            })
            .await;
        });
    }
}

/// Requests that ended before the stop keep the drain open until their last
/// frames were delivered.
#[test]
fn a_stop_delivers_the_streams_that_have_ended() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    run_paused(async {
        let net = MockRouter::new();
        let router = healthy_router(&net).await;
        let prefill = endpoint(&net, "prefill").await;
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native(FRAME));
        let shutdown = RoleShutdown {
            drain: LONG_DRAIN,
            ..Default::default()
        };
        let peers = async {
            net.slow_sends(ROUTER, Duration::from_secs(2), true);
            for id in 0..ROWS {
                stream_to(&prefill, id, ROUTER, 5, &short).await;
            }
            shutdown.stop.cancel();
            let mut ended = 0;
            while ended < ROWS {
                let result = next_result(&router).await;
                assert_eq!(result.error, None);
                ended += u64::from(result.done);
            }
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            async {
                tokio::time::timeout(LONG_DRAIN, peers)
                    .await
                    .expect("all have ended")
            },
        );
        status.expect("a requested stop is not an error");
    });
}

/// The tokens of a stream do not fit into the queue of its router, but its small
/// last frame would. The request must not look complete.
#[test]
fn a_stream_with_a_lost_frame_does_not_look_complete() {
    run_paused(async {
        let net = MockRouter::new();
        let decode = Arc::new(endpoint(&net, "decode").await);
        let _full = with_buffer(&net, "full", 1).await;
        stall("full", &decode).await;
        let (tx, rx) = std::sync::mpsc::channel();
        let mut stream = DecodeStream::new(metadata(2, 8).key(), "full".to_owned(), rx, None);
        let mut outbox = Outbox::new(decode);
        let filler = |size: usize| {
            Ok(TransportMessage::Control {
                operation: "filler".to_owned(),
                payload: vec![0; size].into(),
            })
        };
        // Leaves about 10 KiB of the 4 MiB.
        for size in [2 << 20, (2 << 20) - (10 << 10)] {
            assert!(outbox.push("full", After::Answer, filler(size)));
        }
        let id = mlxcel_core::cache::SequenceId::from_raw(1);
        let text = GenerateEvent::Token("a".repeat(20 << 10), TokenMeta::default());
        tx.send(text).unwrap();
        let done = GenerationResult {
            text: String::new(),
            prompt_tokens: 4,
            completion_tokens: 1,
            generation_time_ms: 0,
            prompt_eval_ms: 0,
            generation_only_ms: 0,
            decode_window_tokens: None,
            finish_reason: "stop".to_owned(),
            ran_to_end: true,
            stop_kind: StopKind::Eos,
            logprobs: None,
            cached_tokens: 0,
            generated_token_ids: Vec::new(),
            structured_output: None,
            speculative: None,
        };
        tx.send(GenerateEvent::Done(done)).unwrap();
        assert!(!stream.flush(id, &mut outbox));
        assert!(outbox.is_lost(After::Stream(id, stream.request)));
        assert!(!outbox.has_results(), "an end was queued");
    });
}

/// The bytes of an import stay charged until its acknowledgement was delivered.
/// A reservation that needs them waits meanwhile, and is not refused.
#[test]
fn a_reservation_waits_for_the_bytes_of_an_unacknowledged_import() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    let kv = long_prefilled(&mut scheduler);
    run_paused(async {
        let net = Default::default();
        let router = healthy_router(&net).await;
        let prefill = endpoint(&net, "prefill").await;
        let late = endpoint(&net, "late").await;
        let slow = with_buffer(&net, "slow", 1).await;
        beside(&net, &mut scheduler, budget(1, &kv), async {
            stream_to(&prefill, 1, ROUTER, ENDLESS, &short).await;
            import_unheard(&slow, &prefill, &kv).await;
            let epoch = epoch(&prefill).await;
            ask(&late, epoch, 3, &kv, true).await;
            assert!(silent(&late, &prefill).await, "it was answered too early");
            for _ in 0..2 {
                next_control(&slow).await;
            }
            soon_granted(&router, &late).await;
        })
        .await;
    });
}

async fn soon_granted(router: &MockTransport, peer: &MockTransport) -> Ticket {
    let mut frames = 0;
    loop {
        if let Some(message) = peer.recv().now_or_never() {
            let Control::Status(ticket, Phase::Reserved) =
                Control::decode(message.unwrap().1).unwrap()
            else {
                panic!("expected a grant")
            };
            return ticket;
        }
        next_result(router).await;
        frames += 1;
        assert!(frames < 500, "it still waits");
    }
}

/// Get a grant for each of `ids`.
async fn grants_for(peer: &MockTransport, epoch: u128, ids: &[u64], kv: &Prefilled) -> Vec<Ticket> {
    let mut tickets = Vec::new();
    for id in ids {
        ask(peer, epoch, *id, kv, true).await;
        tickets.push(granted(peer).await);
    }
    tickets
}

/// Two nodes on one host and one on another wait behind an import whose peer does
/// not listen, `had_a_turn` if the first of them was imported before that. Returns
/// the order in which the last two are imported.
fn order_of_imports(had_a_turn: bool) -> [&'static str; 2] {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = long_prefilled(&mut scheduler);
    let mut order = ["same host", "other host"];
    run_paused(async {
        let net = Default::default();
        let router = healthy_router(&net).await;
        let first = endpoint(&net, &on_host(1)).await;
        let second = endpoint(&net, &on_host(2)).await;
        let other = endpoint(&net, "10.0.0.2:1").await;
        let deaf = with_buffer(&net, "10.0.0.3:1", 1).await;
        beside(&net, &mut scheduler, native(FRAME), async {
            let imported =
                |ticket| move |c| matches!(c, Control::Status(t, Phase::Imported) if t == ticket);
            let epoch = epoch(&first).await;
            let mut tickets = Vec::new();
            for (id, peer) in (3..).zip([&first, &second, &other]) {
                tickets.extend(grants_for(peer, epoch, &[id], &kv).await);
            }
            if had_a_turn {
                send_kv(&first, tickets[0], &kv).await;
                assert!(imported(tickets[0])(next_control(&first).await));
            }
            import_unheard(&deaf, &router, &kv).await;
            if !had_a_turn {
                send_kv(&first, tickets[0], &kv).await;
            }
            send_kv(&second, tickets[1], &kv).await;
            send_kv(&other, tickets[2], &kv).await;
            tokio::select! {
                biased;
                control = next_control(&second) => {
                    assert!(imported(tickets[1])(control));
                    assert!(imported(tickets[2])(next_control(&other).await));
                }
                control = next_control(&other) => {
                    assert!(imported(tickets[2])(control));
                    assert!(second.recv().now_or_never().is_none(), "both at once");
                    assert!(imported(tickets[1])(next_control(&second).await));
                    order.reverse();
                }
            }
        })
        .await;
    });
    order
}

/// The payloads of three nodes wait, two of them on one host. The node on the
/// other host does not wait for both.
#[test]
fn hosts_take_turns_with_their_imports() {
    assert_eq!(order_of_imports(false), ["other host", "same host"]);
}

/// A host that had its turn before does not wait for one that is new and sent its
/// payload later. Many new ones could otherwise delay it for long.
#[test]
fn a_new_host_does_not_overtake_an_earlier_payload() {
    assert_eq!(order_of_imports(true), ["same host", "other host"]);
}

/// A node sends three payloads and stops reading. The next node on its host waits
/// for the acknowledgement of the first one only.
#[test]
fn a_peer_that_stops_reading_loses_its_other_imports() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = long_prefilled(&mut scheduler);
    let before = live_blocks(&mut scheduler);
    run_paused(async {
        let net = Default::default();
        let router = healthy_router(&net).await;
        let deaf = with_buffer(&net, &on_host(1), 1).await;
        let next = endpoint(&net, &on_host(2)).await;
        beside(&net, &mut scheduler, native(FRAME), async {
            let epoch = epoch(&deaf).await;
            let lost = grants_for(&deaf, epoch, &[2, 3, 4], &kv).await;
            let ticket = grants_for(&next, epoch, &[5], &kv).await[0];
            stall(&on_host(1), &router).await;
            let start = Instant::now();
            for ticket in lost {
                send_kv(&deaf, ticket, &kv).await;
            }
            send_kv(&next, ticket, &kv).await;
            assert!(matches!(
                next_control(&next).await,
                Control::Status(t, Phase::Imported) if t == ticket
            ));
            let waited = start.elapsed();
            assert!(waited < REPLY_LIMIT + Duration::from_secs(1), "{waited:?}");
            // If it reads again, it hears that the other two have ended.
            assert!(matches!(next_control(&deaf).await, Control::Probe(0)));
            for id in [3, 4] {
                assert!(matches!(next_control(&deaf).await, Control::Reject(a) if a == id));
            }
            assert_eq!(terminal(&router, 5).await.error, None);
        })
        .await;
    });
    assert_eq!(live_blocks(&mut scheduler), before);
}
