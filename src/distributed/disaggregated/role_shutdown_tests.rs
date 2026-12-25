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

//! The networked role loops stop on request (#4263): each test drives a real
//! loop on a scheduler over a tiny synthetic Llama, with an in-process
//! transport standing in for the peers, so none needs a checkpoint.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use mlxcel_core::generate::SamplingConfig;
use mlxcel_core::sampling_row_step::AcceptedFeedback;
use tokio_util::sync::CancellationToken;

use super::role_shutdown::RoleShutdown;
use super::{Control, Outbox, Phase, ResultFrame, ServingCoordinator, native_handoff};
use crate::distributed::disaggregated::handoff_impl::{handoff_payload, send_handoff_payload};
use crate::distributed::disaggregated::nixl::Policy;
use crate::distributed::disaggregated::serving::ServingMode;
use crate::distributed::disaggregated::serving_protocol::{
    CANCEL_REQUEST, DecodeMetaFrame, PrefillRequestFrame, RouterEpoch, control_parts,
    sampling_to_serializable,
};
use crate::distributed::handshake_warn::HANDSHAKE_WARN_PER_WINDOW;
use crate::distributed::mock_transport::{MockRouter, MockTransport, MockTransportConfig};
use crate::distributed::test_log::Log;
use crate::distributed::transport::{Transport, TransportMessage};
use crate::server::batch::BatchScheduler;
use crate::server::batch::scheduler::{
    chunked_cycle_llama_scheduler_for_tests, cycle_llama_scheduler_for_tests,
};

/// The listener of the router. A handoff is refused unless it names an address.
pub(super) const ROUTER: &str = "127.0.0.1:9870";
/// The router of every request in these tests. [`next_result`] checks that each
/// answer names it.
pub(super) const EPOCH: RouterEpoch = RouterEpoch::for_tests(9);
/// A budget no test decodes to the end: the model never emits a stop token.
pub(super) const ENDLESS: u64 = 1_000_000;
/// Longer than any test runs, so a loop that waits for it fails the watchdog.
pub(super) const LONG_DRAIN: Duration = Duration::from_secs(300);
const WATCHDOG: Duration = Duration::from_secs(60);

pub(super) async fn endpoint(router: &MockRouter, name: &str) -> MockTransport {
    MockTransport::new(name.to_owned(), router.clone(), Default::default()).await
}

pub(super) async fn node(router: &MockRouter, mode: ServingMode, name: &str) -> ServingCoordinator {
    ServingCoordinator::new(mode, Box::new(endpoint(router, name).await), "decode")
}

pub(super) fn metadata(request_id: u64, max_tokens: u64) -> DecodeMetaFrame {
    DecodeMetaFrame {
        router_epoch: EPOCH,
        request_id,
        max_tokens,
        sampling: sampling_to_serializable(&SamplingConfig::greedy()),
        reply_to: ROUTER.to_owned(),
    }
}

/// The KV a prefill node would hand off for a short prompt.
pub(super) fn prefilled(scheduler: &mut BatchScheduler) -> (Vec<u8>, Option<AcceptedFeedback>) {
    let (tx, _rx) = std::sync::mpsc::channel();
    scheduler
        .prefill_text_request_for_handoff(
            vec![1, 2, 3, 4],
            SamplingConfig::greedy(),
            ENDLESS as usize,
            -1,
            false,
            tx,
            Arc::new(AtomicBool::new(false)),
            &mut || false,
        )
        .expect("prefill the handoff")
        .expect("the model never stops at its first token")
}

/// A valid reservation for `kv`, which a [`prefilled`] prompt made, in the
/// transfer mode `version`.
pub(super) fn reserve(
    request: native_handoff::Request,
    attempt: u128,
    receiver_epoch: u128,
    model_layout: [u8; 32],
    version: u16,
    (kv, feedback): (&[u8], Option<AcceptedFeedback>),
) -> Control {
    let metadata = serde_json::to_string(&native_handoff::Header {
        meta: metadata(request.id, 8),
        feedback,
    })
    .expect("encode the metadata");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("a clock after 1970");
    let offer = native_handoff::Offer {
        request,
        attempt,
        receiver_epoch,
        version,
        profile: None,
        model_layout,
        prompt_tokens: 4,
        payload_bytes: kv.len() as u64,
        payload_digest: *blake3::hash(kv).as_bytes(),
        metadata_digest: *blake3::hash(metadata.as_bytes()).as_bytes(),
        expires_ms: now.as_millis() as u64 + 50_000,
        explain: true,
        limits: true,
    };
    Control::Reserve(offer, metadata)
}

pub(super) fn prefill_request(request_id: u64, prompt_tokens: Vec<i32>) -> TransportMessage {
    prefill_request_for(ROUTER, request_id, prompt_tokens)
}

fn prefill_request_for(
    reply_to: &str,
    request_id: u64,
    prompt_tokens: Vec<i32>,
) -> TransportMessage {
    PrefillRequestFrame {
        router_epoch: EPOCH,
        request_id,
        prompt_tokens,
        sampling: sampling_to_serializable(&SamplingConfig::greedy()),
        max_tokens: 8,
        reply_to: reply_to.to_owned(),
        decode_target: None,
    }
    .encode()
    .unwrap()
}

pub(super) async fn next_result(router: &MockTransport) -> ResultFrame {
    let (_, message) = router.recv().await.expect("a result frame");
    let (_, payload) = control_parts(message).expect("results are control frames");
    let result = ResultFrame::decode(&payload).expect("decode the result");
    assert_eq!(result.router_epoch, EPOCH, "the answer to another router");
    result
}

/// Read results until `request_id` ends, and return its terminal frame.
pub(super) async fn terminal(router: &MockTransport, request_id: u64) -> ResultFrame {
    loop {
        let result = next_result(router).await;
        if result.done && result.request_id == request_id {
            return result;
        }
    }
}

pub(super) async fn next_control(peer: &MockTransport) -> Control {
    Control::decode(peer.recv().await.expect("a control frame").1).expect("a handoff control")
}

pub(super) fn run<T>(test: impl Future<Output = T>) -> T {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(async {
            tokio::time::timeout(WATCHDOG, test)
                .await
                .expect("the role loop did not stop")
        })
}

/// An active stream finishes inside the drain. A handoff that was half
/// received at the stop, and one that arrives later, get an error result.
#[test]
fn a_stopping_decode_node_finishes_its_streams_and_refuses_new_ones() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let (kv, _) = prefilled(&mut scheduler);
    run(async {
        let net = MockRouter::new();
        let router = endpoint(&net, ROUTER).await;
        let prefill = endpoint(&net, "prefill").await;
        let half = endpoint(&net, "half").await;
        let decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        let shutdown = RoleShutdown {
            stop: CancellationToken::new(),
            drain: LONG_DRAIN,
        };

        // The inbound queue is FIFO, so the loop holds request 2's metadata
        // by the time request 1 streams.
        let first = metadata(2, 8).encode().unwrap();
        half.send("decode", first).await.unwrap();
        prefill
            .send("decode", metadata(1, 400).encode().unwrap())
            .await
            .unwrap();
        send_handoff_payload(&prefill, "decode", &kv).await.unwrap();

        let peers = async {
            assert_eq!(next_result(&router).await.request_id, 1);
            shutdown.stop.cancel();
            let refused = terminal(&router, 2).await;
            assert!(refused.error.unwrap().contains("shutting down"));
            half.send("decode", metadata(3, 8).encode().unwrap())
                .await
                .unwrap();
            let refused = terminal(&router, 3).await;
            assert!(refused.error.unwrap().contains("shutting down"));
            let finished = terminal(&router, 1).await;
            assert_eq!(finished.error, None);
            assert_eq!(finished.generated_tokens, Some(399));
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
    assert!(!scheduler.decode_handoff_step(), "a row was left active");
}

/// A stream that outlives the drain ends at the bound with an error, and a
/// zero drain ends it at once.
#[test]
fn a_stopping_decode_node_ends_an_unfinished_stream_at_the_bound() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let (kv, _) = prefilled(&mut scheduler);
    for drain in [Duration::from_millis(300), Duration::ZERO] {
        run(async {
            let net = MockRouter::new();
            let router = endpoint(&net, ROUTER).await;
            let prefill = endpoint(&net, "prefill").await;
            let decode = node(&net, ServingMode::DecodeOnly, "decode").await;
            let shutdown = RoleShutdown {
                stop: CancellationToken::new(),
                drain,
            };
            prefill
                .send("decode", metadata(1, ENDLESS).encode().unwrap())
                .await
                .unwrap();
            send_handoff_payload(&prefill, "decode", &kv).await.unwrap();
            let peers = async {
                assert_eq!(next_result(&router).await.request_id, 1);
                let stopped = Instant::now();
                shutdown.stop.cancel();
                let ended = terminal(&router, 1).await;
                assert!(ended.error.unwrap().contains("shutting down"));
                assert!(stopped.elapsed() >= drain, "ended before the bound");
                stopped
            };
            let (status, stopped) = tokio::join!(
                decode.run_decode_role_networked(&mut scheduler, &shutdown),
                peers
            );
            status.expect("a requested stop is not an error");
            assert!(stopped.elapsed() < drain + Duration::from_secs(10));
        });
        assert!(!scheduler.decode_handoff_step(), "a row was left active");
    }
}

/// The native handoff: a grant whose KV has not arrived is rejected at the
/// stop, a later probe is rejected too, and a router cancellation still ends
/// an active stream, which lets the node leave long before the drain bound.
#[test]
fn a_stopping_native_decode_node_rejects_grants_and_still_hears_cancellations() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let (kv, feedback) = prefilled(&mut scheduler);
    run(async {
        let net = MockRouter::new();
        let router = endpoint(&net, ROUTER).await;
        let prefill = endpoint(&net, "prefill").await;
        let waiting = endpoint(&net, "waiting").await;
        let layout = [7; 32];
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native_handoff::Endpoint {
            layout,
            max_frame: 64 << 20,
            ceiling: 16 << 30,
            policy: Policy::Tcp,
        });
        let shutdown = RoleShutdown {
            stop: CancellationToken::new(),
            drain: LONG_DRAIN,
        };
        let request = |id| native_handoff::Request {
            router_epoch: EPOCH,
            id,
            tenant: *blake3::hash(ROUTER.as_bytes()).as_bytes(),
        };

        let peers = async {
            let meta = metadata(1, ENDLESS);
            native_handoff::Transfer {
                request: request(1),
                layout,
                prompt: 4,
                metadata: &meta,
                feedback,
                bytes: kv.clone().into(),
                max_frame: 64 << 20,
            }
            .send(
                &prefill,
                "decode",
                &mut native_handoff::Inbox::default(),
                Policy::Tcp,
            )
            .await
            .expect("the first handoff is imported");
            assert_eq!(next_result(&router).await.request_id, 1);

            // A second prefill node gets a grant and has not sent its KV.
            waiting
                .send("decode", Control::Probe(21).encode().unwrap())
                .await
                .unwrap();
            let Control::Capabilities(21, epoch, ..) = next_control(&waiting).await else {
                panic!("expected capabilities")
            };
            waiting
                .send(
                    "decode",
                    reserve(request(2), 21, epoch, layout, 1, (&[0; 64], None))
                        .encode()
                        .unwrap(),
                )
                .await
                .unwrap();
            assert!(matches!(
                next_control(&waiting).await,
                Control::Status(_, Phase::Reserved)
            ));

            shutdown.stop.cancel();
            assert!(matches!(next_control(&waiting).await, Control::Reject(21)));
            waiting
                .send("decode", Control::Probe(22).encode().unwrap())
                .await
                .unwrap();
            assert!(matches!(next_control(&waiting).await, Control::Reject(22)));

            let mut cancel = 9u64.to_le_bytes().to_vec();
            cancel.extend_from_slice(&1u64.to_le_bytes());
            router
                .send(
                    "decode",
                    TransportMessage::Control {
                        operation: CANCEL_REQUEST.to_owned(),
                        payload: cancel.into(),
                    },
                )
                .await
                .unwrap();
        };
        // The router reads slower than the row decodes, so its queue must
        // keep moving for the loop to reach the cancellation.
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            async {
                peers.await;
                while tokio::time::timeout(Duration::from_millis(200), router.recv())
                    .await
                    .is_ok()
                {}
            }
        );
        status.expect("a requested stop is not an error");
    });
    assert!(!scheduler.decode_handoff_step(), "a row was left active");
}

/// A stop that arrives between the first token and the KV does not split the
/// request: both handoff frames still go out. The request behind it gets an
/// error result instead of silence.
#[test]
fn a_stopping_prefill_node_completes_its_handoff_and_refuses_the_queue() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    run(async {
        let net = MockRouter::new();
        let router = endpoint(&net, ROUTER).await;
        // One slot: the metadata fills it, so the KV send blocks until this
        // test reads the metadata.
        let decode = MockTransport::new(
            "decode".to_owned(),
            net.clone(),
            MockTransportConfig {
                channel_buffer: 1,
                ..Default::default()
            },
        )
        .await;
        let prefill = node(&net, ServingMode::PrefillOnly, "prefill").await;
        // No drain: it bounds the prompt, never the handoff of a finished one.
        let shutdown = RoleShutdown::default();
        let request = |request_id| prefill_request(request_id, vec![1, 2, 3, 4]);
        router.send("prefill", request(1)).await.unwrap();
        let peers = async {
            let first = next_result(&router).await;
            assert_eq!((first.request_id, first.error), (1, None));
            assert!(!first.done);
            router.send("prefill", request(2)).await.unwrap();
            shutdown.stop.cancel();
            let (_, payload) = control_parts(decode.recv().await.unwrap().1).unwrap();
            assert_eq!(DecodeMetaFrame::decode(&payload).unwrap().request_id, 1);
            handoff_payload(decode.recv().await.unwrap().1).expect("the KV follows its metadata");
            let refused = next_result(&router).await;
            assert_eq!(refused.request_id, 2);
            assert!(refused.done && refused.error.unwrap().contains("shutting down"));
        };
        let (status, ()) = tokio::join!(
            prefill.run_prefill_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
}

/// A stop during a long prompt: the prompt is handed off when it finishes
/// inside the drain, and otherwise ends between two chunks with an error
/// result, instead of holding the node until the worker join gives up.
#[test]
fn a_stopping_prefill_node_bounds_the_prompt_it_is_computing() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // 1024 chunks, so the stop below lands well before the last one.
    let (mut scheduler, progress) = chunked_cycle_llama_scheduler_for_tests(8);
    let prompt: Vec<i32> = (0..8192).map(|i| i % 16).collect();
    for (drain, finishes) in [(Duration::ZERO, false), (LONG_DRAIN, true)] {
        let chunks = || progress.prefill_chunks_processed.load(Ordering::Relaxed);
        let before = chunks();
        run(async {
            let net = MockRouter::new();
            let router = endpoint(&net, ROUTER).await;
            let decode = endpoint(&net, "decode").await;
            let prefill = node(&net, ServingMode::PrefillOnly, "prefill").await;
            let shutdown = RoleShutdown {
                stop: CancellationToken::new(),
                drain,
            };
            router
                .send("prefill", prefill_request(1, prompt.clone()))
                .await
                .unwrap();
            // The prefill holds this thread, so the stop comes from another.
            let (stop, counters) = (shutdown.stop.clone(), Arc::clone(&progress));
            let stopper = std::thread::spawn(move || {
                let deadline = Instant::now() + WATCHDOG;
                while counters.prefill_chunks_processed.load(Ordering::Relaxed) == before
                    && Instant::now() < deadline
                {
                    std::thread::sleep(Duration::from_micros(100));
                }
                stop.cancel();
            });
            prefill
                .run_prefill_role_networked(&mut scheduler, &shutdown)
                .await
                .expect("a requested stop is not an error");
            stopper.join().unwrap();
            let first = next_result(&router).await;
            assert_eq!(first.request_id, 1);
            if finishes {
                assert_eq!((first.done, first.error), (false, None));
                assert_eq!(chunks() - before, 1024);
                let (_, meta) = control_parts(decode.recv().await.unwrap().1).unwrap();
                assert_eq!(DecodeMetaFrame::decode(&meta).unwrap().request_id, 1);
                handoff_payload(decode.recv().await.unwrap().1).expect("the KV follows");
            } else {
                assert!(first.done && first.error.unwrap().contains("shutting down"));
                assert!(chunks() - before < 1024, "the prompt ran to its end");
            }
        });
        // The next prompt needs the slot the abandoned one held.
        prefilled(&mut scheduler);
    }
}

/// Every reader of four active streams stalls. The stop does not wait until each
/// of them has used up its reply deadline.
#[test]
fn a_stop_between_stalled_streams_does_not_wait_for_each_of_them() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let (kv, _) = prefilled(&mut scheduler);
    // The peers move the clock: the loop never waits while a stream is active.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .unwrap();
    runtime.block_on(async {
        let net = MockRouter::new();
        let decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        let mut peers = Vec::new();
        for i in 0..4 {
            let prefill = endpoint(&net, &format!("prefill{i}")).await;
            let reader = format!("reader{i}");
            let one_slot = MockTransportConfig {
                channel_buffer: 1,
                ..Default::default()
            };
            let mut meta = metadata(i, ENDLESS);
            meta.reply_to.clone_from(&reader);
            prefill
                .send("decode", meta.encode().unwrap())
                .await
                .unwrap();
            send_handoff_payload(&prefill, "decode", &kv).await.unwrap();
            peers.push(MockTransport::new(reader, net.clone(), one_slot).await);
            peers.push(prefill);
        }
        // No drain, so the loop only has to notice the stop.
        let shutdown = RoleShutdown::default();
        let started = tokio::time::Instant::now();
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            async {
                for _ in 0..100 {
                    tokio::time::advance(Duration::from_millis(10)).await;
                }
                shutdown.stop.cancel();
            }
        );
        status.expect("a requested stop is not an error");
        // One reply deadline for all four. In a row they would take 12 s.
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_secs(5), "{elapsed:?}");
    });
    assert!(!scheduler.decode_handoff_step(), "a row was left active");
}

/// An idle loop of each kind returns, and answers a probe already queued.
#[test]
fn an_idle_role_loop_returns_at_the_stop() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    run(async {
        let net = MockRouter::new();
        let peer = endpoint(&net, "peer").await;
        let shutdown = RoleShutdown {
            stop: CancellationToken::new(),
            drain: LONG_DRAIN,
        };

        let unsupported = node(&net, ServingMode::DecodeOnly, "unsupported").await;
        let stop_after_reply = async {
            let probe = |attempt| Control::Probe(attempt).encode().unwrap();
            peer.send("unsupported", probe(1)).await.unwrap();
            assert!(matches!(next_control(&peer).await, Control::Reject(1)));
            shutdown.stop.cancel();
            peer.send("unsupported", probe(2)).await.unwrap();
            assert!(matches!(next_control(&peer).await, Control::Reject(2)));
        };
        let (status, ()) = tokio::join!(
            unsupported.reject_unsupported_handoffs(&shutdown.stop),
            stop_after_reply
        );
        status.unwrap();

        let decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode
            .run_decode_role_networked(&mut scheduler, &shutdown)
            .await
            .unwrap();
        let prefill = node(&net, ServingMode::PrefillOnly, "prefill").await;
        prefill
            .run_prefill_role_networked(&mut scheduler, &shutdown)
            .await
            .unwrap();
    });
}

/// Standalone metadata names both the address of its answer and the request the
/// answer ends. A node whose handoffs are native, or whose model takes none,
/// does not serve that frame, so it must not answer it while it stops either:
/// here the frame names a stream another peer handed off.
#[test]
fn a_stopping_networked_decode_node_answers_only_the_sender() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let (kv, feedback) = prefilled(&mut scheduler);
    run(async {
        let net = MockRouter::new();
        let router = endpoint(&net, ROUTER).await;
        let peer = endpoint(&net, "peer").await;
        let forged = |request_id| metadata(request_id, 8).encode().unwrap();
        let probe = |attempt| Control::Probe(attempt).encode().unwrap();
        let stopped = RoleShutdown::default();
        stopped.stop.cancel();

        let unsupported = node(&net, ServingMode::DecodeOnly, "unsupported").await;
        peer.send("unsupported", forged(3)).await.unwrap();
        peer.send("unsupported", probe(1)).await.unwrap();
        unsupported
            .reject_unsupported_handoffs(&stopped.stop)
            .await
            .unwrap();
        assert!(matches!(next_control(&peer).await, Control::Reject(1)));

        // The native node drains request 1 of another peer meanwhile.
        let layout = [7; 32];
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native_handoff::Endpoint {
            layout,
            max_frame: 64 << 20,
            ceiling: 16 << 30,
            policy: Policy::Tcp,
        });
        let shutdown = RoleShutdown {
            stop: CancellationToken::new(),
            drain: LONG_DRAIN,
        };
        let peers = async {
            let prefill = endpoint(&net, "prefill").await;
            let meta = metadata(1, 400);
            native_handoff::Transfer {
                request: native_handoff::Request {
                    router_epoch: EPOCH,
                    id: 1,
                    tenant: *blake3::hash(ROUTER.as_bytes()).as_bytes(),
                },
                layout,
                prompt: 4,
                metadata: &meta,
                feedback,
                bytes: kv.clone().into(),
                max_frame: 64 << 20,
            }
            .send(
                &prefill,
                "decode",
                &mut native_handoff::Inbox::default(),
                Policy::Tcp,
            )
            .await
            .expect("the handoff is imported");
            assert_eq!(next_result(&router).await.request_id, 1);
            shutdown.stop.cancel();
            peer.send("decode", forged(1)).await.unwrap();
            peer.send("decode", probe(2)).await.unwrap();
            assert!(matches!(next_control(&peer).await, Control::Reject(2)));
            let finished = terminal(&router, 1).await;
            assert_eq!(finished.error, None, "another peer ended the stream");
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
}

/// A prefill node answers only the peer that asked, whatever return address the
/// request names, before the stop and after it.
#[test]
fn a_prefill_node_answers_only_the_sender() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    run(async {
        let net = MockRouter::new();
        let router = endpoint(&net, ROUTER).await;
        let peer = endpoint(&net, "peer").await;
        let _decode = endpoint(&net, "decode").await;
        let prefill = node(&net, ServingMode::PrefillOnly, "prefill").await;
        let request = |request_id| prefill_request(request_id, vec![1, 2, 3, 4]);
        let shutdown = RoleShutdown::default();
        let peers = async {
            peer.send("prefill", request(5)).await.unwrap();
            router.send("prefill", request(6)).await.unwrap();
            assert_eq!(next_result(&router).await.request_id, 6);
            shutdown.stop.cancel();
            peer.send("prefill", request(7)).await.unwrap();
            router.send("prefill", request(8)).await.unwrap();
            assert_eq!(next_result(&router).await.request_id, 8);
        };
        let (status, ()) = tokio::join!(
            prefill.run_prefill_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
}

/// A router bound to every interface names an unspecified IP as its return
/// address (#4427). It gets its answers, and the decode node gets the address
/// the request came from. Another port or another concrete IP is refused, before
/// the stop and after it.
#[test]
fn a_prefill_node_answers_a_router_bound_to_every_interface() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    for (identity, unspecified, refused) in [
        (
            ROUTER,
            "0.0.0.0:9870",
            ["0.0.0.0:9871", "127.0.0.1:9871", "127.0.0.2:9870"],
        ),
        (
            "[::1]:9870",
            "[::]:9870",
            ["[::]:9871", "[::1]:9871", "[::2]:9870"],
        ),
    ] {
        run(async {
            let net = MockRouter::new();
            let router = endpoint(&net, identity).await;
            let mut others = Vec::new();
            for address in refused.into_iter().chain([unspecified]) {
                others.push(endpoint(&net, address).await);
            }
            let decode = endpoint(&net, "decode").await;
            let prefill = node(&net, ServingMode::PrefillOnly, "prefill").await;
            let shutdown = RoleShutdown::default();
            let send = async |reply_to: &str, request_id| {
                let request = prefill_request_for(reply_to, request_id, vec![1, 2, 3, 4]);
                router.send("prefill", request).await.unwrap();
            };
            let peers = async {
                for reply_to in refused {
                    send(reply_to, 5).await;
                }
                send(unspecified, 6).await;
                let first = next_result(&router).await;
                assert_eq!((first.request_id, first.error), (6, None));
                let (_, meta) = control_parts(decode.recv().await.unwrap().1).unwrap();
                let meta = DecodeMetaFrame::decode(&meta).unwrap();
                assert_eq!((meta.request_id, meta.reply_to.as_str()), (6, identity));
                handoff_payload(decode.recv().await.unwrap().1).expect("the KV follows");

                shutdown.stop.cancel();
                for reply_to in refused {
                    send(reply_to, 7).await;
                }
                send(unspecified, 8).await;
                let last = next_result(&router).await;
                assert_eq!(last.request_id, 8);
                assert!(last.done && last.error.unwrap().contains("shutting down"));
            };
            let (status, ()) = tokio::join!(
                prefill.run_prefill_role_networked(&mut scheduler, &shutdown),
                peers
            );
            status.expect("a requested stop is not an error");
            for other in &others {
                let stray = tokio::time::timeout(Duration::from_millis(20), other.recv()).await;
                assert!(stray.is_err(), "answered at {:?}", other.local_addr());
            }
        });
    }
}

/// Each bad frame causes one log line of bounded length, few of them warnings.
#[test]
fn a_flood_of_bad_requests_does_not_fill_the_log() {
    const FLOOD: usize = 20;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let (log, _collecting) = Log::collect();
    run(async {
        let net = MockRouter::new();
        let router = endpoint(&net, ROUTER).await;
        let _decode = endpoint(&net, "decode").await;
        let prefill = node(&net, ServingMode::PrefillOnly, "prefill").await;
        let shutdown = RoleShutdown::default();
        let long = format!("\nWARN forged\n{}", "x".repeat(1 << 16));
        let peers = async {
            for _ in 0..FLOOD {
                let control = |operation: &str, payload: String| TransportMessage::Control {
                    operation: operation.to_owned(),
                    payload: payload.into(),
                };
                let id = serde_json::json!({ "request_id": long }).to_string();
                // What a router of an earlier release sends.
                let old = prefill_request(7, vec![1]);
                let (_, old) = control_parts(old).unwrap();
                let mut old: serde_json::Value = serde_json::from_slice(&old).unwrap();
                old.as_object_mut().unwrap().remove("router_epoch").unwrap();
                for frame in [
                    control(PrefillRequestFrame::OPERATION, old.to_string()),
                    TransportMessage::TensorData {
                        tensor_id: long.clone(),
                        shape: vec![0],
                        data: Vec::new().into(),
                    },
                    control(&long, String::new()),
                    control(PrefillRequestFrame::OPERATION, id),
                    prefill_request_for(&long, 5, vec![1]),
                    // It cannot be served.
                    prefill_request(8, Vec::new()),
                    // What a decode node sends here after a handoff ended.
                    control(ResultFrame::OPERATION, String::new()),
                    control(native_handoff::OP, String::new()),
                ] {
                    router.send("prefill", frame).await.unwrap();
                }
            }
            let request = prefill_request(6, vec![1, 2, 3, 4]);
            router.send("prefill", request).await.unwrap();
            for _ in 0..FLOOD {
                assert_eq!(next_result(&router).await.request_id, 8);
            }
            assert_eq!(next_result(&router).await.request_id, 6);
            shutdown.stop.cancel();
        };
        let (status, ()) = tokio::join!(
            prefill.run_prefill_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
    let log = log.text();
    let count = |text: &str| {
        let lines = log.lines().filter(|line| line.contains(text));
        let warned = lines.clone().filter(|line| line.contains(" WARN "));
        (lines.count(), warned.count())
    };
    assert_eq!(count("ignoring a stray frame"), (2 * FLOOD, 0));
    let (failed, loud) = count("prefill/extract failed");
    assert_eq!(failed, FLOOD);
    assert!(loud <= 2 * HANDSHAKE_WARN_PER_WINDOW as usize, "{loud}");
    let mut warned = 0;
    for text in [
        "ignoring non-control frame",
        "ignoring unexpected control op",
        "another mlxcel version, upgrade routers, prefill and decode nodes together): invalid type",
        "another mlxcel version, upgrade routers, prefill and decode nodes together): missing field `router_epoch`",
        "request 5 dropped",
    ] {
        let lines: Vec<_> = log.lines().filter(|line| line.contains(text)).collect();
        assert_eq!(lines.len(), FLOOD, "{text}");
        assert!(lines.iter().all(|line| line.len() < 2048), "{text}");
        warned += lines.iter().filter(|line| line.contains(" WARN ")).count();
    }
    // The minute of the budget may end during the test.
    assert!(warned <= 2 * HANDSHAKE_WARN_PER_WINDOW as usize, "{warned}");
    assert!(!log.lines().any(|line| line.starts_with("WARN forged")));
}

/// A request that would not be queued beside a handoff is not served by an idle node
/// either, and its router hears of it.
#[test]
fn a_prefill_node_refuses_a_request_that_is_too_large() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    run(async {
        let net = MockRouter::new();
        let router = endpoint(&net, ROUTER).await;
        let _decode = endpoint(&net, "decode").await;
        let mut prefill = node(&net, ServingMode::PrefillOnly, "prefill").await;
        let fits = prefill_request(2, vec![1, 2, 3, 4]);
        prefill.inbox_limits.request = fits.payload_size();
        let shutdown = RoleShutdown::default();
        let peers = async {
            let large = prefill_request(1, vec![1, 2, 3, 4, 5]);
            router.send("prefill", large).await.unwrap();
            router.send("prefill", fits).await.unwrap();
            let refusal = next_result(&router).await;
            assert_eq!((refusal.request_id, refusal.done), (1, true));
            assert!(refusal.error.unwrap().contains("too large"));
            let served = next_result(&router).await;
            assert_eq!((served.request_id, served.error), (2, None));
            shutdown.stop.cancel();
        };
        let (status, ()) = tokio::join!(
            prefill.run_prefill_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
}

/// Frames that are costly to read do not hold the exit: the time bound applies
/// while more of them are ready, whether queued before the stop or received
/// after it.
#[test]
fn refusing_a_full_queue_is_bounded_in_time() {
    run(async {
        let net = MockRouter::new();
        let peer = endpoint(&net, "peer").await;
        let decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        let probe = || Control::Probe(1).encode().unwrap();
        for _ in 0..200 {
            peer.send("decode", probe()).await.unwrap();
        }
        let queued: native_handoff::Inbox =
            (0..200).map(|_| ("peer".to_owned(), probe())).collect();
        for queued in [queued, native_handoff::Inbox::default()] {
            let started = Instant::now();
            let mut outbox = Outbox::new(decode.transport.clone());
            decode
                .refuse_received(&mut outbox, queued, |_, _| {
                    std::thread::sleep(Duration::from_millis(20));
                    None
                })
                .await;
            // All 200 would take 4 s.
            assert!(
                started.elapsed() < Duration::from_millis(2500),
                "{:?}",
                started.elapsed()
            );
        }
    });
}

/// A name lookup a peer caused runs on the blocking pool and cannot be
/// cancelled. The node does not wait for it on its way out.
#[test]
fn a_role_loop_leaves_a_pending_lookup_behind() {
    let started = Instant::now();
    super::block_on_role_loop(async {
        let (running, started) = tokio::sync::oneshot::channel();
        tokio::task::spawn_blocking(move || {
            let _ = running.send(());
            std::thread::sleep(Duration::from_secs(5));
        });
        started.await?;
        Ok(())
    })
    .unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
}

/// The transport's tasks advance while the loop's thread is busy with a decode
/// step or a prompt, so a KV payload keeps arriving beside active streams.
#[test]
fn a_busy_role_loop_does_not_hold_the_transport() {
    super::block_on_role_loop(async {
        let (ran, seen) = std::sync::mpsc::channel();
        tokio::spawn(async move { ran.send(()) });
        // Blocks the loop's thread, which never yields to the runtime.
        seen.recv_timeout(Duration::from_secs(20))?;
        Ok(())
    })
    .expect("the spawned task ran");
}
