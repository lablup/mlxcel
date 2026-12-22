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
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use mlxcel_core::generate::SamplingConfig;
use mlxcel_core::sampling_row_step::AcceptedFeedback;
use tokio_util::sync::CancellationToken;

use super::role_shutdown::RoleShutdown;
use super::{Control, Phase, ResultFrame, ServingCoordinator, native_handoff};
use crate::distributed::disaggregated::handoff_impl::{handoff_payload, send_handoff_payload};
use crate::distributed::disaggregated::nixl::Policy;
use crate::distributed::disaggregated::serving::ServingMode;
use crate::distributed::disaggregated::serving_protocol::{
    CANCEL_REQUEST, DecodeMetaFrame, PrefillRequestFrame, control_parts, sampling_to_serializable,
};
use crate::distributed::mock_transport::{MockRouter, MockTransport, MockTransportConfig};
use crate::distributed::transport::{Transport, TransportMessage};
use crate::server::batch::BatchScheduler;
use crate::server::batch::scheduler::cycle_llama_scheduler_for_tests;

/// A budget no test decodes to the end: the model never emits a stop token.
const ENDLESS: u64 = 1_000_000;
/// Longer than any test runs, so a loop that waits for it fails the watchdog.
const LONG_DRAIN: Duration = Duration::from_secs(300);
const WATCHDOG: Duration = Duration::from_secs(60);

async fn endpoint(router: &MockRouter, name: &str) -> MockTransport {
    MockTransport::new(name.to_owned(), router.clone(), Default::default()).await
}

async fn node(router: &MockRouter, mode: ServingMode, name: &str) -> ServingCoordinator {
    ServingCoordinator::new(mode, Box::new(endpoint(router, name).await), "decode")
}

fn metadata(request_id: u64, max_tokens: u64) -> DecodeMetaFrame {
    DecodeMetaFrame {
        request_id,
        max_tokens,
        sampling: sampling_to_serializable(&SamplingConfig::greedy()),
        reply_to: "router".to_owned(),
    }
}

/// The KV a prefill node would hand off for a short prompt.
fn prefilled(scheduler: &mut BatchScheduler) -> (Vec<u8>, Option<AcceptedFeedback>) {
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
        )
        .expect("prefill the handoff")
        .expect("the model never stops at its first token")
}

/// A valid reservation for a payload that never follows.
fn reserve(
    request: native_handoff::Request,
    attempt: u128,
    receiver_epoch: u128,
    model_layout: [u8; 32],
) -> Control {
    let metadata = serde_json::to_string(&native_handoff::Header {
        meta: metadata(request.id, 8),
        feedback: None,
    })
    .expect("encode the metadata");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("a clock after 1970");
    let offer = native_handoff::Offer {
        request,
        attempt,
        receiver_epoch,
        version: 1,
        profile: None,
        model_layout,
        prompt_tokens: 4,
        payload_bytes: 64,
        payload_digest: [0; 32],
        metadata_digest: *blake3::hash(metadata.as_bytes()).as_bytes(),
        expires_ms: now.as_millis() as u64 + 50_000,
    };
    Control::Reserve(offer, metadata)
}

async fn next_result(router: &MockTransport) -> ResultFrame {
    let (_, message) = router.recv().await.expect("a result frame");
    let (_, payload) = control_parts(message).expect("results are control frames");
    ResultFrame::decode(&payload).expect("decode the result")
}

/// Read results until `request_id` ends, and return its terminal frame.
async fn terminal(router: &MockTransport, request_id: u64) -> ResultFrame {
    loop {
        let result = next_result(router).await;
        if result.done && result.request_id == request_id {
            return result;
        }
    }
}

async fn next_control(peer: &MockTransport) -> Control {
    Control::decode(peer.recv().await.expect("a control frame").1).expect("a handoff control")
}

fn run<T>(test: impl Future<Output = T>) -> T {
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
        let router = endpoint(&net, "router").await;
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
            let router = endpoint(&net, "router").await;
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
        let router = endpoint(&net, "router").await;
        let prefill = endpoint(&net, "prefill").await;
        let waiting = endpoint(&net, "waiting").await;
        let layout = [7; 32];
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native_handoff::Endpoint {
            layout,
            max_frame: 64 << 20,
            policy: Policy::Tcp,
        });
        let shutdown = RoleShutdown {
            stop: CancellationToken::new(),
            drain: LONG_DRAIN,
        };
        let request = |id| native_handoff::Request {
            router_epoch: 9,
            id,
            tenant: *blake3::hash(b"router").as_bytes(),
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
            }
            .send(
                &prefill,
                "decode",
                &mut native_handoff::Inbox::new(),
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
                    reserve(request(2), 21, epoch, layout).encode().unwrap(),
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
        let router = endpoint(&net, "router").await;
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
        let stop = CancellationToken::new();
        let request = |request_id| {
            PrefillRequestFrame {
                request_id,
                prompt_tokens: vec![1, 2, 3, 4],
                sampling: sampling_to_serializable(&SamplingConfig::greedy()),
                max_tokens: 8,
                reply_to: "router".to_owned(),
                decode_target: None,
            }
            .encode()
            .unwrap()
        };
        router.send("prefill", request(1)).await.unwrap();
        let peers = async {
            let first = next_result(&router).await;
            assert_eq!((first.request_id, first.error), (1, None));
            assert!(!first.done);
            router.send("prefill", request(2)).await.unwrap();
            stop.cancel();
            let (_, payload) = control_parts(decode.recv().await.unwrap().1).unwrap();
            assert_eq!(DecodeMetaFrame::decode(&payload).unwrap().request_id, 1);
            handoff_payload(decode.recv().await.unwrap().1).expect("the KV follows its metadata");
            let refused = next_result(&router).await;
            assert_eq!(refused.request_id, 2);
            assert!(refused.done && refused.error.unwrap().contains("shutting down"));
        };
        let (status, ()) = tokio::join!(
            prefill.run_prefill_role_networked(&mut scheduler, &stop),
            peers
        );
        status.expect("a requested stop is not an error");
    });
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
            .run_prefill_role_networked(&mut scheduler, &shutdown.stop)
            .await
            .unwrap();
    });
}
