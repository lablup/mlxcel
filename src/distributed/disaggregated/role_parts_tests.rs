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

//! Handoffs in several parts through the real role loops (#4304), on the
//! synthetic model and the in-process transport of `role_shutdown_tests`.

use std::sync::atomic::Ordering;
use std::time::Duration;

use tokio_util::sync::CancellationToken;

use super::role_shutdown::RoleShutdown;
use super::role_shutdown_tests::{
    ENDLESS, EPOCH, LONG_DRAIN, ROUTER, endpoint, metadata, next_control, next_result, node,
    prefill_request, prefilled, reserve, run, terminal,
};
use super::{Control, Phase, ResultFrame, control_parts, native_handoff};
use crate::distributed::disaggregated::handoff_parts::{Outgoing, part_payload};
use crate::distributed::disaggregated::nixl::Policy;
use crate::distributed::disaggregated::serving::ServingMode;
use crate::distributed::disaggregated::serving_protocol::PrefillRequestFrame;
use crate::distributed::mock_transport::{MockRouter, MockTransport};
use crate::distributed::transport::{Transport, TransportMessage};
use crate::server::batch::scheduler::{
    chunked_cycle_llama_scheduler_for_tests, cycle_llama_scheduler_for_tests,
};
use mlxcel_core::sampling_row_step::AcceptedFeedback;

const LAYOUT: [u8; 32] = [7; 32];
/// A frame cap the tiny model's KV exceeds several times over.
pub(super) const SMALL_FRAME: usize = 512;

pub(super) type Prefilled = (Vec<u8>, Option<AcceptedFeedback>);

pub(super) fn native(max_frame: usize) -> native_handoff::Endpoint {
    native_handoff::Endpoint {
        layout: LAYOUT,
        max_frame,
        ceiling: 16 << 30,
        policy: Policy::Tcp,
    }
}

pub(super) fn request(id: u64) -> native_handoff::Request {
    native_handoff::Request {
        router_epoch: EPOCH,
        id,
        tenant: *blake3::hash(ROUTER.as_bytes()).as_bytes(),
    }
}

pub(super) fn split(kv: &[u8], ticket: super::Ticket) -> Vec<TransportMessage> {
    let mut outgoing = Outgoing::new(kv.to_vec().into(), Some(part_payload(SMALL_FRAME)));
    std::iter::from_fn(|| outgoing.next(ticket.tag())).collect()
}

/// Hand off `kv` as request 1 with an endless budget, so it stays active.
async fn start_stream(peer: &MockTransport, kv: &Prefilled, max_tokens: u64) {
    start_stream_within(peer, kv, max_tokens, SMALL_FRAME).await;
}

/// [`start_stream`] to a decode node with another frame cap.
pub(super) async fn start_stream_within(
    peer: &MockTransport,
    (kv, feedback): &Prefilled,
    max_tokens: u64,
    max_frame: usize,
) {
    native_handoff::Transfer {
        request: request(1),
        layout: LAYOUT,
        prompt: 4,
        metadata: &metadata(1, max_tokens),
        feedback: *feedback,
        bytes: kv.clone().into(),
        max_frame,
    }
    .send(
        peer,
        "decode",
        &mut native_handoff::Inbox::default(),
        Policy::Tcp,
    )
    .await
    .expect("the handoff is imported");
}

/// Get a grant for request 2, to be sent in parts.
pub(super) async fn reserve_parts(
    peer: &MockTransport,
    (kv, feedback): &Prefilled,
) -> super::Ticket {
    let probe = Control::BulkProbe(
        21,
        crate::distributed::disaggregated::nixl::Profile::Host,
        kv.len() as u64,
        true,
    );
    peer.send("decode", probe.encode().unwrap()).await.unwrap();
    let Control::PartsCapabilities(21, epoch, ..) = control_among_results(peer).await else {
        panic!("expected parts capabilities")
    };
    let offer = reserve(
        request(2),
        21,
        epoch,
        LAYOUT,
        native_handoff::VERSION_PARTS,
        (kv, *feedback),
    );
    peer.send("decode", offer.encode().unwrap()).await.unwrap();
    let Control::Status(ticket, Phase::Reserved) = control_among_results(peer).await else {
        panic!("expected a grant")
    };
    ticket
}

/// The next handoff control, past any result frame.
pub(super) async fn control_among_results(peer: &MockTransport) -> Control {
    loop {
        if let Ok(control) = Control::decode(peer.recv().await.unwrap().1) {
            return control;
        }
    }
}

/// Every part is ready at once, and the active stream still gets a token
/// between any two of them. One endpoint is both the sender and the router, so
/// its queue holds the acknowledgements and the tokens in the order the decode
/// loop sent them.
#[test]
fn an_active_stream_advances_between_the_parts() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = prefilled(&mut scheduler);
    run(async {
        let net = Default::default();
        let router = endpoint(&net, ROUTER).await;
        let prefill = endpoint(&net, "prefill").await;
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native(SMALL_FRAME));
        let shutdown = RoleShutdown::default();
        let peers = async {
            start_stream(&prefill, &kv, ENDLESS).await;
            let ticket = reserve_parts(&router, &kv).await;
            let parts = split(&kv.0, ticket);
            let count = parts.len();
            assert!(count > 4, "{count} parts");
            for part in parts {
                router.send("decode", part).await.unwrap();
            }
            let (mut acks, mut tokens) = (0, 0);
            loop {
                let (_, frame) = router.recv().await.unwrap();
                let Ok(control) = Control::decode(frame.clone()) else {
                    let result = ResultFrame::decode(&control_parts(frame).unwrap().1).unwrap();
                    assert_eq!((result.request_id, result.error), (1, None));
                    tokens += result.tokens.len();
                    continue;
                };
                assert!(acks == 0 || tokens > 0, "no token before part {acks}");
                tokens = 0;
                acks += 1;
                match control {
                    Control::Received(t, _) => assert_eq!(t, ticket),
                    Control::Status(t, Phase::Imported) => {
                        assert_eq!((t, acks), (ticket, count));
                        break;
                    }
                    other => panic!("{other:?}"),
                }
            }
            let finished = terminal(&router, 2).await;
            assert_eq!((finished.error, finished.generated_tokens), (None, Some(7)));
            shutdown.stop.cancel();
            terminal(&router, 1).await;
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
    assert!(!scheduler.decode_handoff_step(), "a row was left active");
}

/// A refused part ends its own request only: the node serves the next one.
#[test]
fn a_decode_node_serves_on_after_a_refused_part() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = prefilled(&mut scheduler);
    run(async {
        let net = Default::default();
        let router = endpoint(&net, ROUTER).await;
        let prefill = endpoint(&net, "prefill").await;
        let stranger = endpoint(&net, "stranger").await;
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native(SMALL_FRAME));
        let shutdown = RoleShutdown::default();
        let peers = async {
            let ticket = reserve_parts(&prefill, &kv).await;
            let parts = split(&kv.0, ticket);
            // Another peer's part is ignored: the owner's first is still due.
            stranger.send("decode", parts[0].clone()).await.unwrap();
            prefill.send("decode", parts[0].clone()).await.unwrap();
            assert!(matches!(next_control(&prefill).await, Control::Received(t, _) if t == ticket));
            prefill.send("decode", parts[2].clone()).await.unwrap();
            assert!(matches!(next_control(&prefill).await, Control::Reject(21)));
            start_stream(&prefill, &kv, 8).await;
            let finished = terminal(&router, 1).await;
            assert_eq!((finished.error, finished.generated_tokens), (None, Some(7)));
            assert_eq!(stranger.received_count(), 0);
            shutdown.stop.cancel();
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
}

/// Drive a decode node beside `peers` on a paused clock, which jumps to the
/// next timer whenever every task waits.
pub(super) fn run_paused(test: impl Future<Output = ()>) {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .unwrap()
        .block_on(test);
}

/// A sender that goes quiet loses its grant after about 20 s, and hears of it.
/// One that needs 15 s per part does not.
#[test]
fn a_decode_node_rejects_a_sender_that_stopped() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = prefilled(&mut scheduler);
    run_paused(async {
        let net = Default::default();
        let _router = endpoint(&net, ROUTER).await;
        let prefill = endpoint(&net, "prefill").await;
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native(SMALL_FRAME));
        let shutdown = RoleShutdown::default();
        let peers = async {
            let ticket = reserve_parts(&prefill, &kv).await;
            for part in split(&kv.0, ticket).into_iter().take(3) {
                tokio::time::sleep(Duration::from_secs(15)).await;
                prefill.send("decode", part).await.unwrap();
                assert!(matches!(
                    next_control(&prefill).await,
                    Control::Received(t, _) if t == ticket
                ));
            }
            let quiet = tokio::time::Instant::now();
            assert!(matches!(next_control(&prefill).await, Control::Reject(21)));
            let waited = quiet.elapsed().as_secs();
            assert!((19..=22).contains(&waited), "{waited} s");
            shutdown.stop.cancel();
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
}

/// Get a grant for request `id`, to be sent in one frame.
async fn reserve_frame(peer: &MockTransport, (kv, feedback): &Prefilled, id: u64) -> super::Ticket {
    let probe = Control::Probe(21).encode().unwrap();
    peer.send("decode", probe).await.unwrap();
    let Control::Capabilities(21, epoch, ..) = next_control(peer).await else {
        panic!("expected capabilities")
    };
    let offer = reserve(request(id), 21, epoch, LAYOUT, 1, (kv, *feedback));
    peer.send("decode", offer.encode().unwrap()).await.unwrap();
    let Control::Status(ticket, Phase::Reserved) = next_control(peer).await else {
        panic!("expected a grant")
    };
    ticket
}

/// A payload in one frame shows no part before it is complete. A link that takes
/// 45 s for it still succeeds, and a sender that died loses its slot after about
/// 20 s, and hears of it (#4374).
#[test]
fn a_decode_node_tells_a_slow_frame_from_a_dead_sender() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = prefilled(&mut scheduler);
    run_paused(async {
        let net = MockRouter::new();
        let router = endpoint(&net, ROUTER).await;
        let prefill = endpoint(&net, "prefill").await;
        let dead = endpoint(&net, "dead").await;
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native(64 << 20));
        let shutdown = RoleShutdown::default();
        let peers = async {
            let ticket = reserve_frame(&prefill, &kv, 2).await;
            for _ in 0..3 {
                tokio::time::sleep(Duration::from_secs(15)).await;
                net.trickle("prefill", "decode", 100);
            }
            let whole = ticket.payload(kv.0.clone().into());
            prefill.send("decode", whole).await.unwrap();
            assert!(matches!(
                next_control(&prefill).await,
                Control::Status(t, Phase::Imported) if t == ticket
            ));
            let finished = terminal(&router, 2).await;
            assert_eq!((finished.error, finished.generated_tokens), (None, Some(7)));

            let ticket = reserve_frame(&dead, &kv, 3).await;
            let quiet = tokio::time::Instant::now();
            assert!(matches!(next_control(&dead).await, Control::Reject(21)));
            let waited = quiet.elapsed().as_secs();
            assert!((19..=22).contains(&waited), "{waited} s");
            let late = ticket.payload(kv.0.clone().into());
            dead.send("decode", late).await.unwrap();
            assert!(matches!(next_control(&dead).await, Control::Reject(21)));
            shutdown.stop.cancel();
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
}

/// A grant whose payload never came is rejected at its expiry, which a sender
/// with a slower clock would otherwise wait past.
#[test]
fn a_decode_node_rejects_an_expired_grant() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = prefilled(&mut scheduler);
    run(async {
        let net = Default::default();
        let prefill = endpoint(&net, "prefill").await;
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native(64 << 20));
        let shutdown = RoleShutdown::default();
        let peers = async {
            let probe = Control::Probe(21).encode().unwrap();
            prefill.send("decode", probe).await.unwrap();
            let Control::Capabilities(21, epoch, ..) = next_control(&prefill).await else {
                panic!("expected capabilities")
            };
            let mut offer = reserve(request(2), 21, epoch, LAYOUT, 1, (&kv.0, kv.1));
            if let Control::Reserve(offer, _) = &mut offer {
                offer.expires_ms -= 48_000;
            }
            let offer = offer.encode().unwrap();
            prefill.send("decode", offer).await.unwrap();
            assert!(matches!(
                next_control(&prefill).await,
                Control::Status(_, Phase::Reserved)
            ));
            let rejected = tokio::time::timeout(Duration::from_secs(10), next_control(&prefill));
            assert!(matches!(rejected.await, Ok(Control::Reject(21))));
            shutdown.stop.cancel();
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
}

/// A sender that cannot be told its part arrived would never send the next one:
/// the grant ends there.
#[test]
fn an_undeliverable_acknowledgement_cancels_the_grant() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = prefilled(&mut scheduler);
    run(async {
        let net = MockRouter::new();
        let router = endpoint(&net, ROUTER).await;
        let prefill = endpoint(&net, "prefill").await;
        let half = endpoint(&net, "half").await;
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native(SMALL_FRAME));
        let shutdown = RoleShutdown::default();
        let peers = async {
            let ticket = reserve_parts(&half, &kv).await;
            let mut parts = split(&kv.0, ticket).into_iter();
            half.send("decode", parts.next().unwrap()).await.unwrap();
            net.partition_node("half").await;
            // Served after that part, so its answer has failed by then.
            start_stream(&prefill, &kv, 8).await;
            assert_eq!(terminal(&router, 1).await.error, None);
            net.heal_node("half").await;
            half.send("decode", parts.next().unwrap()).await.unwrap();
            assert!(matches!(next_control(&half).await, Control::Reject(21)));
            shutdown.stop.cancel();
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
}

/// The error of a failed handoff reaches the client through the router, so it
/// does not say where the decode nodes are.
#[test]
fn a_failed_handoff_does_not_name_the_decode_address() {
    const TARGET: &str = "127.0.0.1:9876";
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    for (allowed, says) in [
        (None, "could not be reached"),
        (Some("127.0.0.1:1"), "allowlist"),
    ] {
        run(async {
            let net = Default::default();
            let router = endpoint(&net, ROUTER).await;
            let mut prefill = node(&net, ServingMode::PrefillOnly, "prefill")
                .await
                .with_decode_allowlist(super::decode_allowlist_from_env(allowed));
            prefill.native = Some(native(64 << 20));
            let shutdown = RoleShutdown::default();
            let client = async {
                let (_, payload) = control_parts(prefill_request(1, vec![1; 4])).unwrap();
                let mut request = PrefillRequestFrame::decode(&payload).unwrap();
                request.decode_target = Some(TARGET.to_owned());
                let request = request.encode().unwrap();
                router.send("prefill", request).await.unwrap();
                let error = loop {
                    if let Some(error) = next_result(&router).await.error {
                        break error;
                    }
                };
                assert!(error.contains(says), "{error}");
                assert!(
                    !error.contains("9876") && !error.contains("127.0"),
                    "{error}"
                );
                shutdown.stop.cancel();
            };
            let (status, ()) = tokio::join!(
                prefill.run_prefill_role_networked(&mut scheduler, &shutdown),
                client
            );
            status.expect("a requested stop is not an error");
        });
    }
}

/// A stop in the middle of a transfer rejects it at once. An active stream
/// still drains, and without one the loop returns long before the bound.
#[test]
fn a_stopping_decode_node_refuses_a_half_received_payload() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = prefilled(&mut scheduler);
    for streaming in [true, false] {
        run(async {
            let net = Default::default();
            let router = endpoint(&net, ROUTER).await;
            let prefill = endpoint(&net, "prefill").await;
            let half = endpoint(&net, "half").await;
            let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
            decode.native = Some(native(SMALL_FRAME));
            let shutdown = RoleShutdown {
                stop: CancellationToken::new(),
                drain: LONG_DRAIN,
            };
            let peers = async {
                if streaming {
                    start_stream(&prefill, &kv, 400).await;
                }
                let ticket = reserve_parts(&half, &kv).await;
                let mut parts = split(&kv.0, ticket).into_iter();
                half.send("decode", parts.next().unwrap()).await.unwrap();
                assert!(matches!(
                    next_control(&half).await,
                    Control::Received(t, _) if t == ticket
                ));
                shutdown.stop.cancel();
                assert!(matches!(next_control(&half).await, Control::Reject(21)));
                if streaming {
                    half.send("decode", parts.next().unwrap()).await.unwrap();
                    let finished = terminal(&router, 1).await;
                    assert_eq!(finished.error, None);
                    assert_eq!(finished.generated_tokens, Some(399));
                }
            };
            let (status, ()) = tokio::join!(
                decode.run_decode_role_networked(&mut scheduler, &shutdown),
                peers
            );
            status.expect("a requested stop is not an error");
        });
        assert!(!scheduler.decode_handoff_step(), "a row was left active");
    }
}

/// Both real loops, over a frame cap the KV exceeds and one it does not: the
/// request produces the same tokens.
#[test]
fn a_prompt_above_one_frame_generates_the_same_tokens() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut on_prefill = cycle_llama_scheduler_for_tests();
    let mut on_decode = cycle_llama_scheduler_for_tests();
    let prompt: Vec<i32> = (0..40).map(|i| i % 16).collect();
    assert!(on_prefill.min_handoff_bytes(prompt.len()).unwrap() > 4 * SMALL_FRAME as u64);
    let mut generate = |max_frame| {
        let mut ids = Vec::new();
        run(async {
            let net = Default::default();
            let router = endpoint(&net, ROUTER).await;
            let mut prefill = node(&net, ServingMode::PrefillOnly, "prefill").await;
            let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
            prefill.native = Some(native(max_frame));
            decode.native = Some(native(max_frame));
            let shutdown = RoleShutdown::default();
            let client = async {
                let request = prefill_request(1, prompt.clone());
                router.send("prefill", request).await.unwrap();
                loop {
                    let result = next_result(&router).await;
                    assert_eq!(result.error, None);
                    ids.extend(result.token_ids);
                    if result.done {
                        break;
                    }
                }
                shutdown.stop.cancel();
            };
            let (p, d, ()) = tokio::join!(
                prefill.run_prefill_role_networked(&mut on_prefill, &shutdown),
                decode.run_decode_role_networked(&mut on_decode, &shutdown),
                client
            );
            p.unwrap();
            d.unwrap();
        });
        ids
    };
    let whole = generate(64 << 20);
    assert_eq!(whole.len(), 8, "{whole:?}");
    assert_eq!(generate(SMALL_FRAME), whole);
}

/// A prompt whose KV cannot be handed off is refused before any of it is
/// computed, and one that fits is still served.
#[test]
fn an_over_ceiling_prompt_is_refused_before_prefill() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (mut scheduler, progress) = chunked_cycle_llama_scheduler_for_tests(8);
    let needed = scheduler.min_handoff_bytes(320).unwrap();
    run(async {
        let net = Default::default();
        let router = endpoint(&net, ROUTER).await;
        let decode = endpoint(&net, "decode").await;
        let mut prefill = node(&net, ServingMode::PrefillOnly, "prefill").await;
        prefill.native = Some(native_handoff::Endpoint {
            ceiling: needed - 1,
            ..native(64 << 20)
        });
        let chunks = || progress.prefill_chunks_processed.load(Ordering::Relaxed);
        let shutdown = RoleShutdown::default();
        let client = async {
            let before = chunks();
            router
                .send("prefill", prefill_request(1, vec![1; 320]))
                .await
                .unwrap();
            let refused = next_result(&router).await;
            let error = refused.error.expect("over the ceiling");
            assert!(refused.done);
            for size in [needed, needed - 1] {
                assert!(error.contains(&format!("{size} bytes")), "{error}");
            }
            assert_eq!(chunks(), before, "the prompt was computed");
            // One token needs no handoff, whatever the prompt's size.
            let (_, payload) = control_parts(prefill_request(3, vec![1; 320])).unwrap();
            let mut one = PrefillRequestFrame::decode(&payload).unwrap();
            one.max_tokens = 1;
            router.send("prefill", one.encode().unwrap()).await.unwrap();
            let served = next_result(&router).await;
            assert_eq!((served.request_id, served.error), (3, None));
            assert!(served.done && served.token_ids.len() == 1);
            let quiet = Duration::from_millis(50);
            assert!(tokio::time::timeout(quiet, decode.recv()).await.is_err());
            let before = chunks();
            router
                .send("prefill", prefill_request(2, vec![1; 64]))
                .await
                .unwrap();
            let served = next_result(&router).await;
            assert_eq!((served.request_id, served.error), (2, None));
            assert!(chunks() > before);
            let Control::Probe(attempt) = next_control(&decode).await else {
                panic!("the prompt is handed off")
            };
            let refusal = Control::Reject(attempt).encode().unwrap();
            decode.send("prefill", refusal).await.unwrap();
            assert!(next_result(&router).await.error.is_some());
            shutdown.stop.cancel();
        };
        let (status, ()) = tokio::join!(
            prefill.run_prefill_role_networked(&mut scheduler, &shutdown),
            client
        );
        status.expect("a requested stop is not an error");
    });
}

/// The size check before prefill never refuses a payload that fits, and it is
/// close enough to the real size to be worth having.
#[test]
fn the_size_estimate_is_a_tight_lower_bound() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let block = scheduler.ensure_handoff_geometry().unwrap().block_size;
    let mut last = 0;
    for tokens in [1, block, block + 1, 3 * block] {
        let floor = scheduler.min_handoff_bytes(tokens).unwrap();
        let (tx, _rx) = std::sync::mpsc::channel();
        let (kv, _) = scheduler
            .prefill_text_request_for_handoff(
                vec![1; tokens],
                mlxcel_core::generate::SamplingConfig::greedy(),
                8,
                -1,
                false,
                tx,
                Default::default(),
                &mut || false,
            )
            .unwrap()
            .unwrap();
        let state =
            crate::distributed::kv_cache_serde::deserialize_cache_state(&kv).expect("a KV frame");
        let tensors: usize = state.tensors().map(|t| t.data.len()).sum();
        assert_eq!(floor, tensors as u64, "{tokens} tokens");
        assert!(floor < kv.len() as u64);
        assert_eq!(floor > last, tokens != block, "whole blocks");
        last = floor;
    }
    assert!(scheduler.min_handoff_bytes(usize::MAX).unwrap() > 1 << 60);
}
