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

//! Imports beside active streams, and decode rows held by grants (#4353),
//! through the real role loop on the synthetic model of `role_shutdown_tests`.
//! An import writes one block per step here.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use mlxcel_core::generate::SamplingConfig;
use tokio::sync::Notify;

use super::role_import::BEFORE_PARSE;
use super::role_parts_tests::{
    Prefilled, control_among_results, native, request, run_paused, split, start_stream_within,
};
use super::role_shutdown::RoleShutdown;
use super::role_shutdown_tests::{
    ENDLESS, endpoint, metadata, next_control, node, prefilled, reserve, run, terminal,
};
use super::{Control, Phase, ResultFrame, Ticket, control_parts, native_handoff};
use crate::distributed::disaggregated::ServingCoordinator;
use crate::distributed::disaggregated::nixl::Policy;
use crate::distributed::disaggregated::serving::ServingMode;
use crate::distributed::disaggregated::serving_protocol::CANCEL_REQUEST;
use crate::distributed::disaggregated::source::SourceLimit;
use crate::distributed::mock_transport::{MockRouter, MockTransport, MockTransportConfig};
use crate::distributed::transport::{Transport, TransportMessage};
use crate::server::batch::BatchScheduler;
use crate::server::batch::scheduler::handoff_import::{BEFORE_STEP, GPU_SUBMISSIONS};
use crate::server::batch::scheduler::{
    chunked_cycle_llama_scheduler_for_tests, cycle_llama_scheduler_for_tests,
};

const LAYOUT: [u8; 32] = [7; 32];
const FRAME: usize = 64 << 20;
/// The rows of the synthetic scheduler's batch.
const ROWS: u64 = 4;
const LONG_PROMPT: usize = 300;
/// The blocks of [`LONG_PROMPT`], and so the steps of its import.
const STEPS: usize = LONG_PROMPT.div_ceil(32);

fn long_prefilled(scheduler: &mut BatchScheduler) -> Prefilled {
    let (tx, _rx) = std::sync::mpsc::channel();
    scheduler
        .prefill_text_request_for_handoff(
            (0..LONG_PROMPT as i32).map(|i| i % 16).collect(),
            SamplingConfig::greedy(),
            8,
            -1,
            false,
            tx,
            Default::default(),
            &mut || false,
        )
        .unwrap()
        .unwrap()
}

/// Runs `hook` before each step of an import, until it is dropped.
struct StepHook;

impl StepHook {
    fn set(hook: impl FnMut() + 'static) -> Self {
        BEFORE_STEP.set(Some(Box::new(hook)));
        Self
    }

    /// Notify at the third step, with most of the blocks still to come.
    fn midway() -> (Self, Rc<Notify>) {
        let midway = Rc::new(Notify::new());
        let (notify, mut steps) = (Rc::clone(&midway), 0);
        let hook = Self::set(move || {
            steps += 1;
            if steps == 3 {
                notify.notify_one();
            }
        });
        (hook, midway)
    }
}

impl Drop for StepHook {
    fn drop(&mut self) {
        BEFORE_STEP.set(None);
    }
}

fn live_blocks(scheduler: &mut BatchScheduler) -> usize {
    let pool = scheduler.pool_for_tests();
    pool.paged_pool_ref().map_or(0, |p| p.live_block_count())
}

async fn epoch(peer: &MockTransport) -> u128 {
    let probe = Control::Probe(1).encode().unwrap();
    peer.send("decode", probe).await.unwrap();
    let Control::Capabilities(1, epoch, ..) = control_among_results(peer).await else {
        panic!("expected capabilities")
    };
    epoch
}

/// Ask for a one-frame transfer of the long prompt, as request and attempt `id`.
async fn ask(peer: &MockTransport, epoch: u128, id: u64, kv: &Prefilled, explain: bool) {
    ask_until(peer, epoch, id, kv, explain, 50_000).await;
}

async fn ask_until(
    peer: &MockTransport,
    epoch: u128,
    id: u64,
    kv: &Prefilled,
    explain: bool,
    ttl_ms: u64,
) {
    ask_with(peer, epoch, id, kv, |offer| {
        offer.expires_ms -= 50_000 - ttl_ms;
        offer.explain = explain;
    })
    .await;
}

async fn ask_with(
    peer: &MockTransport,
    epoch: u128,
    id: u64,
    (kv, feedback): &Prefilled,
    change: impl FnOnce(&mut native_handoff::Offer),
) {
    let control = reserve(request(id), id.into(), epoch, LAYOUT, 1, (kv, *feedback));
    let Control::Reserve(mut offer, metadata) = control else {
        unreachable!()
    };
    offer.prompt_tokens = LONG_PROMPT as u32;
    change(&mut offer);
    let control = Control::Reserve(offer, metadata).encode().unwrap();
    peer.send("decode", control).await.unwrap();
}

async fn granted(peer: &MockTransport) -> Ticket {
    match control_among_results(peer).await {
        Control::Status(ticket, Phase::Reserved) => ticket,
        other => panic!("expected a grant, got {other:?}"),
    }
}

async fn send_kv(peer: &MockTransport, ticket: Ticket, (kv, _): &Prefilled) {
    let payload = TransportMessage::TensorData {
        tensor_id: ticket.tag(),
        shape: vec![kv.len()],
        data: kv.clone().into(),
    };
    peer.send("decode", payload).await.unwrap();
}

/// A decode node with bytes for `payloads` copies of `kv`.
fn budget(payloads: u64, (kv, _): &Prefilled) -> native_handoff::Endpoint {
    native_handoff::Endpoint {
        ceiling: payloads * kv.len() as u64,
        ..native(FRAME)
    }
}

async fn cancel_from_router(router: &MockTransport, id: u64) {
    let mut payload = 9u64.to_le_bytes().to_vec();
    payload.extend_from_slice(&id.to_le_bytes());
    let cancel = TransportMessage::Control {
        operation: CANCEL_REQUEST.to_owned(),
        payload: payload.into(),
    };
    router.send("decode", cancel).await.unwrap();
}

/// Whether nothing arrives at `peer` while the decode loop answers a probe of
/// `other`, so the loop had its turn.
async fn silent(peer: &MockTransport, other: &MockTransport) -> bool {
    epoch(other).await;
    tokio::select! {
        biased;
        _ = peer.recv() => false,
        () = std::future::ready(()) => true,
    }
}

/// The active stream gets a token between any two steps of a long import. The
/// row starts only after the last one, and continues the prompt correctly.
#[test]
fn an_active_stream_advances_between_the_import_steps() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (mut scheduler, progress) = chunked_cycle_llama_scheduler_for_tests(512);
    let short = prefilled(&mut scheduler);
    let long = long_prefilled(&mut scheduler);
    let at_step = Rc::new(RefCell::new(Vec::new()));
    run(async {
        let net = Default::default();
        let router = endpoint(&net, "router").await;
        let prefill = endpoint(&net, "prefill").await;
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native(FRAME));
        let shutdown = RoleShutdown::default();
        let peers = async {
            start_stream_within(&prefill, &short, ENDLESS, FRAME).await;
            let (steps, progress) = (Rc::clone(&at_step), Arc::clone(&progress));
            let _hook = StepHook::set(move || {
                let decoded = progress.decode_steps_processed.load(Ordering::Relaxed);
                steps.borrow_mut().push(decoded);
            });
            let epoch = epoch(&prefill).await;
            ask(&prefill, epoch, 2, &long, true).await;
            let ticket = granted(&prefill).await;
            send_kv(&prefill, ticket, &long).await;
            let mut reply = Vec::new();
            loop {
                let (_, frame) = router.recv().await.unwrap();
                let result = ResultFrame::decode(&control_parts(frame).unwrap().1).unwrap();
                assert_eq!(result.error, None);
                if result.request_id == 1 {
                    continue;
                }
                assert_eq!(at_step.borrow().len(), STEPS, "an incomplete row ran");
                reply.extend(result.token_ids);
                if result.done {
                    break;
                }
            }
            // The prompt ends at 299 % 16 = 11 and prefill emitted 12.
            assert_eq!(reply, [13, 14, 15, 0, 1, 2, 3]);
            assert!(matches!(
                next_control(&prefill).await,
                Control::Status(t, Phase::Imported) if t == ticket
            ));
            shutdown.stop.cancel();
            terminal(&router, 1).await;
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
    let at_step = at_step.borrow();
    assert!(at_step.windows(2).all(|w| w[1] == w[0] + 1), "{at_step:?}");
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    Sender,
    Router,
    Expiry,
    Stop,
    FullPool,
    Evaluation,
    Corrupt,
}

/// Whatever ends an import, even halfway, its blocks, its row and its bytes are free
/// again and the sender hears of it.
#[test]
fn an_import_that_ends_halfway_releases_everything() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // The blocks of a prefill stay in its pool, where an import would reuse them
    // without a look at the budget.
    let kv = long_prefilled(&mut cycle_llama_scheduler_for_tests());
    for end in [
        End::Sender,
        End::Router,
        End::Expiry,
        End::Stop,
        End::FullPool,
        End::Evaluation,
        End::Corrupt,
    ] {
        let mut scheduler = cycle_llama_scheduler_for_tests();
        // The pool exists from the first sequence on.
        prefilled(&mut scheduler);
        let before = live_blocks(&mut scheduler);
        if end == End::FullPool {
            let pool = scheduler.pool_for_tests();
            let mut pool = pool.paged_pool_mut().unwrap();
            let taken = pool.allocated_block_count();
            pool.set_block_budget(Some(taken + 3));
        }
        let steps = Rc::new(Cell::new(0));
        run(async {
            let net = Default::default();
            let router = endpoint(&net, "router").await;
            let prefill = endpoint(&net, "prefill").await;
            let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
            decode.native = Some(budget(ROWS, &kv));
            let shutdown = RoleShutdown::default();
            let midway = Rc::new(Notify::new());
            let expires = std::time::Instant::now() + Duration::from_secs(3);
            let hook = {
                let (steps, midway) = (Rc::clone(&steps), Rc::clone(&midway));
                StepHook::set(move || {
                    steps.set(steps.get() + 1);
                    if steps.get() != 3 {
                        return;
                    }
                    midway.notify_one();
                    if end == End::Expiry {
                        let left = expires.saturating_duration_since(std::time::Instant::now());
                        std::thread::sleep(left + Duration::from_millis(50));
                    }
                    if end == End::Evaluation {
                        // 16 TiB: no backend can allocate it.
                        let one = mlxcel_core::from_slice_f32(&[1.0], &[1]);
                        let huge = mlxcel_core::broadcast_to(&one, &[1 << 20, 1 << 22]);
                        let huge = mlxcel_core::contiguous(&huge, false);
                        mlxcel_core::utils::schedule_prefill_state(&huge, i32::MAX);
                    }
                })
            };
            let peers = async {
                let epoch = epoch(&prefill).await;
                let ttl = if end == End::Expiry { 2_900 } else { 50_000 };
                ask_until(&prefill, epoch, 2, &kv, true, ttl).await;
                let ticket = granted(&prefill).await;
                if end == End::Corrupt {
                    let mut kv = kv.clone();
                    *kv.0.last_mut().unwrap() ^= 1;
                    send_kv(&prefill, ticket, &kv).await;
                } else {
                    send_kv(&prefill, ticket, &kv).await;
                    if end != End::FullPool {
                        midway.notified().await;
                    }
                }
                match end {
                    End::Sender => {
                        let cancel = Control::Cancel(ticket).encode().unwrap();
                        prefill.send("decode", cancel).await.unwrap();
                    }
                    End::Router => cancel_from_router(&router, 2).await,
                    End::Stop => shutdown.stop.cancel(),
                    _ => {}
                }
                let answer = next_control(&prefill).await;
                if end == End::Sender {
                    assert!(matches!(answer, Control::Status(t, Phase::Cancelled) if t == ticket));
                } else {
                    assert!(matches!(answer, Control::Reject(2)), "{end:?}: {answer:?}");
                }
                drop(hook);
                if end != End::Stop {
                    for id in 10..10 + ROWS {
                        ask(&prefill, epoch, id, &kv, true).await;
                        granted(&prefill).await;
                    }
                    shutdown.stop.cancel();
                }
                assert_eq!(router.received_count(), 0);
            };
            let (status, ()) = tokio::join!(
                decode.run_decode_role_networked(&mut scheduler, &shutdown),
                peers
            );
            status.expect("a requested stop is not an error");
        });
        match end {
            End::Corrupt | End::FullPool => assert_eq!(steps.get(), 0, "{end:?}"),
            _ => assert!((3..STEPS).contains(&steps.get()), "{end:?}: {steps:?}"),
        }
        assert_eq!(live_blocks(&mut scheduler), before, "{end:?}");
        assert!(!scheduler.decode_handoff_step(), "a row was left active");
    }
}

/// The payload and the reservation may be repeated while the import runs.
/// Neither starts another import or ends this one.
#[test]
fn repeats_during_an_import_change_nothing() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = long_prefilled(&mut scheduler);
    run(async {
        let net = Default::default();
        let router = endpoint(&net, "router").await;
        let prefill = endpoint(&net, "prefill").await;
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native(FRAME));
        let shutdown = RoleShutdown::default();
        let (_hook, midway) = StepHook::midway();
        let peers = async {
            let epoch = epoch(&prefill).await;
            ask(&prefill, epoch, 2, &kv, true).await;
            let ticket = granted(&prefill).await;
            send_kv(&prefill, ticket, &kv).await;
            midway.notified().await;
            send_kv(&prefill, ticket, &kv).await;
            assert!(matches!(
                next_control(&prefill).await,
                Control::Status(t, Phase::Imported) if t == ticket
            ));
            let finished = terminal(&router, 2).await;
            assert_eq!((finished.error, finished.generated_tokens), (None, Some(7)));
            assert!(silent(&prefill, &router).await);
            shutdown.stop.cancel();
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
    assert!(!scheduler.decode_handoff_step(), "a row was left active");
}

/// Grants and active rows share the batch. A reservation beyond it waits, takes
/// the row of the first stream that ends, and its import succeeds.
#[test]
fn a_reservation_waits_for_a_row_and_a_grant_keeps_one() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    let kv = long_prefilled(&mut scheduler);
    run(async {
        let net = Default::default();
        let router = endpoint(&net, "router").await;
        let prefill = endpoint(&net, "prefill").await;
        let late = endpoint(&net, "late").await;
        let other = endpoint(&net, "other").await;
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native(FRAME));
        let shutdown = RoleShutdown::default();
        let peers = async {
            start_stream_within(&prefill, &short, ENDLESS, FRAME).await;
            let epoch = epoch(&prefill).await;
            // The stream has one row; these take the others.
            let mut tickets = Vec::new();
            for id in 2..=ROWS {
                ask(&prefill, epoch, id, &kv, true).await;
                tickets.push(granted(&prefill).await);
            }
            ask(&late, epoch, 9, &kv, true).await;
            assert!(silent(&late, &other).await);
            // Every grant is honored, though all rows are spoken for.
            for ticket in tickets {
                send_kv(&prefill, ticket, &kv).await;
                assert!(matches!(
                    next_control(&prefill).await,
                    Control::Status(t, Phase::Imported) if t == ticket
                ));
            }
            cancel_from_router(&router, 1).await;
            let ticket = granted(&late).await;
            send_kv(&late, ticket, &kv).await;
            assert!(matches!(
                next_control(&late).await,
                Control::Status(t, Phase::Imported) if t == ticket
            ));
            let finished = terminal(&router, 9).await;
            assert_eq!((finished.error, finished.generated_tokens), (None, Some(7)));
            shutdown.stop.cancel();
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
}

/// The nodes that share a host: none of them loses its grant to another (#4386).
fn on_host(port: u64) -> String {
    format!("10.0.0.1:{port}")
}

/// Grants for every row of the batch, each to a prefill node of its own.
async fn holders(net: &MockRouter, epoch: u128, kv: &Prefilled) -> Vec<MockTransport> {
    let mut holders = Vec::new();
    for id in 1..=ROWS {
        let holder = endpoint(net, &on_host(id)).await;
        ask(&holder, epoch, id, kv, true).await;
        granted(&holder).await;
        holders.push(holder);
    }
    holders
}

/// Bytes keep arriving from the [`holders`], so that none loses its grant.
async fn keep_sending(net: &MockRouter) {
    loop {
        tokio::time::sleep(Duration::from_secs(5)).await;
        for id in 1..=ROWS {
            net.trickle(&on_host(id), "decode", 1);
        }
    }
}

/// A full node refuses after a bounded wait. A current sender turns that into an
/// error a client understands, and an older one gets the refusal it knows.
#[test]
fn a_full_batch_refuses_the_reservation_after_a_bounded_wait() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = long_prefilled(&mut scheduler);
    run_paused(async {
        let net = Default::default();
        let _router = endpoint(&net, "router").await;
        let older = endpoint(&net, &on_host(91)).await;
        let prefill = endpoint(&net, &on_host(92)).await;
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native(FRAME));
        let shutdown = RoleShutdown::default();
        let peers = async {
            let epoch = epoch(&older).await;
            let holders = holders(&net, epoch, &kv).await;
            let start = tokio::time::Instant::now();
            ask(&older, epoch, 8, &kv, false).await;
            let refused = async {
                assert!(matches!(next_control(&older).await, Control::Reject(8)));
                start.elapsed().as_secs()
            };
            let meta = metadata(9, 8);
            let mut inbox = native_handoff::Inbox::new();
            let transfer = native_handoff::Transfer {
                request: request(9),
                layout: LAYOUT,
                prompt: LONG_PROMPT as u32,
                metadata: &meta,
                feedback: kv.1,
                bytes: kv.0.clone().into(),
                max_frame: FRAME,
            }
            .send(&prefill, "decode", &mut inbox, Policy::Tcp);
            let (waited, sent) = tokio::select! {
                ended = async { tokio::join!(refused, transfer) } => ended,
                () = keep_sending(&net) => unreachable!(),
            };
            assert!((19..=22).contains(&waited), "{waited} s");
            let error = format!("{:#}", sent.unwrap_err());
            assert!(error.contains("no free batch slot within 20 s"), "{error}");
            assert!(holders.iter().all(|holder| holder.received_count() == 1));
            shutdown.stop.cancel();
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
}

/// A host that holds every slot and sends next to nothing gives one up to a node
/// on another host, which completes its handoff. That host's own node waits on.
#[test]
fn a_node_on_another_host_gets_a_slot_from_a_slow_one() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = long_prefilled(&mut scheduler);
    run_paused(async {
        let net = Default::default();
        let router = endpoint(&net, "router").await;
        let same = endpoint(&net, &on_host(91)).await;
        let other = endpoint(&net, "10.0.0.2:1").await;
        beside(&net, &mut scheduler, native(FRAME), async {
            let epoch = epoch(&other).await;
            let holders = holders(&net, epoch, &kv).await;
            let start = tokio::time::Instant::now();
            ask(&same, epoch, 8, &kv, true).await;
            ask(&other, epoch, 9, &kv, true).await;
            let ticket = tokio::select! {
                ticket = granted(&other) => ticket,
                () = keep_sending(&net) => unreachable!(),
            };
            let waited = start.elapsed().as_secs();
            assert!((10..=13).contains(&waited), "{waited} s");
            assert!(silent(&same, &router).await);
            let refused = holders.iter().map(|holder| async {
                let answer = tokio::time::timeout(Duration::from_millis(100), next_control(holder));
                usize::from(matches!(
                    answer.await,
                    Ok(Control::Limited(_, SourceLimit::Pace(_)))
                ))
            });
            let refused = futures::future::join_all(refused).await;
            assert_eq!(refused.iter().sum::<usize>(), 1);
            send_kv(&other, ticket, &kv).await;
            assert!(matches!(
                next_control(&other).await,
                Control::Status(t, Phase::Imported) if t == ticket
            ));
            assert_eq!(terminal(&router, 9).await.error, None);
        })
        .await;
    });
}

/// What arrives right after a grant counts for its pace, although the first sweep
/// comes later: for a grant given at once and for one after a wait. The peers read
/// the grant only once their bytes have arrived.
#[test]
fn bytes_before_the_first_sweep_keep_a_grant() {
    const PAYLOAD: u64 = 1 << 20;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = long_prefilled(&mut scheduler);
    run_paused(async {
        let net = MockRouter::default();
        let router = endpoint(&net, "router").await;
        let other = endpoint(&net, "10.0.0.2:1").await;
        let early = endpoint(&net, &on_host(50)).await;
        let mut holders = Vec::new();
        for id in 1..=ROWS {
            let one_slot = MockTransportConfig {
                channel_buffer: 1,
                ..Default::default()
            };
            let holder = MockTransport::new(on_host(id), net.clone(), one_slot).await;
            let filler = Control::Probe(0).encode().unwrap();
            router.send(&on_host(id), filler).await.unwrap();
            holders.push(holder);
        }
        beside(&net, &mut scheduler, native(FRAME), async {
            let epoch = epoch(&other).await;
            ask(&early, epoch, 50, &kv, true).await;
            let ticket = granted(&early).await;
            for (id, holder) in (1..).zip(&holders) {
                ask_with(holder, epoch, id, &kv, |o| o.payload_bytes = PAYLOAD).await;
                if id == ROWS {
                    let cancel = Control::Cancel(ticket).encode().unwrap();
                    early.send("decode", cancel).await.unwrap();
                }
                // The grant waits for room at its peer.
                tokio::time::sleep(Duration::from_millis(1)).await;
                net.trickle(&on_host(id), "decode", PAYLOAD);
                assert!(matches!(next_control(holder).await, Control::Probe(0)));
                granted(holder).await;
            }
            ask(&other, epoch, 60, &kv, true).await;
            let answer = tokio::time::timeout(Duration::from_secs(15), other.recv());
            assert!(answer.await.is_err(), "a grant was too slow");
        })
        .await;
    });
}

/// A stop and a router cancellation refuse a waiting reservation at once.
#[test]
fn a_waiting_reservation_hears_a_cancellation_and_a_stop() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = long_prefilled(&mut scheduler);
    run(async {
        let net = Default::default();
        let router = endpoint(&net, "router").await;
        let holder = endpoint(&net, "holder").await;
        let late = endpoint(&net, "late").await;
        let later = endpoint(&net, "later").await;
        let mut decode = node(&net, ServingMode::DecodeOnly, "decode").await;
        decode.native = Some(native(FRAME));
        let shutdown = RoleShutdown::default();
        let peers = async {
            let epoch = epoch(&holder).await;
            for id in 1..=ROWS {
                ask(&holder, epoch, id, &kv, true).await;
                granted(&holder).await;
            }
            ask(&late, epoch, 8, &kv, true).await;
            ask(&later, epoch, 9, &kv, true).await;
            assert!(silent(&late, &router).await);
            let start = std::time::Instant::now();
            cancel_from_router(&router, 8).await;
            assert!(matches!(next_control(&late).await, Control::Reject(8)));
            shutdown.stop.cancel();
            assert!(matches!(next_control(&later).await, Control::Reject(9)));
            assert!(start.elapsed() < Duration::from_secs(10), "waited it out");
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
}

/// Run `peers` beside a decode node with `endpoint`, and stop it afterwards.
async fn beside(
    net: &crate::distributed::mock_transport::MockRouter,
    scheduler: &mut BatchScheduler,
    endpoint: native_handoff::Endpoint,
    peers: impl Future<Output = ()>,
) {
    let mut decode = node(net, ServingMode::DecodeOnly, "decode").await;
    decode.native = Some(endpoint);
    let shutdown = RoleShutdown::default();
    let (status, ()) = tokio::join!(
        decode.run_decode_role_networked(scheduler, &shutdown),
        async {
            peers.await;
            shutdown.stop.cancel();
        }
    );
    status.expect("a requested stop is not an error");
}

/// Hand off `kv` as request `id` and wait until it is imported.
async fn hand_off(peer: &MockTransport, epoch: u128, id: u64, kv: &Prefilled) {
    ask(peer, epoch, id, kv, true).await;
    let ticket = granted(peer).await;
    send_kv(peer, ticket, kv).await;
    let answer = control_among_results(peer).await;
    assert!(
        matches!(answer, Control::Status(t, Phase::Imported) if t == ticket),
        "{answer:?}"
    );
}

/// A payload in parts holds its slot from the grant through its import, and an
/// abort in the middle frees the slot, the bytes and the blocks.
#[test]
fn a_payload_in_parts_keeps_its_slot_until_its_import_is_aborted() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = long_prefilled(&mut scheduler);
    let before = live_blocks(&mut scheduler);
    run(async {
        let net = Default::default();
        let router = endpoint(&net, "router").await;
        let prefill = endpoint(&net, "prefill").await;
        let holder = endpoint(&net, "holder").await;
        let late = endpoint(&net, "late").await;
        let (_hook, midway) = StepHook::midway();
        beside(&net, &mut scheduler, native(FRAME), async {
            let epoch = epoch(&prefill).await;
            ask_with(&prefill, epoch, 2, &kv, |offer| {
                offer.version = native_handoff::VERSION_PARTS;
            })
            .await;
            let ticket = granted(&prefill).await;
            for id in 10..9 + ROWS {
                ask(&holder, epoch, id, &kv, true).await;
                granted(&holder).await;
            }
            ask(&late, epoch, 3, &kv, true).await;
            for part in split(&kv.0, ticket) {
                prefill.send("decode", part).await.unwrap();
            }
            midway.notified().await;
            assert!(silent(&late, &router).await);
            cancel_from_router(&router, 2).await;
            let answer = loop {
                match next_control(&prefill).await {
                    Control::Received(..) => {}
                    answer => break answer,
                }
            };
            assert!(matches!(answer, Control::Reject(2)), "{answer:?}");
            granted(&late).await;
        })
        .await;
    });
    assert_eq!(live_blocks(&mut scheduler), before);
}

/// A cancellation in the turn of the last step ends the import before that step,
/// and its sender gets one answer.
#[test]
fn a_cancellation_in_the_turn_of_the_last_step_is_answered_once() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = long_prefilled(&mut scheduler);
    let before = live_blocks(&mut scheduler);
    let steps = Rc::new(Cell::new(0));
    run(async {
        let net = Default::default();
        let router = endpoint(&net, "router").await;
        let prefill = endpoint(&net, "prefill").await;
        let last = Rc::new(Notify::new());
        let _hook = {
            let (steps, last) = (Rc::clone(&steps), Rc::clone(&last));
            StepHook::set(move || {
                steps.set(steps.get() + 1);
                if steps.get() == STEPS - 1 {
                    last.notify_one();
                }
            })
        };
        beside(&net, &mut scheduler, native(FRAME), async {
            let epoch = epoch(&prefill).await;
            ask(&prefill, epoch, 2, &kv, true).await;
            let ticket = granted(&prefill).await;
            send_kv(&prefill, ticket, &kv).await;
            last.notified().await;
            let cancel = Control::Cancel(ticket).encode().unwrap();
            prefill.send("decode", cancel).await.unwrap();
            assert!(matches!(
                next_control(&prefill).await,
                Control::Status(t, Phase::Cancelled) if t == ticket
            ));
            assert!(silent(&prefill, &router).await, "a second answer");
        })
        .await;
    });
    assert_eq!(steps.get(), STEPS - 1);
    assert_eq!(live_blocks(&mut scheduler), before);
}

/// A panic of the parse refuses that handoff alone.
#[test]
fn a_panic_in_the_parse_refuses_one_handoff() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = long_prefilled(&mut scheduler);
    run(async {
        let net = Default::default();
        let _router = endpoint(&net, "router").await;
        let prefill = endpoint(&net, "prefill").await;
        BEFORE_PARSE.set(Some(Box::new(|| panic!("a test panic"))));
        // The bytes come back too: there are only enough for one payload.
        beside(&net, &mut scheduler, budget(1, &kv), async {
            let epoch = epoch(&prefill).await;
            ask(&prefill, epoch, 2, &kv, true).await;
            let ticket = granted(&prefill).await;
            send_kv(&prefill, ticket, &kv).await;
            assert!(matches!(next_control(&prefill).await, Control::Reject(2)));
            hand_off(&prefill, epoch, 3, &kv).await;
        })
        .await;
    });
}

/// A parse cannot be interrupted. While one runs for a grant that has ended, its
/// bytes stay charged and no second one starts.
#[test]
fn an_abandoned_parse_delays_the_next_one() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = long_prefilled(&mut scheduler);
    run(async {
        let net = Default::default();
        let router = endpoint(&net, "router").await;
        let first = endpoint(&net, "first").await;
        let second = endpoint(&net, "second").await;
        let third = endpoint(&net, "third").await;
        let (release, held) = std::sync::mpsc::channel::<()>();
        BEFORE_PARSE.set(Some(Box::new(move || {
            let _ = held.recv();
        })));
        beside(&net, &mut scheduler, budget(2, &kv), async {
            let epoch = epoch(&first).await;
            ask(&first, epoch, 2, &kv, true).await;
            let ticket = granted(&first).await;
            send_kv(&first, ticket, &kv).await;
            assert!(silent(&first, &router).await);
            let started = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&started);
            BEFORE_PARSE.set(Some(Box::new(move || flag.store(true, Ordering::Relaxed))));
            cancel_from_router(&router, 2).await;
            assert!(matches!(next_control(&first).await, Control::Reject(2)));

            ask(&second, epoch, 3, &kv, true).await;
            let ticket = granted(&second).await;
            ask(&third, epoch, 4, &kv, true).await;
            assert!(silent(&third, &router).await);
            send_kv(&second, ticket, &kv).await;
            assert!(silent(&second, &router).await);
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(!started.load(Ordering::Relaxed), "a second parse runs");

            release.send(()).unwrap();
            assert!(matches!(
                next_control(&second).await,
                Control::Status(t, Phase::Imported) if t == ticket
            ));
            let ticket = granted(&third).await;
            send_kv(&third, ticket, &kv).await;
            assert!(matches!(
                next_control(&third).await,
                Control::Status(t, Phase::Imported) if t == ticket
            ));
        })
        .await;
    });
}

/// Three peers that stopped reading hold up neither the loop nor the answer of a
/// fourth, whether they all get a slot or are all refused. Their grants end.
#[test]
fn peers_that_stopped_reading_delay_no_other_answer() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = long_prefilled(&mut scheduler);
    for refused in [false, true] {
        // The paused clock moves only while everything waits.
        run_paused(async {
            let net = Default::default();
            let router = endpoint(&net, "router").await;
            let good = endpoint(&net, &on_host(91)).await;
            let mut stalled = Vec::new();
            for i in 0..3 {
                let one_slot = MockTransportConfig {
                    channel_buffer: 1,
                    ..Default::default()
                };
                let name = on_host(80 + i);
                stalled.push(MockTransport::new(name.clone(), net.clone(), one_slot).await);
                let filler = Control::Probe(0).encode().unwrap();
                router.send(&name, filler).await.unwrap();
            }
            beside(&net, &mut scheduler, native(FRAME), async {
                let epoch = epoch(&good).await;
                let holders = holders(&net, epoch, &kv).await;
                for (id, peer) in (10..).zip(&stalled) {
                    ask(peer, epoch, id, &kv, true).await;
                }
                ask(&good, epoch, 20, &kv, true).await;
                assert!(silent(&good, &router).await);
                let start = tokio::time::Instant::now();
                if refused {
                    let answer = tokio::select! {
                        answer = next_control(&good) => answer,
                        () = keep_sending(&net) => unreachable!(),
                    };
                    assert!(matches!(answer, Control::NoSlot(20, 20)));
                    let waited = start.elapsed().as_secs();
                    assert!((19..=25).contains(&waited), "{waited} s");
                    return;
                }
                for id in 1..=ROWS {
                    cancel_from_router(&router, id).await;
                }
                assert!(silent(&good, &router).await);
                assert_eq!(start.elapsed(), Duration::ZERO, "the loop waited");
                granted(&good).await;
                // One deadline of 3 s for the first, one for the others.
                let waited = start.elapsed().as_secs();
                assert!(waited <= 6, "{waited} s");
                // The slots of the three are free again.
                tokio::time::sleep(Duration::from_secs(4)).await;
                let holder = &holders[0];
                for id in 30..29 + ROWS {
                    ask(holder, epoch, id, &kv, true).await;
                    let answer = loop {
                        match next_control(holder).await {
                            Control::Reject(attempt) if attempt <= u128::from(ROWS) => {}
                            answer => break answer,
                        }
                    };
                    assert!(matches!(answer, Control::Status(_, Phase::Reserved)));
                }
            })
            .await;
        });
    }
}

/// With turns of over a second the housekeeping is due in every one. The loop
/// still takes the frames that arrive.
#[test]
fn slow_turns_do_not_shut_out_new_frames() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    run_paused(async {
        let net = Default::default();
        let _router = endpoint(&net, "router").await;
        let prefill = endpoint(&net, "prefill").await;
        let other = endpoint(&net, "other").await;
        // Sending the token of the stream takes this long.
        let slow = MockTransportConfig {
            latency: Duration::from_millis(1100),
            ..Default::default()
        };
        let slow = MockTransport::new("decode".to_owned(), net.clone(), slow).await;
        let mut decode = ServingCoordinator::new(ServingMode::DecodeOnly, Box::new(slow), "decode");
        decode.native = Some(native(FRAME));
        let shutdown = RoleShutdown::default();
        let peers = async {
            start_stream_within(&prefill, &short, ENDLESS, FRAME).await;
            let answered = tokio::time::timeout(Duration::from_secs(30), epoch(&other)).await;
            shutdown.stop.cancel();
            answered.expect("the frame is taken");
        };
        let (status, ()) = tokio::join!(
            decode.run_decode_role_networked(&mut scheduler, &shutdown),
            peers
        );
        status.expect("a requested stop is not an error");
    });
}

/// While a grant waits for its KV and nothing decodes, the GPU gets a bit of
/// work twice a second, and none otherwise.
#[test]
fn a_waiting_grant_keeps_the_gpu_mapping() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !mlxcel_core::metal_is_available() {
        return;
    }
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let short = prefilled(&mut scheduler);
    let kv = long_prefilled(&mut scheduler);
    run_paused(async {
        let net = Default::default();
        let router = endpoint(&net, "router").await;
        let prefill = endpoint(&net, "prefill").await;
        let holder = endpoint(&net, "holder").await;
        beside(&net, &mut scheduler, native(FRAME), async {
            let submitted = async |seconds| {
                GPU_SUBMISSIONS.set(0);
                tokio::time::sleep(Duration::from_secs(seconds)).await;
                GPU_SUBMISSIONS.get()
            };
            let epoch = epoch(&holder).await;
            assert_eq!(submitted(5).await, 0);
            GPU_SUBMISSIONS.set(0);
            ask(&holder, epoch, 2, &kv, true).await;
            granted(&holder).await;
            assert!(silent(&holder, &router).await);
            assert_eq!(GPU_SUBMISSIONS.get(), 1, "the first is not at once");
            let count = submitted(5).await;
            assert!((9..=11).contains(&count), "{count}");
            cancel_from_router(&router, 2).await;
            assert!(matches!(next_control(&holder).await, Control::Reject(2)));
            assert_eq!(submitted(5).await, 0);

            start_stream_within(&prefill, &short, 1000, FRAME).await;
            ask(&holder, epoch, 3, &kv, true).await;
            GPU_SUBMISSIONS.set(0);
            granted(&holder).await;
            assert_eq!(GPU_SUBMISSIONS.get(), 0, "a stream is decoding");
        })
        .await;
    });
}
