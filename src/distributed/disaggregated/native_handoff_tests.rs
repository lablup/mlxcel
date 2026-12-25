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

//! Native transfer lifecycle, admission and transport tests.

use super::super::coordinator::disaggregated_role_transport_config;
use super::super::serving_protocol::sampling_to_serializable;
use crate::distributed::cluster_auth::{ClusterAuth, ClusterSecret};
use crate::distributed::tcp_transport::TcpTransport;
use crate::distributed::transport::Transport;
use mlxcel_core::generate::SamplingConfig;
use std::sync::Arc;

use super::super::source::PACE_GRACE_SWEEPS;
use super::parts_tests::{EPOCH, ROUTER, bytes};
use super::*;
use crate::distributed::handshake_warn::reset_handshake_warn;
use crate::distributed::test_log::Log;

#[test]
fn checkpoint_binds_tokenizer_stop_ids_and_scaled_adapters() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path();
    std::fs::write(model.join("model.safetensors"), b"weights").unwrap();
    std::fs::write(model.join("tokenizer.json"), b"{}").unwrap();
    let digest = |adapters: &[crate::lora::LoraAdapterSpec]| {
        Checkpoint {
            model,
            adapter: None,
            adapters,
        }
        .digest()
        .unwrap()
    };
    let base = digest(&[]);
    let config = model.join("generation_config.json");
    std::fs::write(config, br#"{"eos_token_id":7}"#).unwrap();
    let eos = digest(&[]);
    assert_ne!(base, eos);
    std::fs::write(model.join("tokenizer.json"), b"[]").unwrap();
    let changed = digest(&[]);
    assert_ne!(changed, eos);
    let path = model.join("adapter.bin");
    std::fs::write(&path, b"lora").unwrap();
    let mut spec = crate::lora::LoraAdapterSpec {
        path,
        scale: 1.0,
        apply: true,
    };
    let fused = digest(std::slice::from_ref(&spec));
    assert_ne!(changed, fused);
    spec.scale = 0.5;
    assert_ne!(fused, digest(std::slice::from_ref(&spec)));
    spec.apply = false;
    assert_eq!(changed, digest(&[spec]));
}

#[test]
fn small_clock_skew_preserves_both_deadlines() {
    for receiver_ms in [8_000, 12_000] {
        let now = Instant::now();
        let mut r = Reservations::new(2, [3; 32], 1, 1, 8);
        let mut a = offer(1);
        a.expires_ms = 10_000 + OFFER_TTL_MS;
        r.reserve("p", a.clone(), receiver_ms, now).unwrap();
        let until = r.entries[&a.request].until;
        assert!(until > now + Duration::from_secs(55));
        assert!(until <= now + Duration::from_secs(60));
        r.expire(until);
        assert!(r.entries.is_empty());
    }
}

fn offer(id: u64) -> Offer {
    Offer {
        request: Request {
            router_epoch: EPOCH,
            id,
            tenant: [5; 32],
        },
        attempt: 1,
        receiver_epoch: 2,
        version: 1,
        profile: None,
        model_layout: [3; 32],
        prompt_tokens: 5,
        payload_bytes: 8,
        payload_digest: [4; 32],
        metadata_digest: [6; 32],
        expires_ms: 1100,
        explain: false,
        limits: false,
    }
}

#[test]
fn conflicting_capabilities_and_capacity_do_not_displace_a_lease() {
    let now = Instant::now();
    let mut r = Reservations::new(2, [3; 32], 2, 1, 16);
    let a = offer(1);
    for invalid in [
        Offer {
            version: 2,
            ..a.clone()
        },
        Offer {
            receiver_epoch: 1,
            ..a.clone()
        },
        Offer {
            model_layout: [0; 32],
            ..a.clone()
        },
        Offer {
            payload_bytes: 17,
            ..a.clone()
        },
        Offer {
            expires_ms: 61001,
            ..a.clone()
        },
    ] {
        assert!(r.reserve("p", invalid, 1000, now).is_err());
    }
    assert!(r.entries.is_empty());
    r.reserve("p", a.clone(), 1000, now).unwrap();
    assert!(r.reserve("p", offer(2), 1000, now).is_err());
    assert!(
        r.reserve(
            "p",
            Offer {
                payload_digest: [0; 32],
                ..a.clone()
            },
            1000,
            now
        )
        .is_err()
    );
    r.advance("p", &a, Phase::Cancelled, now).unwrap();
    r.reserve("p", offer(2), 1000, now).unwrap();
    r.advance("p", &offer(2), Phase::Cancelled, now).unwrap();
    assert!(r.reserve("p", offer(3), 1000, now).is_err());
}

#[test]
fn duplicate_ack_never_activates_twice() {
    let now = Instant::now();
    let mut r = Reservations::new(2, [3; 32], 2, 1, 8);
    let a = offer(1);
    assert_eq!(r.reserve("p", a.clone(), 1000, now), Ok(Phase::Reserved));
    assert!(r.advance("q", &a, Phase::Imported, now).is_err());
    let mut other = a.clone();
    other.attempt += 1;
    assert!(r.reserve("p", other, 1000, now).is_err());
    assert_eq!(r.advance("p", &a, Phase::Imported, now), Ok(true));
    assert_eq!(r.advance("p", &a, Phase::Imported, now), Ok(false));
    assert_eq!(r.advance("p", &a, Phase::Active, now), Ok(true));
    assert_eq!(r.advance("p", &a, Phase::Released, now), Ok(true));
    assert_eq!(r.advance("p", &a, Phase::Imported, now), Ok(false));
    assert_eq!(r.reserve("p", a, 1001, now), Ok(Phase::Released));
}

#[test]
fn cancelled_and_expired_attempts_cannot_import() {
    let now = Instant::now();
    let mut r = Reservations::new(2, [3; 32], 2, 2, 15);
    let a = offer(1);
    let b = offer(2);
    r.reserve("p", a.clone(), 1000, now).unwrap();
    assert!(r.reserve("p", b.clone(), 1000, now).is_err());
    assert_eq!(r.advance("p", &a, Phase::Cancelled, now), Ok(true));
    assert!(r.advance("p", &a, Phase::Imported, now).is_err());
    r.reserve("p", b.clone(), 1000, now).unwrap();
    let end = now + Duration::from_millis(100);
    assert!(r.advance("p", &b, Phase::Imported, end).is_err());
    assert!(r.reserve("p", b.clone(), 1100, end).is_err());
    assert!(r.reserve("p", b, 1000, end).is_err());
    assert!(r.entries.is_empty());
}

pub(super) fn prepared() -> (Offer, DecodeMetaFrame, Bytes) {
    let meta = DecodeMetaFrame {
        router_epoch: EPOCH,
        request_id: 1,
        max_tokens: 4,
        sampling: sampling_to_serializable(&SamplingConfig::greedy()),
        reply_to: ROUTER.into(),
    };
    let data = Bytes::from_static(b"abcdefgh");
    let mut a = offer(1);
    a.attempt = u128::MAX;
    a.payload_digest = *blake3::hash(&data).as_bytes();
    a.metadata_digest = *blake3::hash(&serde_json::to_vec(&meta).unwrap()).as_bytes();
    (a, meta, data)
}

#[test]
fn ticket_metadata_binds_accepted_feedback_and_requires_matching_policy() {
    use mlxcel_core::sampling_row_step::RowSampler;
    let (mut offer, mut meta, data) = prepared();
    let config = SamplingConfig {
        mirostat: 2,
        temperature: 0.8,
        ..Default::default()
    };
    meta.sampling = sampling_to_serializable(&config);
    let feedback = Some(AcceptedFeedback::Mirostat { mu: 9.25 });
    let encode = |feedback| {
        serde_json::to_vec(&Header {
            meta: &meta,
            feedback,
        })
        .unwrap()
    };
    let bytes = encode(feedback);
    offer.metadata_digest = *blake3::hash(&bytes).as_bytes();
    for (header, ok) in [(encode(None), false), (bytes, true)] {
        let now = Instant::now();
        let mut r = Reservations::new(2, [3; 32], 2, 1, 8);
        let Control::Status(ticket, Phase::Reserved) =
            r.prepare("p", offer.clone(), 1000, now).unwrap()
        else {
            panic!()
        };
        let result = r.import(
            "p",
            &header,
            ticket.payload(data.clone()),
            now,
            |h, _, _| {
                assert!(ok);
                assert_eq!(h.feedback, feedback);
                let policy =
                    super::super::serving_protocol::sampling_from_serializable(&h.meta.sampling);
                let row = RowSampler::resume(&policy, h.feedback).unwrap();
                assert_eq!(row.accepted_feedback().unwrap(), feedback);
                Ok(())
            },
        );
        assert_eq!(result.is_ok(), ok);
    }
    assert!(RowSampler::resume(&config, None).is_err());
    assert!(RowSampler::resume(&SamplingConfig::greedy(), feedback).is_err());
    assert!(
        RowSampler::resume(&config, Some(AcceptedFeedback::Mirostat { mu: f32::NAN })).is_err()
    );
    let adaptive = SamplingConfig {
        adaptive_target: 0.25,
        temperature: 0.8,
        ..Default::default()
    };
    assert!(RowSampler::resume(&adaptive, feedback).is_err());
    for (weighted_sum, total_weight) in [(0.0, 0.0), (2.0, 1.0), (f32::NAN, 1.0)] {
        assert!(
            RowSampler::resume(
                &adaptive,
                Some(AcceptedFeedback::Adaptive {
                    weighted_sum,
                    total_weight
                })
            )
            .is_err()
        );
    }
}

#[test]
fn bad_payload_releases_capacity_and_stale_grants_cannot_consume_new_attempts() {
    let now = Instant::now();
    let mut r = Reservations::new(2, [3; 32], 4, 1, 8);
    let (mut a, meta, data) = prepared();
    let meta = serde_json::to_vec(&meta).unwrap();
    let Control::Status(old, Phase::Reserved) = r.prepare("p", a.clone(), 1000, now).unwrap()
    else {
        panic!()
    };
    let reject = |_, _: Bytes, _| -> anyhow::Result<()> { panic!("must not import") };
    assert!(
        r.import("q", &meta, old.payload(data.clone()), now, reject)
            .is_err()
    );
    assert!(
        r.import("p", &meta, old.payload(data.slice(..4)), now, reject)
            .is_err()
    );
    assert_eq!(r.entries[&a.request].phase, Phase::Cancelled);
    let later = now + Duration::from_millis(100);
    assert!(r.prepare("p", a.clone(), 1100, later).is_err());
    a.attempt = 2;
    a.expires_ms += 100;
    let Control::Status(new, Phase::Reserved) = r.prepare("p", a.clone(), 1100, later).unwrap()
    else {
        panic!()
    };
    assert!(r.transition("p", old, Phase::Cancelled, later).is_err());
    assert!(
        r.import("p", &meta, old.payload(data.clone()), later, reject)
            .is_err()
    );
    assert_eq!(r.entries[&a.request].phase, Phase::Reserved);
    assert!(
        r.import(
            "p",
            &meta,
            new.payload(data),
            later,
            |_, _, _| -> anyhow::Result<()> { anyhow::bail!("pool full") }
        )
        .is_err()
    );
    assert_eq!(r.entries[&a.request].phase, Phase::Cancelled);
}

#[test]
fn grant_binds_exact_wire_metadata_before_restoring() {
    let now = Instant::now();
    let (mut a, meta, data) = prepared();
    let canonical = serde_json::to_vec(&meta).unwrap();
    let mut wire = canonical.clone();
    wire.push(b' ');
    a.metadata_digest = *blake3::hash(&wire).as_bytes();
    for (header, expected) in [(&canonical, Phase::Cancelled), (&wire, Phase::Imported)] {
        let mut r = Reservations::new(2, [3; 32], 2, 1, 8);
        let Control::Status(ticket, Phase::Reserved) =
            r.prepare("p", a.clone(), 1000, now).unwrap()
        else {
            panic!()
        };
        let result = r.import(
            "p",
            header,
            ticket.payload(data.clone()),
            now,
            |_, _, boundary| {
                assert_eq!(expected, Phase::Imported);
                assert_eq!(boundary, 5);
                Ok(())
            },
        );
        assert_eq!(result.is_ok(), expected == Phase::Imported);
        assert_eq!(r.entries[&a.request].phase, expected);
    }
}

#[tokio::test]
async fn tcp_grant_binds_authenticated_sender_and_imports_once() {
    let auth = Arc::new(ClusterAuth::new(&ClusterSecret::random()));
    let bind = || disaggregated_role_transport_config("127.0.0.1:0".parse().unwrap(), auth.clone());
    let p = TcpTransport::bind(bind()).await.unwrap();
    let d = TcpTransport::bind(bind()).await.unwrap();
    let dest = d.local_addr().unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        let mut r = Reservations::new(2, [3; 32], 2, 1, 8);
        let (mut a, mut meta, data) = prepared();
        a.request.tenant = *blake3::hash(meta.reply_to.as_bytes()).as_bytes();
        a.expires_ms = wall_ms().unwrap() + 30_000;
        let owner = p.local_addr().unwrap();
        // A short KV body must free the only transfer slot immediately,
        // without dropping its replay fence or poisoning the TCP stream.
        let mut imports = 0;
        for id in 1..=2 {
            meta.request_id = id;
            a.request.id = id;
            a.attempt = u128::MAX - (id - 1) as u128;
            let header = serde_json::to_string(&meta).unwrap();
            a.metadata_digest = *blake3::hash(header.as_bytes()).as_bytes();
            p.send(&dest, Control::Reserve(a.clone(), header).encode().unwrap())
                .await
                .unwrap();
            let (peer, msg) = d.recv().await.unwrap();
            assert_eq!(peer, owner);
            let reply = r.handle(&peer, msg).unwrap();
            d.send(&owner, reply.encode().unwrap()).await.unwrap();
            let (peer, msg) = p.recv().await.unwrap();
            assert_eq!(peer, dest);
            let Control::Status(t, Phase::Reserved) = Control::decode(msg).unwrap() else {
                panic!()
            };
            assert_eq!(t.attempt, a.attempt);
            if id == 1 {
                p.send(&dest, t.payload(data.slice(..4))).await.unwrap();
                let (from, frame) = d.recv().await.unwrap();
                let (_, payload) = r.metadata(&from, &t.tag()).unwrap();
                let result = r.import(
                    &from,
                    &payload,
                    frame,
                    Instant::now(),
                    |_, _, _| -> anyhow::Result<()> { panic!("short body reached restore") },
                );
                assert!(result.is_err());
                assert_eq!(r.entries[&a.request].phase, Phase::Cancelled);
                continue;
            }
            for first in [true, false] {
                p.send(&dest, t.payload(data.clone())).await.unwrap();
                let (from, frame) = d.recv().await.unwrap();
                assert_eq!(from, owner);
                let (_, payload) = r.metadata(&from, &t.tag()).unwrap();
                let now = Instant::now();
                let (ack, id) = r
                    .import(&from, &payload, frame, now, |m, kv, boundary| {
                        assert_eq!(boundary, 5);
                        assert_eq!(m.meta.request_id, 2);
                        assert_eq!(kv, data.as_ref());
                        imports += 1;
                        Ok(42)
                    })
                    .unwrap();
                assert_eq!(id, first.then_some(42));
                d.send(&owner, ack.encode().unwrap()).await.unwrap();
                let (from, msg) = p.recv().await.unwrap();
                assert_eq!(from, dest);
                let Control::Status(ticket, Phase::Imported) = Control::decode(msg).unwrap() else {
                    panic!()
                };
                assert_eq!(ticket, t);
            }
            assert_eq!(imports, 1);
            let now = Instant::now();
            assert!(r.transition(&owner, t, Phase::Active, now).unwrap());
            assert!(!r.transition(&owner, t, Phase::Active, now).unwrap());
            let later = now + Duration::from_secs(31);
            r.expire(later);
            assert!(r.transition(&owner, t, Phase::Released, later).unwrap());
            r.expire(later);
        }
        assert!(r.entries.is_empty());
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn negotiate_over_tcp_preserves_queued_request_and_ignores_old_ack() {
    exercise_grants(Policy::Tcp, Policy::Tcp, false, 10).await;
}

#[tokio::test]
async fn preferred_nixl_falls_back_before_registration() {
    exercise_grants(Policy::Prefer, Policy::Tcp, false, 10).await;
}

#[tokio::test]
#[ignore = "requires MLXCEL_NIXL_PYTHON with qualified Linux aarch64 NIXL wheel"]
async fn authenticated_grants_move_only_descriptors_over_control() {
    exercise_grants(Policy::Required, Policy::Required, true, 90).await;
}

async fn exercise_grants(sender_policy: Policy, receiver_policy: Policy, bulk: bool, timeout: u64) {
    let auth = Arc::new(ClusterAuth::new(&ClusterSecret::random()));
    let bind = || disaggregated_role_transport_config("127.0.0.1:0".parse().unwrap(), auth.clone());
    let p = TcpTransport::bind(bind()).await.unwrap();
    let d = TcpTransport::bind(bind()).await.unwrap();
    let dest = d.local_addr().unwrap();
    let owner = p.local_addr().unwrap();
    let (mut a, meta, data) = prepared();
    a.request.tenant = *blake3::hash(meta.reply_to.as_bytes()).as_bytes();
    let queued = PrefillRequestFrame {
        router_epoch: EPOCH,
        request_id: 8,
        prompt_tokens: vec![1, 2],
        sampling: sampling_to_serializable(&SamplingConfig::greedy()),
        max_tokens: 8,
        reply_to: ROUTER.into(),
        decode_target: None,
    };
    let sender = async {
        let mut inbox = Inbox::default();
        for id in 1..=2 {
            let mut header = meta.clone();
            header.request_id = id;
            let transfer = Transfer {
                request: Request { id, ..a.request },
                layout: a.model_layout,
                prompt: 5,
                metadata: &header,
                feedback: None,
                bytes: data.clone(),
                max_frame: 256 << 20,
            };
            transfer
                .send(&p, &dest, &mut inbox, sender_policy)
                .await
                .unwrap();
        }
        assert_eq!(inbox.len(), 1);
        let (_, TransportMessage::Control { payload, .. }) = inbox.pop_front().unwrap() else {
            panic!()
        };
        assert_eq!(PrefillRequestFrame::decode(&payload).unwrap().request_id, 8);
    };
    let receiver = async {
        let mut leases = Reservations::new(2, [3; 32], 2, 1, 8);
        leases.policy = receiver_policy;
        for id in 1..=2 {
            for stage in 0..2 {
                let (peer, frame) = d.recv().await.unwrap();
                assert_eq!(peer, owner);
                if stage == 0 && id == 1 {
                    d.send(&owner, queued.encode().unwrap()).await.unwrap();
                }
                let reply = leases.handle(&peer, frame).unwrap();
                d.send(&owner, reply.encode().unwrap()).await.unwrap();
                // A repeated reservation reply must not cancel the row
                // while P is waiting for the import acknowledgement.
                if stage == 1 && id == 1 {
                    d.send(&owner, reply.encode().unwrap()).await.unwrap();
                }
            }
            let (peer, frame) = d.recv().await.unwrap();
            let frame = if bulk {
                let Control::Read(t, desc) = Control::decode(frame).unwrap() else {
                    panic!("TCP fallback")
                };
                leases.start(&peer, t, desc).unwrap();
                let (from, grant, bytes) = leases.completion().await;
                assert_eq!(from, peer);
                assert_eq!(grant, t);
                grant.payload(bytes.unwrap())
            } else {
                frame
            };
            let TransportMessage::TensorData { ref tensor_id, .. } = frame else {
                panic!()
            };
            let (ticket, header) = leases.metadata(&peer, tensor_id).unwrap();
            assert_eq!(leases.uses_nixl(ticket), bulk);
            let (ack, row) = leases
                .import(&peer, &header, frame, Instant::now(), |m, kv, n| {
                    assert_eq!(m.meta.request_id, id);
                    assert_eq!(kv, data.as_ref());
                    assert_eq!(n, 5);
                    Ok(id)
                })
                .unwrap();
            assert_eq!(row, Some(id));
            d.send(&owner, ack.encode().unwrap()).await.unwrap();
            if id == 1 {
                d.send(&owner, ack.encode().unwrap()).await.unwrap();
            }
            for phase in [Phase::Active, Phase::Released] {
                assert!(
                    leases
                        .transition(&peer, ticket, phase, Instant::now())
                        .unwrap()
                );
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(timeout), async {
        tokio::join!(sender, receiver)
    })
    .await
    .unwrap();
}

#[test]
fn refuse_wrong_tenant_and_replay_after_expiry_without_taking_slot() {
    let mut leases = Reservations::new(2, [3; 32], 1, 1, 8);
    let (mut offer, meta, _) = prepared();
    let metadata = serde_json::to_string(&meta).unwrap();
    let reserve = |a| Control::Reserve(a, metadata.clone()).encode().unwrap();
    offer.expires_ms = wall_ms().unwrap() + 10_000;
    assert!(matches!(
        leases.handle("p", reserve(offer.clone())).unwrap(),
        Control::Reject(_)
    ));
    offer.request.tenant = *blake3::hash(meta.reply_to.as_bytes()).as_bytes();
    // The metadata names another router than the grant (#4428).
    let mut foreign = offer.clone();
    foreign.request.router_epoch = RouterEpoch::for_tests(11);
    reset_handshake_warn(HandshakeWarnClass::HandoffPart);
    let (log, collecting) = Log::collect();
    assert!(matches!(
        leases.handle("p", reserve(foreign)).unwrap(),
        Control::Reject(_)
    ));
    drop(collecting);
    let log = log.text();
    let line = log.lines().find(|l| l.contains("handoff metadata of p"));
    let line = line.expect("a version mismatch leaves a trace");
    assert!(line.contains(" WARN ") && line.contains("another mlxcel version"));
    assert!(!log.contains("router_epoch") && !log.contains(&meta.reply_to));
    let mut expired = offer.clone();
    expired.expires_ms = wall_ms().unwrap().saturating_sub(1);
    assert!(matches!(
        leases.handle("p", reserve(expired)).unwrap(),
        Control::Reject(_)
    ));
    assert!(leases.entries.is_empty());
    let Control::Status(ticket, Phase::Reserved) = leases.handle("p", reserve(offer)).unwrap()
    else {
        panic!()
    };
    let cancel = || Control::Cancel(ticket).encode().unwrap();
    assert!(leases.handle("other", cancel()).is_err());
    assert!(matches!(
        leases.handle("p", cancel()).unwrap(),
        Control::Status(_, Phase::Cancelled)
    ));
}

#[test]
fn router_cancellation_fences_early_and_active_imports() {
    use super::super::serving_protocol::cancel_request;
    let (mut offer, meta, _) = prepared();
    let TransportMessage::Control { payload, .. } = cancel_request(meta.key()) else {
        panic!()
    };
    offer.request.tenant = *blake3::hash(meta.reply_to.as_bytes()).as_bytes();
    let now = Instant::now();
    let mut early = Reservations::new(2, [3; 32], 2, 1, 8);
    assert_eq!(early.cancel_router(ROUTER, &payload).unwrap(), None);
    assert!(early.prepare("p", offer.clone(), 1000, now).is_err());
    let mut active = Reservations::new(2, [3; 32], 2, 1, 8);
    let Control::Status(ticket, Phase::Reserved) =
        active.prepare("p", offer.clone(), 1000, now).unwrap()
    else {
        panic!()
    };
    for phase in [Phase::Imported, Phase::Active] {
        assert!(active.transition("p", ticket, phase, now).unwrap());
    }
    assert_eq!(active.cancel_router("other", &payload).unwrap(), None);
    assert_eq!(active.entries[&offer.request].phase, Phase::Active);
    assert_eq!(
        active.cancel_router(ROUTER, &payload).unwrap(),
        Some(ticket)
    );
    assert_eq!(active.entries[&offer.request].phase, Phase::Cancelled);
    assert_eq!(active.cancel_router(ROUTER, &payload).unwrap(), None);
}

#[test]
fn early_cancellation_saturation_preserves_deadlines_and_active_ownership() {
    use super::super::serving_protocol::cancel_request;
    let payload = |id| {
        let request = RequestKey {
            router_epoch: EPOCH,
            request_id: id,
        };
        let TransportMessage::Control { payload, .. } = cancel_request(request) else {
            panic!()
        };
        payload
    };
    let mut leases = Reservations::new(2, [3; 32], 1, 1, 8);
    let now = Instant::now();
    let mut a = offer(1);
    a.request.tenant = *blake3::hash(ROUTER.as_bytes()).as_bytes();
    leases.reserve("p", a.clone(), 1000, now).unwrap();
    for phase in [Phase::Imported, Phase::Active] {
        leases.advance("p", &a, phase, now).unwrap();
    }
    leases.cancel_router(ROUTER, &payload(2)).unwrap();
    let fences = leases.cancelled.clone();
    assert!(leases.cancel_router(ROUTER, &payload(3)).is_err());
    assert_eq!(leases.cancel_router(ROUTER, &payload(2)).unwrap(), None);
    assert_eq!(leases.cancelled, fences);
    assert_eq!(leases.entries[&a.request].phase, Phase::Active);
    let ticket = leases.entries[&a.request].ticket;
    assert_eq!(
        leases.cancel_router(ROUTER, &payload(1)).unwrap(),
        Some(ticket)
    );
    leases.expire(fences.values().next().unwrap().0);
    assert!(leases.entries.is_empty() && leases.cancelled.is_empty());
}

#[test]
fn import_cannot_be_acknowledged_after_a_slow_restore() {
    let now = Instant::now();
    let mut r = Reservations::new(2, [3; 32], 1, 1, 8);
    let Control::Status(t, _) = r.prepare("p", offer(1), 1000, now).unwrap() else {
        panic!()
    };
    assert!(r.import_deadline(t, now).is_none());
    r.transition("p", t, Phase::Imported, now).unwrap();
    let until = now + Duration::from_millis(100);
    assert_eq!(r.import_deadline(t, now), Some(until));
    assert!(r.import_deadline(t, until).is_none());
    // Even a successful ACK write may finish at the deadline.
    assert!(r.transition("p", t, Phase::Active, until).is_err());
    r.expire(until);
    assert!(r.prepare("p", offer(1), 1000, until).is_err());
    let mut next = offer(2);
    next.expires_ms = 1200;
    assert!(r.prepare("p", next, 1100, until).is_ok());
}

#[tokio::test]
async fn full_prefill_queue_rejects_only_excess_request() {
    let auth = Arc::new(ClusterAuth::new(&ClusterSecret::random()));
    let bind = || disaggregated_role_transport_config("127.0.0.1:0".parse().unwrap(), auth.clone());
    let p = TcpTransport::bind(bind()).await.unwrap();
    let d = TcpTransport::bind(bind()).await.unwrap();
    let dest = d.local_addr().unwrap();
    let owner = p.local_addr().unwrap();
    // A router bound to every interface gets this answer too (#4427).
    let port = dest.rsplit_once(':').unwrap().1;
    let request = PrefillRequestFrame {
        router_epoch: EPOCH,
        request_id: 42,
        prompt_tokens: vec![1],
        max_tokens: 2,
        reply_to: format!("0.0.0.0:{port}"),
        decode_target: None,
        sampling: sampling_to_serializable(&SamplingConfig::greedy()),
    };
    let mut inbox: Inbox = (0..64)
        .map(|_| (dest.clone(), request.encode().unwrap()))
        .collect();
    // Another port, where a node listens, and another IP get no answer.
    let other = TcpTransport::bind(bind()).await.unwrap();
    let foreign = [other.local_addr().unwrap(), format!("127.0.0.2:{port}")];
    let (log, _collecting) = Log::collect();
    tokio::time::timeout(Duration::from_secs(5), async {
        for reply_to in foreign {
            let foreign = PrefillRequestFrame {
                request_id: 41,
                reply_to,
                ..request.clone()
            };
            d.send(&owner, foreign.encode().unwrap()).await.unwrap();
        }
        d.send(&owner, request.encode().unwrap()).await.unwrap();
        d.send(
            &owner,
            Control::Capabilities(7, 2, [3; 32], 8).encode().unwrap(),
        )
        .await
        .unwrap();
        assert!(matches!(
            reply(&p, &dest, &mut inbox, 7).await.unwrap(),
            Control::Capabilities(7, 2, _, 8)
        ));
        assert_eq!(inbox.len(), 64);
        let (from, TransportMessage::Control { payload, .. }) = d.recv().await.unwrap() else {
            panic!()
        };
        assert_eq!(from, owner);
        let err = ResultFrame::decode(&payload).unwrap();
        assert_eq!((err.request_id, err.router_epoch), (42, EPOCH));
        assert!(err.done && err.error.as_deref() == Some("prefill queue full"));
    })
    .await
    .unwrap();
    let dropped = "request 41 dropped, its return address";
    assert_eq!(log.text().matches(dropped).count(), 2);
    let stray = tokio::time::timeout(Duration::from_millis(100), other.recv()).await;
    assert!(
        stray.is_err(),
        "the refusal went to the address in the frame"
    );
}

/// The operator may write the address of a decode node in another form than the
/// authenticated one.
#[tokio::test]
async fn answers_of_a_decode_node_match_its_address_in_another_form() {
    use crate::distributed::mock_transport::{MockRouter, MockTransport};
    let net = MockRouter::new();
    let node = |name: &str| MockTransport::new(name.to_owned(), net.clone(), Default::default());
    let prefill = node("prefill").await;
    let decode = node("10.0.0.2:8304").await;
    let stranger = node("10.0.0.3:8304").await;
    for (from, epoch) in [(&stranger, 1), (&decode, 2)] {
        let answer = Control::Capabilities(7, epoch, [3; 32], 8)
            .encode()
            .unwrap();
        from.send("prefill", answer).await.unwrap();
    }
    let peer = "[::ffff:10.0.0.2]:8304";
    let mut inbox = Inbox::default();
    let answer = reply(&prefill, peer, &mut inbox, 7);
    let answer = tokio::time::timeout(Duration::from_secs(5), answer).await;
    let answer = answer.expect("the answer is recognized").unwrap();
    assert!(matches!(answer, Control::Capabilities(7, 2, ..)));
}

/// The address of a decode node with an unspecified IP is no pattern that every
/// member with that port matches.
#[tokio::test]
async fn an_unspecified_decode_address_accepts_no_answer_of_another_node() {
    use crate::distributed::mock_transport::{MockRouter, MockTransport};
    let net = MockRouter::new();
    let node = |name: &str| MockTransport::new(name.to_owned(), net.clone(), Default::default());
    let prefill = node("prefill").await;
    let stranger = node("10.0.0.3:8304").await;
    let answer = Control::Capabilities(7, 1, [3; 32], 8).encode().unwrap();
    stranger.send("prefill", answer).await.unwrap();
    let mut inbox = Inbox::default();
    let answer = reply(&prefill, "0.0.0.0:8304", &mut inbox, 7);
    let answer = tokio::time::timeout(Duration::from_millis(200), answer).await;
    assert!(answer.is_err(), "another node answered");
}

/// The requests that wait for a handoff are bounded in bytes, not only in number.
#[tokio::test]
async fn the_requests_beside_a_handoff_take_bounded_memory() {
    use crate::distributed::mock_transport::{MockRouter, MockTransport};
    let net = MockRouter::new();
    let node = |name: &str| MockTransport::new(name.to_owned(), net.clone(), Default::default());
    let prefill = node("prefill").await;
    let router = node(ROUTER).await;
    let decode = node("decode").await;
    let request = |request_id, prompt: usize| {
        PrefillRequestFrame {
            router_epoch: EPOCH,
            request_id,
            prompt_tokens: vec![1; prompt],
            max_tokens: 2,
            reply_to: ROUTER.into(),
            decode_target: None,
            sampling: sampling_to_serializable(&SamplingConfig::greedy()),
        }
        .encode()
        .unwrap()
    };
    let size = request(1, 100).payload_size();
    let mut inbox = Inbox::new(InboxLimits {
        request: size,
        total: 3 * size + size / 2,
    });
    let limit = Duration::from_secs(5);
    let capabilities = || Control::Capabilities(7, 2, [3; 32], 8).encode().unwrap();
    // One is too large, and three of the others fit.
    for (id, prompt) in [(1, 101), (2, 100), (3, 100), (4, 100), (5, 100)] {
        router.send("prefill", request(id, prompt)).await.unwrap();
    }
    decode.send("prefill", capabilities()).await.unwrap();
    let answer = tokio::time::timeout(limit, reply(&prefill, "decode", &mut inbox, 7)).await;
    answer.expect("the handoff goes on").unwrap();
    assert_eq!(inbox.len(), 3);
    for (id, why) in [(1, "too large"), (5, "prefill queue full")] {
        let refusal = tokio::time::timeout(limit, router.recv()).await;
        let (_, TransportMessage::Control { payload, .. }) = refusal.unwrap().unwrap() else {
            panic!()
        };
        let refusal = ResultFrame::decode(&payload).unwrap();
        assert_eq!((refusal.request_id, refusal.router_epoch), (id, EPOCH));
        assert!(refusal.done && refusal.error.unwrap().contains(why));
    }
    // A request that starts leaves its room to another.
    inbox.pop_front().unwrap();
    router.send("prefill", request(6, 100)).await.unwrap();
    decode.send("prefill", capabilities()).await.unwrap();
    let answer = tokio::time::timeout(limit, reply(&prefill, "decode", &mut inbox, 7)).await;
    answer.expect("the handoff goes on").unwrap();
    assert_eq!(inbox.len(), 3);
}

#[test]
fn advertised_ceiling_includes_actual_tcp_tensor_header() {
    let mut r = Reservations::live(Endpoint {
        layout: [3; 32],
        max_frame: 512,
        ceiling: 16 << 30,
        policy: Policy::Tcp,
    });
    let now = Instant::now();
    let Control::Capabilities(_, epoch, _, max) =
        r.handle("p", Control::Probe(1).encode().unwrap()).unwrap()
    else {
        panic!()
    };
    let mut a = offer(1);
    a.receiver_epoch = epoch;
    a.payload_bytes = max + 1;
    assert!(r.prepare("p", a.clone(), 1000, now).is_err());
    assert!(r.entries.is_empty());
    a.payload_bytes = max;
    let Control::Status(ticket, _) = r.prepare("p", a, 1000, now).unwrap() else {
        panic!()
    };
    let frame = ticket.payload(vec![0; max as usize].into());
    let (_, encoded) = crate::distributed::tcp_frame::serialize_message(&frame);
    assert_eq!(encoded.len(), 512);
}

#[test]
fn nixl_negotiation_never_downgrades_required_peers() {
    let local = "127.0.0.1:9876";
    let mut r = Reservations::new(2, [3; 32], 2, 1, nixl::LIMIT + 1);
    let probe = |size, allow| {
        Control::BulkProbe(1, Profile::Host, size, allow)
            .encode()
            .unwrap()
    };
    assert!(matches!(
        r.handle(local, probe(8, true)),
        Ok(Control::Capabilities(..))
    ));
    assert!(matches!(
        r.handle(local, probe(8, false)),
        Ok(Control::Reject(1))
    ));
    r.policy = Policy::Required;
    assert!(matches!(
        r.control(local, Control::Probe(1)),
        Ok(Some(Control::Reject(1)))
    ));
    assert!(matches!(
        r.handle(local, probe(nixl::LIMIT, true)),
        Ok(Control::BulkCapabilities(
            1,
            2,
            _,
            nixl::LIMIT,
            Profile::Host
        ))
    ));
    for (peer, size) in [(local, 0), (local, nixl::LIMIT + 1), ("192.0.2.1:9876", 8)] {
        assert!(matches!(
            r.handle(peer, probe(size, true)),
            Ok(Control::Reject(1))
        ));
    }
    r.policy = Policy::Prefer;
    assert!(matches!(
        r.handle(local, probe(nixl::LIMIT + 1, true)),
        Ok(Control::Capabilities(..))
    ));
    assert!(matches!(
        r.handle(local, probe(nixl::LIMIT + 1, false)),
        Ok(Control::Reject(1))
    ));
}

#[tokio::test]
async fn nixl_requires_bound_grant_and_quarantines_cancelled_read() {
    let local = "127.0.0.1:9876";
    let now = Instant::now();
    let mut r = Reservations::new(2, [3; 32], 2, 1, 8);
    let (mut a, meta, data) = prepared();
    a.expires_ms = 31000;
    r.policy = Policy::Required;
    assert!(r.prepare(local, a.clone(), 1000, now).is_err());
    a.profile = Some(Profile::Host);
    assert!(r.prepare(local, a.clone(), 1000, now).is_err());
    a.version = 2;
    let Control::Status(t, Phase::Reserved) = r.prepare(local, a, 1000, now).unwrap() else {
        panic!()
    };
    assert!(r.uses_nixl(t));
    assert!(r.start("127.0.0.1:9877", t, String::new()).is_err());
    assert!(
        r.start(
            local,
            Ticket {
                nonce: t.nonce ^ 1,
                ..t
            },
            String::new()
        )
        .is_err()
    );
    r.start(local, t, "!".into()).unwrap();
    assert!(r.start(local, t, "!".into()).is_err());
    r.transition(local, t, Phase::Cancelled, now).unwrap();
    assert!(r.pending.is_some());
    let (owner, grant, read) = r.completion().await;
    assert_eq!(owner, local);
    assert_eq!(grant, t);
    assert!(read.is_err() && r.pending.is_none());
    assert!(r.start(local, t, "!".into()).is_err());
    let header = serde_json::to_vec(&meta).unwrap();
    assert!(
        r.import(
            local,
            &header,
            t.payload(data),
            now,
            |_, _, _| -> anyhow::Result<()> { panic!("cancelled read reached restore") }
        )
        .is_err()
    );
}

#[tokio::test]
#[ignore = "requires MLXCEL_NIXL_PYTHON with qualified Linux aarch64 NIXL wheel"]
async fn nixl_registered_host_roundtrip() {
    tokio::time::timeout(Duration::from_secs(45), async {
        let data = vec![0xab; 281512];
        let mut source = nixl::Source::new(data.len() as u64).unwrap();
        let descriptor = source.register(&data).await.unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        let bytes = nixl::read(data.len() as u64, descriptor, deadline)
            .await
            .unwrap();
        assert_eq!(&bytes[..], data.as_slice());
        source.finish(true).await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn reserve_nixl_slot_before_sender_registers_and_until_reader_drains() {
    let peer = "127.0.0.1:9876";
    let now = Instant::now();
    let mut r = Reservations::new(2, [3; 32], 4, 4, 32);
    r.policy = Policy::Prefer;
    let bulk = |id| Offer {
        version: 2,
        profile: Some(Profile::Host),
        expires_ms: 31000,
        ..offer(id)
    };
    let Control::Status(t, Phase::Reserved) = r.prepare(peer, bulk(1), 1000, now).unwrap() else {
        panic!()
    };
    // A duplicate grant is idempotent. A competing source must not be
    // instructed to allocate and register a buffer the receiver cannot read.
    assert!(matches!(
        r.prepare(peer, bulk(1), 1000, now),
        Ok(Control::Status(replay, Phase::Reserved)) if replay == t
    ));
    assert!(r.prepare(peer, bulk(2), 1000, now).is_err());
    r.start(peer, t, "!".into()).unwrap();
    r.transition(peer, t, Phase::Cancelled, now).unwrap();
    assert!(r.prepare(peer, bulk(2), 1000, now).is_err());
    // TCP uses the existing aggregate budget, not the NIXL registration.
    assert!(r.prepare(peer, offer(3), 1000, now).is_ok());
    assert!(r.completion().await.2.is_err());
    assert!(matches!(
        r.prepare(peer, bulk(2), 1000, now),
        Ok(Control::Status(_, Phase::Reserved))
    ));
}

#[tokio::test]
async fn draining_reader_still_counts_against_tcp_admission() {
    let peer = "127.0.0.1:9876";
    for (slots, bytes, expire) in [(2, 8, false), (1, 16, false), (2, 8, true)] {
        let now = Instant::now();
        let mut r = Reservations::new(2, [3; 32], 4, slots, bytes);
        r.policy = Policy::Prefer;
        let bulk = Offer {
            version: 2,
            profile: Some(Profile::Host),
            expires_ms: 31000,
            ..offer(1)
        };
        let Control::Status(t, Phase::Reserved) = r.prepare(peer, bulk, 1000, now).unwrap() else {
            panic!()
        };
        r.start(peer, t, "!".into()).unwrap();
        let later = if expire {
            now + Duration::from_secs(31)
        } else {
            r.transition(peer, t, Phase::Cancelled, now).unwrap();
            now
        };
        let tcp = Offer {
            expires_ms: 41000,
            ..offer(2)
        };
        assert!(r.prepare(peer, tcp.clone(), 32000, later).is_err());
        assert!(r.completion().await.2.is_err());
        assert!(r.prepare(peer, tcp, 32000, later).is_ok());
    }
}

pub(super) fn ask(leases: &mut Reservations, id: u64, peer: &str) -> Option<Control> {
    ask_with(leases, id, peer, |_| {})
}

fn ask_sized(leases: &mut Reservations, id: u64, peer: &str, bytes: u64) -> Option<Control> {
    ask_with(leases, id, peer, |offer| offer.payload_bytes = bytes)
}

pub(super) fn ask_with(
    leases: &mut Reservations,
    id: u64,
    peer: &str,
    change: impl FnOnce(&mut Offer),
) -> Option<Control> {
    let (mut offer, mut meta, _) = prepared();
    offer.request.id = id;
    meta.request_id = id;
    offer.attempt = id.into();
    let metadata = serde_json::to_string(&meta).unwrap();
    offer.request.tenant = *blake3::hash(meta.reply_to.as_bytes()).as_bytes();
    offer.metadata_digest = *blake3::hash(metadata.as_bytes()).as_bytes();
    offer.expires_ms = wall_ms().unwrap() + 30_000;
    offer.explain = true;
    change(&mut offer);
    leases
        .control(peer, Control::Reserve(offer, metadata))
        .unwrap()
}

fn grants(answers: Vec<(String, Control)>) -> Vec<u128> {
    let grants = answers.into_iter().map(|(_, answer)| match answer {
        Control::Status(ticket, Phase::Reserved) => ticket.attempt,
        other => panic!("{other:?}"),
    });
    grants.collect()
}

pub(super) fn wall() -> Option<u64> {
    wall_ms().ok()
}

/// Reservations beyond the free rows wait in arrival order without a share of
/// the byte budget, and nobody overtakes them.
#[test]
fn waiting_reservations_are_granted_in_order_and_hold_no_budget() {
    // Room for two payloads of eight bytes.
    let mut leases = Reservations::new(2, [3; 32], 8, 8, 16);
    leases.set_free_rows(1);
    assert!(matches!(
        ask(&mut leases, 1, "p"),
        Some(Control::Status(_, Phase::Reserved))
    ));
    // A repeat has the same expiry, whatever the clock says by then.
    let expires = wall().unwrap() + 30_000;
    let wait = |leases: &mut Reservations, id: u64| {
        ask_with(leases, id, &format!("p{id}"), |o| o.expires_ms = expires)
    };
    for id in 2..=5 {
        assert!(wait(&mut leases, id).is_none());
    }
    // A repeat keeps its place, and another peer cannot take the request over.
    assert!(wait(&mut leases, 3).is_none());
    assert!(matches!(ask(&mut leases, 3, "q"), Some(Control::Reject(3))));
    let now = Instant::now();
    assert!(leases.serve_waiting(wall(), now).is_empty());
    leases.set_free_rows(2);
    assert_eq!(grants(leases.serve_waiting(wall(), now)), [2]);
    // Rows are free, but two grants hold all the bytes.
    leases.set_free_rows(8);
    assert!(leases.serve_waiting(wall(), now).is_empty());
    let granted = leases.entries.values().find(|e| e.offer.request.id == 1);
    let ticket = granted.unwrap().ticket;
    leases.control("p", Control::Cancel(ticket)).unwrap();
    // The new one gets behind those that wait, though it would fit.
    assert!(ask(&mut leases, 6, "p6").is_none());
    assert_eq!(grants(leases.serve_waiting(wall(), now)), [3]);
    let refused: Vec<_> = leases.cancel_reserved().into_iter().map(|r| r.1).collect();
    assert_eq!(refused.len(), 5);
    assert!((2..=6).all(|attempt| refused.contains(&attempt)));
    assert!(leases.waiting.is_empty());
}

/// The wait is bounded in count, in time and by the offer's own expiry, and a
/// router cancellation ends it.
#[test]
fn waiting_for_a_row_is_bounded() {
    let mut leases = Reservations::new(2, [3; 32], 256, 256, 1 << 20);
    leases.set_free_rows(0);
    for id in 1..=MAX_WAITING as u64 {
        assert!(ask(&mut leases, id, &format!("p{id}")).is_none());
    }
    assert!(matches!(
        ask(&mut leases, 100, "p"),
        Some(Control::NoSlot(100, 0))
    ));
    let mut cancel = 10u64.to_le_bytes().to_vec();
    cancel.extend_from_slice(&1u64.to_le_bytes());
    assert!(leases.cancel_router(ROUTER, &cancel).unwrap().is_none());
    let now = Instant::now();
    assert_eq!(leases.take_refused(), [("p1".to_owned(), 1)]);
    assert_eq!(leases.waiting.len(), MAX_WAITING - 1);
    for _ in 0..MAX_ROW_WAIT_SWEEPS {
        leases.sweep(now, |_| bytes(0));
    }
    assert!(leases.serve_waiting(wall(), now).is_empty());
    leases.sweep(now, |_| bytes(0));
    let answers = leases.serve_waiting(wall(), now);
    assert_eq!(answers.len(), MAX_WAITING - 1);
    assert!(
        answers
            .iter()
            .all(|(_, a)| matches!(a, Control::NoSlot(_, MAX_ROW_WAIT_SWEEPS)))
    );

    assert!(ask(&mut leases, 200, "p").is_none());
    leases.expire(now + Duration::from_secs(70));
    assert_eq!(leases.take_refused(), [("p".to_owned(), 200)]);
    assert!(leases.waiting.is_empty());
}

/// An older node knows neither the new field nor the new answer. It never sees
/// the answer, and its own offers have no field.
#[test]
fn offers_and_refusals_stay_readable_across_versions() {
    let mut offer = offer(1);
    let old = serde_json::to_value(&offer).unwrap();
    assert!(old.get("explain").is_none());
    assert!(!serde_json::from_value::<Offer>(old).unwrap().explain);
    assert!(matches!(no_slot(&offer, 20), Control::Reject(1)));
    offer.explain = true;
    assert!(matches!(no_slot(&offer, 20), Control::NoSlot(1, 20)));
}

/// A prefill node waits for one row at most. Its new reservation replaces the
/// old one, and also a grant whose payload never came, so that a restarted node
/// does not wait for the row it still holds itself.
#[test]
fn a_new_reservation_of_a_peer_replaces_what_it_held() {
    let mut leases = Reservations::new(2, [3; 32], 8, 8, 1 << 20);
    leases.set_free_rows(1);
    assert!(ask(&mut leases, 1, "p").is_some());
    assert!(ask(&mut leases, 2, "q").is_none());
    assert!(ask(&mut leases, 3, "q").is_none());
    assert_eq!(leases.take_refused(), [("q".to_owned(), 2)]);
    assert_eq!(leases.waiting.len(), 1);
    let now = Instant::now();
    assert!(leases.serve_waiting(wall(), now).is_empty());

    assert!(ask(&mut leases, 4, "p").is_none());
    assert_eq!(leases.take_refused(), [("p".to_owned(), 1)]);
    // The row goes to the one that waited longest.
    assert_eq!(grants(leases.serve_waiting(wall(), now)), [3]);
    assert_eq!(leases.waiting.len(), 1);

    // With a row to spare, nothing is taken from anybody.
    leases.set_free_rows(3);
    assert_eq!(grants(leases.serve_waiting(wall(), now)), [4]);
    assert!(ask(&mut leases, 5, "p").is_some());
    assert_eq!(leases.take_refused(), []);
}

/// A payload that does not fit yet lets smaller ones pass, keeps its place, and
/// still ends with the wait bound.
#[test]
fn a_waiting_payload_that_does_not_fit_blocks_nobody() {
    let mut leases = Reservations::new(2, [3; 32], 8, 8, 24);
    leases.set_free_rows(0);
    assert!(ask(&mut leases, 1, "p1").is_none());
    assert!(ask_sized(&mut leases, 2, "p2", 24).is_none());
    assert!(ask(&mut leases, 3, "p3").is_none());
    assert!(ask_sized(&mut leases, 4, "p4", 24).is_none());
    let now = Instant::now();
    // So late that the wait ends before the grants have to show any pace.
    for _ in 0..=PACE_GRACE_SWEEPS {
        leases.sweep(now, |_| bytes(0));
    }
    leases.set_free_rows(1);
    assert_eq!(grants(leases.serve_waiting(wall(), now)), [1]);
    leases.set_free_rows(8);
    assert_eq!(grants(leases.serve_waiting(wall(), now)), [3]);
    let order: Vec<_> = leases.waiting.iter().map(|w| w.offer.attempt).collect();
    assert_eq!(order, [2, 4]);
    // The two with a grant are still sending.
    for second in 1..=MAX_ROW_WAIT_SWEEPS - PACE_GRACE_SWEEPS {
        leases.sweep(now, |_| bytes(second.into()));
    }
    let ended = leases.serve_waiting(wall(), now);
    assert!(matches!(
        ended.as_slice(),
        [(_, Control::Reject(2)), (_, Control::Reject(4))]
    ));
}

/// Without a wall clock nothing is granted and nothing is lost, and the waits
/// still end.
#[test]
fn an_unreadable_clock_only_delays_waiting_reservations() {
    let mut leases = Reservations::new(2, [3; 32], 8, 8, 1 << 20);
    leases.set_free_rows(0);
    assert!(ask(&mut leases, 1, "p").is_none());
    leases.set_free_rows(1);
    let now = Instant::now();
    assert!(leases.serve_waiting(None, now).is_empty());
    assert_eq!(leases.waiting.len(), 1);
    for _ in 0..=MAX_ROW_WAIT_SWEEPS {
        leases.sweep(now, |_| bytes(0));
    }
    let ended = leases.serve_waiting(None, now);
    assert!(matches!(ended.as_slice(), [(_, Control::Reject(1))]));
}

/// The bytes of a payload that is being parsed stay charged after its grant
/// ended, once.
#[test]
fn an_abandoned_parse_keeps_its_bytes_charged() {
    let mut leases = Reservations::new(2, [3; 32], 8, 8, 16);
    let Some(Control::Status(ticket, _)) = ask(&mut leases, 1, "p1") else {
        panic!("no grant");
    };
    let (_, meta, data) = prepared();
    let metadata = serde_json::to_vec(&meta).unwrap();
    let now = Instant::now();
    let arrival = leases.begin_import("p1", &metadata, ticket.payload(data), now);
    let Ok(Arrival::Import(import)) = arrival else {
        panic!("no import");
    };
    leases.parsing(&import);
    // While the grant lives, its bytes count once.
    assert!(matches!(
        ask(&mut leases, 2, "p2"),
        Some(Control::Status(..))
    ));
    leases.control("p1", Control::Cancel(ticket)).unwrap();
    assert!(ask(&mut leases, 3, "p3").is_none());
    assert!(leases.serve_waiting(wall(), now).is_empty());
    leases.parsed();
    assert_eq!(grants(leases.serve_waiting(wall(), now)), [3]);
}

/// A payload that comes after the deadline is refused once: by its caller, and
/// not again by the sweep.
#[test]
fn a_late_payload_is_refused_once() {
    let mut leases = Reservations::new(2, [3; 32], 8, 8, 16);
    let Some(Control::Status(ticket, _)) = ask(&mut leases, 1, "p") else {
        panic!("no grant");
    };
    let (_, meta, data) = prepared();
    let metadata = serde_json::to_vec(&meta).unwrap();
    let late = Instant::now() + Duration::from_secs(70);
    let arrival = leases.begin_import("p", &metadata, ticket.payload(data), late);
    assert!(arrival.is_err_and(|e| e.to_string().contains("expired")));
    leases.expire(late);
    assert_eq!(leases.take_refused(), []);
}

/// A second delivery of a frame gets the state of its grant. The loop does not
/// hash the frame to find out, and so accepts any bytes of the right size.
#[test]
fn a_repeated_frame_is_answered_without_hashing_it() {
    let now = Instant::now();
    let mut leases = Reservations::new(2, [3; 32], 8, 8, 16);
    let Some(Control::Status(ticket, _)) = ask(&mut leases, 1, "p") else {
        panic!("no grant");
    };
    let (_, meta, data) = prepared();
    let metadata = serde_json::to_vec(&meta).unwrap();
    leases
        .import("p", &metadata, ticket.payload(data), now, |_, _, _| Ok(()))
        .unwrap();
    let mut repeat = |bytes: &'static [u8]| {
        let bytes = Bytes::from_static(bytes);
        leases.begin_import("p", &metadata, ticket.payload(bytes), now)
    };
    assert!(matches!(
        repeat(b"ABCDEFGH"),
        Ok(Arrival::Duplicate(Control::Status(_, Phase::Imported)))
    ));
    assert!(repeat(b"short").is_err());
}

/// A grant for a direct read holds a row like any other, and waits for one.
#[test]
fn a_direct_read_waits_for_a_row_and_holds_it() {
    let mut leases = Reservations::new(2, [3; 32], 8, 8, 1 << 20);
    leases.policy = Policy::Prefer;
    leases.set_free_rows(1);
    let peer = "127.0.0.1:4";
    let nixl = |leases: &mut Reservations, id: u64, peer: &str| {
        ask_with(leases, id, peer, |offer| {
            offer.version = VERSION_NIXL;
            offer.profile = Some(Profile::Host);
        })
    };
    let Some(Control::Status(first, Phase::Reserved)) = nixl(&mut leases, 1, peer) else {
        panic!("no grant");
    };
    assert!(leases.uses_nixl(first));
    assert_eq!(leases.spare_rows(), 0);
    assert!(ask(&mut leases, 2, "p2").is_none());
    let now = Instant::now();
    assert!(leases.serve_waiting(wall(), now).is_empty());
    leases.control(peer, Control::Cancel(first)).unwrap();
    assert_eq!(grants(leases.serve_waiting(wall(), now)), [2]);

    assert!(nixl(&mut leases, 3, peer).is_none());
    leases.set_free_rows(2);
    assert_eq!(grants(leases.serve_waiting(wall(), now)), [3]);
    assert_eq!(leases.spare_rows(), 0);
}

/// Only one direct read is granted at a time, and the next one waits. A prefill
/// node that restarted after its grant is not locked out by it, but comes after
/// the others that wait.
#[test]
fn a_restarted_node_replaces_its_own_direct_read_grant() {
    let mut leases = Reservations::new(2, [3; 32], 8, 8, 1 << 20);
    leases.policy = Policy::Prefer;
    let nixl = |leases: &mut Reservations, id: u64, peer: &str| {
        ask_with(leases, id, peer, |offer| {
            offer.version = VERSION_NIXL;
            offer.profile = Some(Profile::Host);
        })
    };
    let peer = "127.0.0.1:4";
    let Some(Control::Status(lost, Phase::Reserved)) = nixl(&mut leases, 1, peer) else {
        panic!("no grant");
    };
    assert!(nixl(&mut leases, 2, "127.0.0.1:5").is_none());
    let now = Instant::now();
    assert!(leases.serve_waiting(wall(), now).is_empty());
    assert!(leases.is_reserved(lost, now));

    assert!(nixl(&mut leases, 3, peer).is_none());
    assert!(!leases.is_reserved(lost, now));
    assert_eq!(leases.take_refused().len(), 1);
    assert_eq!(grants(leases.serve_waiting(wall(), now)), [2]);
    let other = leases.entries.values().find(|e| e.phase == Phase::Reserved);
    let other = other.unwrap().ticket;
    leases
        .control("127.0.0.1:5", Control::Cancel(other))
        .unwrap();
    assert_eq!(grants(leases.serve_waiting(wall(), now)), [3]);
}
