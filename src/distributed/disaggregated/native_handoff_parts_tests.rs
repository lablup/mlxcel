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

//! Payloads that go in several parts (#4304): the assembly on the decode side,
//! the negotiation, and what the sender puts on the wire.

use super::*;
use crate::distributed::disaggregated::handoff_parts::PART_BYTES;
use crate::distributed::disaggregated::serving_protocol::{
    cancel_request, sampling_to_serializable,
};
use crate::distributed::mock_transport::{MockRouter, MockTransport};
use mlxcel_core::generate::SamplingConfig;

/// What one frame carries in these tests, and the payload that needs three.
const FRAME: usize = 8;
const TOTAL: usize = 24;

fn metadata(request_id: u64) -> DecodeMetaFrame {
    DecodeMetaFrame {
        request_id,
        max_tokens: 4,
        sampling: sampling_to_serializable(&SamplingConfig::greedy()),
        reply_to: "router".into(),
    }
}

/// A node with one transfer slot and room for one [`TOTAL`] payload, so a grant
/// that is not released shows as a refused second one.
fn node() -> Reservations {
    let mut leases = Reservations::new(2, [3; 32], 8, 1, TOTAL as u64);
    leases.payload_limit = FRAME as u64;
    leases
}

struct Grant {
    ticket: Ticket,
    header: Vec<u8>,
    data: Bytes,
}

impl Grant {
    /// The part of the payload at `range`, claiming to start at `offset`.
    fn part(&self, range: std::ops::Range<usize>, offset: usize) -> TransportMessage {
        let data = self.data.slice(range);
        TransportMessage::TensorData {
            tensor_id: self.ticket.tag(),
            shape: vec![data.len(), offset],
            data,
        }
    }
}

fn grant(leases: &mut Reservations, id: u64, now: Instant) -> anyhow::Result<Grant> {
    let data: Bytes = (0..TOTAL as u8).collect::<Vec<_>>().into();
    let header = serde_json::to_vec(&metadata(id))?;
    let offer = Offer {
        request: Request {
            router_epoch: 10,
            id,
            tenant: *blake3::hash(b"router").as_bytes(),
        },
        attempt: 1,
        receiver_epoch: 2,
        version: VERSION_PARTS,
        profile: None,
        model_layout: [3; 32],
        prompt_tokens: 5,
        payload_bytes: TOTAL as u64,
        payload_digest: *blake3::hash(&data).as_bytes(),
        metadata_digest: *blake3::hash(&header).as_bytes(),
        expires_ms: 1_100,
    };
    let Control::Status(ticket, Phase::Reserved) = leases.prepare("p", offer, 1_000, now)? else {
        anyhow::bail!("not reserved")
    };
    Ok(Grant {
        ticket,
        header,
        data,
    })
}

fn receive(
    leases: &mut Reservations,
    grant: &Grant,
    frame: &TransportMessage,
    now: Instant,
) -> anyhow::Result<Progress> {
    leases.receive_part("p", grant.ticket, frame, now)
}

fn held(progress: anyhow::Result<Progress>) -> u64 {
    match progress.expect("the part is taken") {
        Progress::More(Control::Received(_, held)) => held,
        _ => panic!("the payload is not complete yet"),
    }
}

fn entry(leases: &Reservations, grant: &Grant) -> (Phase, bool) {
    let e = &leases.entries[&grant.ticket.request];
    (e.phase, e.assembly.is_some())
}

/// The payload of `grant` arrives whole and is restored.
fn complete(leases: &mut Reservations, grant: &Grant, now: Instant) {
    assert_eq!(held(receive(leases, grant, &grant.part(0..8, 0), now)), 8);
    assert_eq!(held(receive(leases, grant, &grant.part(8..16, 8), now)), 16);
    let Progress::Complete(payload) = receive(leases, grant, &grant.part(16..24, 16), now).unwrap()
    else {
        panic!("the last part completes the payload")
    };
    let (ack, row) = leases
        .import("p", &grant.header, payload, now, |_, kv, prompt| {
            assert_eq!(prompt, 5);
            Ok(kv.to_vec())
        })
        .unwrap();
    assert!(matches!(ack, Control::Status(t, Phase::Imported) if t == grant.ticket));
    assert_eq!(row.unwrap(), grant.data);
}

#[test]
fn parts_assemble_into_the_payload_and_import_once() {
    let now = Instant::now();
    let mut leases = node();
    let first = grant(&mut leases, 1, now).unwrap();
    assert!(leases.takes_parts(first.ticket));
    complete(&mut leases, &first, now);
    assert_eq!(entry(&leases, &first), (Phase::Imported, false));
    // A late repeat neither imports again nor ends the row.
    assert!(receive(&mut leases, &first, &first.part(16..24, 16), now).is_err());
    assert_eq!(entry(&leases, &first), (Phase::Imported, false));
}

/// A part that is not the next one cancels the grant, frees what arrived and
/// gives the budget back, and the node takes the next transfer.
#[test]
fn a_part_out_of_place_cancels_the_grant() {
    type Bad = (&'static str, fn(&Grant) -> TransportMessage);
    let whole_frame = |g: &Grant| g.ticket.payload(g.data.slice(8..16));
    let cases: [Bad; 8] = [
        ("duplicate", |g| g.part(0..8, 0)),
        ("out of order", |g| g.part(16..24, 16)),
        ("overlapping", |g| g.part(4..12, 4)),
        ("gap", |g| g.part(9..16, 9)),
        ("empty", |g| g.part(8..8, 8)),
        ("not a part", whole_frame),
        ("false length", |g| {
            let mut frame = g.part(8..16, 8);
            if let TransportMessage::TensorData { shape, .. } = &mut frame {
                shape[0] = 9;
            }
            frame
        }),
        ("oversize", |g| TransportMessage::TensorData {
            tensor_id: g.ticket.tag(),
            shape: vec![TOTAL - 7, 8],
            data: vec![0; TOTAL - 7].into(),
        }),
    ];
    let now = Instant::now();
    let mut leases = node();
    for (id, (name, bad)) in (1..).step_by(2).zip(cases) {
        let g = grant(&mut leases, id, now).unwrap();
        assert_eq!(held(receive(&mut leases, &g, &g.part(0..8, 0), now)), 8);
        assert_eq!(entry(&leases, &g), (Phase::Reserved, true));
        assert!(grant(&mut leases, 100, now).is_err(), "budget is charged");
        assert!(receive(&mut leases, &g, &bad(&g), now).is_err(), "{name}");
        assert_eq!(entry(&leases, &g), (Phase::Cancelled, false), "{name}");
        assert!(receive(&mut leases, &g, &g.part(8..16, 8), now).is_err());
        leases.entries.clear();
        let next = grant(&mut leases, id + 1, now).expect(name);
        complete(&mut leases, &next, now);
        leases.entries.clear();
    }
}

#[test]
fn a_part_from_another_peer_does_not_disturb_the_owner() {
    let now = Instant::now();
    let mut leases = node();
    let g = grant(&mut leases, 1, now).unwrap();
    let part = g.part(0..8, 0);
    // The role loop looks the ticket up first and ignores a stranger's frame.
    assert!(leases.metadata("q", &g.ticket.tag()).is_err());
    assert!(leases.receive_part("q", g.ticket, &part, now).is_err());
    assert_eq!(entry(&leases, &g), (Phase::Reserved, false));
    complete(&mut leases, &g, now);
}

#[test]
fn a_wrong_digest_never_reaches_the_restore() {
    let now = Instant::now();
    let mut leases = node();
    let mut g = grant(&mut leases, 1, now).unwrap();
    g.data = vec![7; TOTAL].into();
    held(receive(&mut leases, &g, &g.part(0..12, 0), now));
    let Progress::Complete(payload) = receive(&mut leases, &g, &g.part(12..24, 12), now).unwrap()
    else {
        panic!("the size is right")
    };
    let restored = leases.import(
        "p",
        &g.header,
        payload,
        now,
        |_, _, _| -> anyhow::Result<()> { panic!("must not restore") },
    );
    assert!(restored.is_err());
    assert_eq!(entry(&leases, &g), (Phase::Cancelled, false));
    let next = grant(&mut leases, 2, now).expect("the budget is free");
    complete(&mut leases, &next, now);
}

/// Every way a grant ends before its last part, the last one never arriving
/// included, frees the parts and the budget.
#[test]
fn an_interrupted_transfer_frees_its_parts() {
    type End = fn(&mut Reservations, &Grant, Instant);
    let ends: [(&str, End); 4] = [
        ("cancel", |r, g, _| {
            r.control("p", Control::Cancel(g.ticket)).unwrap();
        }),
        ("router cancel", |r, g, _| {
            let TransportMessage::Control { payload, .. } = cancel_request(g.ticket.request.id)
            else {
                panic!()
            };
            // The cancellation names this process's router epoch.
            let e = r.entries.remove(&g.ticket.request).unwrap();
            let mut key = g.ticket.request;
            key.router_epoch = u64::from_le_bytes(payload[..8].try_into().unwrap()).into();
            r.entries.insert(key, e);
            assert_eq!(r.cancel_router("router", &payload).unwrap(), Some(g.ticket));
        }),
        ("drain", |r, _, _| {
            assert_eq!(r.cancel_reserved(), [("p".to_owned(), 1)]);
        }),
        ("expiry", |r, _, now| {
            r.expire(now + Duration::from_millis(100))
        }),
    ];
    for (name, end) in ends {
        let now = Instant::now();
        let mut leases = node();
        let g = grant(&mut leases, 1, now).unwrap();
        held(receive(&mut leases, &g, &g.part(0..8, 0), now));
        assert!(
            grant(&mut leases, 2, now).is_err(),
            "{name}: budget charged"
        );
        end(&mut leases, &g, now);
        assert!(
            leases.entries.values().all(|e| e.assembly.is_none()),
            "{name}: parts kept"
        );
        assert!(receive(&mut leases, &g, &g.part(8..16, 8), now).is_err());
        let next = grant(&mut leases, 2, now).expect(name);
        complete(&mut leases, &next, now);
    }
}

#[test]
fn a_part_after_the_deadline_is_refused() {
    let now = Instant::now();
    let mut leases = node();
    let g = grant(&mut leases, 1, now).unwrap();
    held(receive(&mut leases, &g, &g.part(0..8, 0), now));
    let late = now + Duration::from_millis(100);
    assert!(receive(&mut leases, &g, &g.part(8..16, 8), late).is_err());
}

/// The claimed size buys no memory: the buffer follows what arrived, and stays
/// inside the size the budget was charged for.
#[test]
fn the_buffer_grows_with_the_parts() {
    let total = 1_000_000;
    let mut assembly = Assembly::default();
    let part = [1; 1000];
    let mut held = 0;
    while held < total {
        let now = assembly.append(&[1000, held], &part, total as u64).unwrap() as usize;
        assert!(assembly.capacity() <= (2 * held).max(now).min(total));
        held = now;
    }
    assert_eq!(assembly.finish().bytes.len(), total);
}

#[test]
fn an_offer_uses_the_limit_of_its_own_transfer_mode() {
    let now = Instant::now();
    let mut leases = node();
    let mut offer = Offer {
        version: VERSION_FRAME,
        ..{
            let g = grant(&mut leases, 1, now).unwrap();
            leases.entries.remove(&g.ticket.request).unwrap().offer
        }
    };
    assert!(leases.prepare("p", offer.clone(), 1_000, now).is_err());
    offer.version = VERSION_PARTS;
    offer.payload_bytes = TOTAL as u64 + 1;
    leases.byte_limit *= 2;
    assert!(leases.prepare("p", offer.clone(), 1_000, now).is_err());
    offer.payload_bytes = TOTAL as u64;
    leases.policy = Policy::Required;
    assert!(leases.prepare("p", offer.clone(), 1_000, now).is_err());
    leases.policy = Policy::Tcp;
    assert!(leases.prepare("p", offer, 1_000, now).is_ok());
    // An older sender asks with a plain probe and gets the one-frame limit.
    assert!(matches!(
        leases.control("p", Control::Probe(1)),
        Ok(Control::Capabilities(1, 2, _, 8))
    ));
    let probe = |size| Control::BulkProbe(1, Profile::Host, size, true);
    assert!(matches!(
        leases.control("p", probe(9)),
        Ok(Control::PartsCapabilities(1, 2, _, 24))
    ));
    assert!(matches!(
        leases.control("p", probe(8)),
        Ok(Control::Capabilities(1, 2, _, 8))
    ));
}

const DECODE: &str = "127.0.0.1:9876";
const PREFILL: &str = "127.0.0.1:9875";

async fn pair() -> (MockTransport, MockTransport) {
    let net = MockRouter::new();
    let node = |name: &str| MockTransport::new(name.to_owned(), net.clone(), Default::default());
    (node(PREFILL).await, node(DECODE).await)
}

async fn send(
    transport: &MockTransport,
    bytes: Bytes,
    max_frame: usize,
    policy: Policy,
) -> anyhow::Result<()> {
    Transfer {
        request: Request {
            router_epoch: 10,
            id: 1,
            tenant: *blake3::hash(b"router").as_bytes(),
        },
        layout: [3; 32],
        prompt: 5,
        metadata: &metadata(1),
        feedback: None,
        bytes,
        max_frame,
    }
    .send(transport, DECODE, &mut Inbox::new(), policy)
    .await
}

/// Serve one transfer as the role loop does, and return the offer's version and
/// the shape of every payload frame.
async fn serve(
    decode: &MockTransport,
    max_frame: usize,
    policy: Policy,
    want: &Bytes,
) -> (u16, Vec<Vec<usize>>) {
    let mut leases = Reservations::live(Endpoint {
        layout: [3; 32],
        max_frame,
        ceiling: 16 << 30,
        policy,
    });
    let mut shapes = Vec::new();
    loop {
        let (peer, frame) = decode.recv().await.unwrap();
        let reply = if let TransportMessage::TensorData {
            tensor_id, shape, ..
        } = &frame
        {
            shapes.push(shape.clone());
            let (_, encoded) = crate::distributed::tcp_frame::serialize_message(&frame);
            assert!(encoded.len() <= max_frame, "over the transport's cap");
            let (ticket, header) = leases.metadata(&peer, tensor_id).unwrap();
            let now = Instant::now();
            let payload = if leases.takes_parts(ticket) {
                match leases.receive_part(&peer, ticket, &frame, now).unwrap() {
                    Progress::More(ack) => {
                        decode.send(&peer, ack.encode().unwrap()).await.unwrap();
                        continue;
                    }
                    Progress::Complete(payload) => payload,
                }
            } else {
                frame.into()
            };
            let restore = |_, kv: &[u8], _| {
                assert!(kv == want.as_ref(), "the payload changed on the way");
                Ok(())
            };
            leases
                .import(&peer, &header, payload, now, restore)
                .unwrap()
                .0
        } else {
            leases.handle(&peer, frame).unwrap()
        };
        decode.send(&peer, reply.encode().unwrap()).await.unwrap();
        if matches!(reply, Control::Status(_, Phase::Imported)) {
            let version = leases.entries.values().next().unwrap().offer.version;
            return (version, shapes);
        }
    }
}

/// `prefer-nixl` hands anything above the NIXL limit to TCP, in one frame or in
/// parts, and plain TCP splits only what does not fit a frame.
#[tokio::test]
async fn payloads_above_one_frame_go_in_parts() {
    let big = PART_BYTES * 2 + (1 << 20);
    assert!(big as u64 > nixl::LIMIT);
    let (small_cap, large_cap) = (PART_BYTES + (1 << 20), 256 << 20);
    let parts = vec![
        vec![PART_BYTES, 0],
        vec![PART_BYTES, PART_BYTES],
        vec![1 << 20, 2 * PART_BYTES],
    ];
    for (policy, size, cap, version, shapes) in [
        (Policy::Prefer, big, small_cap, VERSION_PARTS, parts.clone()),
        (Policy::Tcp, big, small_cap, VERSION_PARTS, parts),
        (
            Policy::Prefer,
            big,
            large_cap,
            VERSION_FRAME,
            vec![vec![big]],
        ),
        (
            Policy::Tcp,
            1000,
            1000 + 101,
            VERSION_FRAME,
            vec![vec![1000]],
        ),
        (
            Policy::Tcp,
            1000,
            1000 + 100,
            VERSION_PARTS,
            vec![vec![991, 0], vec![9, 991]],
        ),
    ] {
        let (prefill, decode) = pair().await;
        let bytes: Bytes = (0..size)
            .map(|i| (i % 251) as u8)
            .collect::<Vec<_>>()
            .into();
        let (sent, served) = tokio::time::timeout(Duration::from_secs(60), async {
            tokio::join!(
                send(&prefill, bytes.clone(), cap, policy),
                serve(&decode, cap, policy, &bytes)
            )
        })
        .await
        .unwrap();
        sent.unwrap();
        assert_eq!(served, (version, shapes), "{policy:?} {size} {cap}");
    }
    let (prefill, _decode) = pair().await;
    let refused = send(&prefill, vec![0; big].into(), small_cap, Policy::Required).await;
    assert!(refused.unwrap_err().to_string().contains("64 MiB"));
}

/// The wire of a payload that fits one frame, byte for byte what older nodes
/// send and take.
#[tokio::test]
async fn a_single_frame_handoff_keeps_its_wire_format() {
    let (prefill, decode) = pair().await;
    let data = Bytes::from_static(b"abcdefgh");
    let peer = async {
        let control = async || {
            let (_, frame) = decode.recv().await.unwrap();
            let TransportMessage::Control { payload, .. } = frame else {
                panic!()
            };
            let text = String::from_utf8(payload.to_vec()).unwrap();
            (
                Control::decode(TransportMessage::Control {
                    operation: OP.into(),
                    payload,
                })
                .unwrap(),
                text,
            )
        };
        let reply = async |c: Control| decode.send(PREFILL, c.encode().unwrap()).await.unwrap();
        let (Control::Probe(attempt), text) = control().await else {
            panic!("a small payload uses the plain probe")
        };
        assert_eq!(text, format!(r#"{{"Probe":{attempt}}}"#));
        reply(Control::Capabilities(attempt, 2, [3; 32], 8)).await;
        let (Control::Reserve(offer, _), text) = control().await else {
            panic!()
        };
        assert!(text.contains(r#""version":1,"model_layout""#), "{text}");
        let ticket = Ticket {
            epoch: 2,
            nonce: 5,
            attempt,
            request: offer.request,
        };
        reply(Control::Status(ticket, Phase::Reserved)).await;
        let (_, frame) = decode.recv().await.unwrap();
        let (_, wire) = crate::distributed::tcp_frame::serialize_message(&frame);
        let tag = format!("kv-cache-handoff/v1/{:032x}/{:032x}", 2, 5);
        let mut want = (tag.len() as u32).to_be_bytes().to_vec();
        want.extend(tag.as_bytes());
        want.extend(1u32.to_be_bytes());
        want.extend(8u64.to_be_bytes());
        want.extend(b"abcdefgh");
        assert_eq!(wire, want);
        reply(Control::Status(ticket, Phase::Imported)).await;
    };
    let (sent, ()) = tokio::join!(send(&prefill, data, 256 << 20, Policy::Tcp), peer);
    sent.unwrap();
}

/// A decode node that predates parts answers the probe with its one-frame
/// limit, and the sender refuses at once with both sizes.
#[tokio::test(start_paused = true)]
async fn an_older_decode_node_gets_no_oversized_payload() {
    let (prefill, decode) = pair().await;
    let started = tokio::time::Instant::now();
    let older = async {
        let (_, frame) = decode.recv().await.unwrap();
        let Control::BulkProbe(attempt, Profile::Host, 1000, true) =
            Control::decode(frame).unwrap()
        else {
            panic!("a probe older nodes answer")
        };
        let answer = Control::Capabilities(attempt, 2, [3; 32], 400);
        decode
            .send(PREFILL, answer.encode().unwrap())
            .await
            .unwrap();
    };
    let (sent, ()) = tokio::join!(
        send(&prefill, vec![0; 1000].into(), 512, Policy::Tcp),
        older
    );
    let error = sent.unwrap_err().to_string();
    assert!(
        error.contains("1000 bytes") && error.contains("400 bytes"),
        "{error}"
    );
    assert!(started.elapsed() < PROBE_LIMIT, "{:?}", started.elapsed());
    assert_eq!(decode.received_count(), 1);
    assert_eq!(prefill.sent_count(), 1, "nothing followed the probe");
}

/// A receiver that stops taking parts ends the transfer at the deadline, with
/// an error that says so and a cancellation of the grant.
#[tokio::test(start_paused = true)]
async fn a_stalled_transfer_times_out_and_cancels_its_grant() {
    let (prefill, decode) = pair().await;
    let stalled = async {
        let mut leases = Reservations::live(Endpoint {
            layout: [3; 32],
            max_frame: 512,
            ceiling: 16 << 30,
            policy: Policy::Tcp,
        });
        for _ in 0..2 {
            let (peer, frame) = decode.recv().await.unwrap();
            let reply = leases.handle(&peer, frame).unwrap();
            decode.send(&peer, reply.encode().unwrap()).await.unwrap();
        }
        let (_, part) = decode.recv().await.unwrap();
        assert!(matches!(part, TransportMessage::TensorData { .. }));
        // One part is out; the next waits for the acknowledgement.
        let (peer, cancel) = decode.recv().await.unwrap();
        assert!(matches!(
            leases.handle(&peer, cancel).unwrap(),
            Control::Status(_, Phase::Cancelled)
        ));
    };
    let (sent, ()) = tokio::join!(
        send(&prefill, vec![0; 1000].into(), 512, Policy::Tcp),
        stalled
    );
    let error = sent.unwrap_err().to_string();
    assert!(
        error.contains("timed out after 55 s (403 of 1000 bytes sent)"),
        "{error}"
    );
}
