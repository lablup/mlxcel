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

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::*;
use crate::distributed::disaggregated::handoff_parts::PART_BYTES;
use crate::distributed::disaggregated::serving_protocol::{
    cancel_request, sampling_to_serializable,
};
use crate::distributed::mock_transport::{MockRouter, MockTransport};
use mlxcel_core::generate::SamplingConfig;

/// `bytes` bytes arrived, and no frame waits.
pub(super) fn bytes(bytes: u64) -> Received {
    Received {
        bytes,
        ..Received::default()
    }
}

/// The listener of the router. A handoff is refused unless it names an address.
pub(super) const ROUTER: &str = "127.0.0.1:9870";
pub(super) const EPOCH: RouterEpoch = RouterEpoch::for_tests(10);

/// What one frame carries in these tests, and the payload that needs three.
const FRAME: usize = 8;
const TOTAL: usize = 24;
/// The largest part these tests' node takes.
const PART: usize = 12;
/// How long a [`grant`] lives. Some calls read the real clock, so this is far
/// longer than any test runs.
const TTL: Duration = Duration::from_secs(30);

fn metadata(request_id: u64) -> DecodeMetaFrame {
    DecodeMetaFrame {
        router_epoch: EPOCH,
        request_id,
        max_tokens: 4,
        sampling: sampling_to_serializable(&SamplingConfig::greedy()),
        reply_to: ROUTER.into(),
    }
}

/// A node with one transfer slot and room for one [`TOTAL`] payload, so a grant
/// that is not released shows as a refused second one.
fn node() -> Reservations {
    let mut leases = Reservations::new(2, [3; 32], 8, 1, TOTAL as u64);
    leases.payload_limit = FRAME as u64;
    leases.part_limit = PART;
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
            router_epoch: EPOCH,
            id,
            tenant: *blake3::hash(ROUTER.as_bytes()).as_bytes(),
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
        expires_ms: 1_000 + TTL.as_millis() as u64,
        explain: true,
        limits: true,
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
            Ok(kv)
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
    let cases: [Bad; 9] = [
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
        ("one byte above the part limit", |g| g.part(8..9 + PART, 8)),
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
            let request = metadata(g.ticket.request.id).key();
            let TransportMessage::Control { payload, .. } = cancel_request(request) else {
                panic!()
            };
            assert_eq!(r.cancel_router(ROUTER, &payload).unwrap(), Some(g.ticket));
        }),
        ("drain", |r, _, _| {
            assert_eq!(r.cancel_reserved(), [("p".to_owned(), 1)]);
        }),
        ("expiry", |r, _, now| r.expire(now + TTL)),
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
    assert!(receive(&mut leases, &g, &g.part(8..16, 8), now + TTL).is_err());
    assert_eq!(entry(&leases, &g), (Phase::Cancelled, false));
    // The role loop rejects a refused part itself.
    leases.sweep(now + TTL, |_| bytes(0));
    assert_eq!(leases.take_refused(), []);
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
        let now = assembly
            .append(&[1000, held], &part, 1000, total as u64)
            .unwrap() as usize;
        assert!(assembly.capacity() <= (2 * held).max(now).min(total));
        held = now;
    }
    assert_eq!(assembly.finish().bytes.len(), total);
}

/// The peer chooses the shape, up to a whole frame of dimensions, and the
/// error is logged.
#[test]
fn a_refused_part_is_described_in_a_bounded_message() {
    let error = Assembly::default()
        .append(&vec![usize::MAX; 100_000], &[1], 8, 24)
        .unwrap_err()
        .to_string();
    assert!(error.len() < 256, "{} bytes", error.len());
    assert!(error.contains("100000-dimensional"), "{error}");
}

/// A sender that stops loses its grant long before the ticket expires, one that
/// keeps sending does not, and each lost grant is rejected exactly once.
#[test]
fn a_grant_without_new_parts_is_cancelled() {
    let now = Instant::now();
    let mut leases = node();
    let g = grant(&mut leases, 1, now).unwrap();
    for start in [0, 8] {
        for _ in 0..MAX_IDLE_SWEEPS {
            leases.sweep(now, |_| bytes(0));
        }
        held(receive(
            &mut leases,
            &g,
            &g.part(start..start + 8, start),
            now,
        ));
    }
    for _ in 0..MAX_IDLE_SWEEPS {
        leases.sweep(now, |_| bytes(0));
    }
    assert_eq!(entry(&leases, &g), (Phase::Reserved, true));
    assert_eq!(leases.take_refused(), []);
    leases.sweep(now, |_| bytes(0));
    assert_eq!(entry(&leases, &g), (Phase::Cancelled, false));
    leases.sweep(now + TTL, |_| bytes(0));
    assert_eq!(leases.take_refused(), [("p".to_owned(), 1)]);
    let next = grant(&mut leases, 2, now).expect("the budget is free");
    complete(&mut leases, &next, now);
}

/// [`grant`] for a payload that moves as `version` says.
fn grant_as(leases: &mut Reservations, id: u64, version: u16, now: Instant) -> Grant {
    let g = grant(leases, id, now).unwrap();
    let e = leases.entries.get_mut(&g.ticket.request).unwrap();
    e.offer.version = version;
    e.offer.profile = (version == VERSION_NIXL).then_some(Profile::Host);
    g
}

/// A sender that dies after its grant loses it after the same time whatever the
/// payload's size and way, and what it still sends then is refused (#4374).
#[test]
fn a_silent_sender_loses_every_kind_of_grant() {
    for version in [VERSION_FRAME, VERSION_NIXL, VERSION_PARTS] {
        let now = Instant::now();
        let mut leases = node();
        leases.set_free_rows(1);
        let g = grant_as(&mut leases, 1, version, now);
        // The probe and the reservation are all that ever arrived.
        for _ in 0..MAX_IDLE_SWEEPS {
            leases.sweep(now, |_| bytes(700));
            assert_eq!(entry(&leases, &g).0, Phase::Reserved, "{version}");
            assert_eq!(leases.spare_rows(), 0);
        }
        leases.sweep(now, |_| bytes(700));
        assert_eq!(entry(&leases, &g).0, Phase::Cancelled, "{version}");
        assert_eq!(leases.spare_rows(), 1, "{version}");
        leases.sweep(now, |_| bytes(700));
        assert_eq!(leases.take_refused(), [("p".to_owned(), 1)], "{version}");

        let late = g.ticket.payload(g.data.clone());
        assert!(leases.begin_import("p", &g.header, late, now).is_err());
        assert!(receive(&mut leases, &g, &g.part(0..8, 0), now).is_err());
        assert!(leases.start("p", g.ticket, String::new()).is_err());
        grant(&mut leases, 2, now).expect("the budget is free");
    }
}

/// Bytes of an incomplete frame keep a grant for as long as they arrive, up to
/// its expiry. Those of another peer do not.
#[test]
fn a_slow_sender_keeps_every_kind_of_grant() {
    for version in [VERSION_FRAME, VERSION_NIXL, VERSION_PARTS] {
        let now = Instant::now();
        let mut leases = node();
        let g = grant_as(&mut leases, 1, version, now);
        for second in 0..3 * u64::from(MAX_IDLE_SWEEPS) {
            // One byte every ten seconds.
            leases.sweep(now, |peer| bytes(if peer == "p" { second / 10 } else { 0 }));
        }
        assert_eq!(entry(&leases, &g).0, Phase::Reserved, "{version}");
        for second in 0..=u64::from(MAX_IDLE_SWEEPS) {
            leases.sweep(now, |peer| bytes(if peer == "p" { 5 } else { second }));
        }
        assert_eq!(entry(&leases, &g).0, Phase::Cancelled, "{version}");
    }
}

/// A connection that closes resets the count, which is no sign of life. The
/// count of the next one is.
#[test]
fn a_closed_connection_is_not_a_sign_of_life() {
    let now = Instant::now();
    let mut leases = node();
    let g = grant_as(&mut leases, 1, VERSION_FRAME, now);
    leases.sweep(now, |_| bytes(700));
    for _ in 1..MAX_IDLE_SWEEPS {
        leases.sweep(now, |_| bytes(0));
    }
    assert_eq!(entry(&leases, &g).0, Phase::Reserved);
    leases.sweep(now, |_| bytes(0));
    assert_eq!(entry(&leases, &g).0, Phase::Cancelled);

    let g = grant_as(&mut leases, 2, VERSION_FRAME, now);
    for _ in 0..MAX_IDLE_SWEEPS {
        leases.sweep(now, |_| bytes(0));
    }
    // As many bytes as before the connection closed.
    for _ in 0..MAX_IDLE_SWEEPS {
        leases.sweep(now, |_| bytes(700));
    }
    assert_eq!(entry(&leases, &g).0, Phase::Reserved);
}

/// A role loop that is behind has not looked at the payload yet. Such a frame
/// speaks for the latest grant of its peer only.
#[test]
fn a_frame_that_waits_for_the_role_loop_keeps_its_grant() {
    let now = Instant::now();
    let mut leases = Reservations::new(2, [3; 32], 8, 8, 1 << 20);
    let lost = grant(&mut leases, 1, now).unwrap();
    let next = grant(&mut leases, 2, now).unwrap();
    for _ in 0..3 * MAX_IDLE_SWEEPS {
        leases.sweep(now, |_| Received {
            bytes: 700,
            waiting: true,
            payload: 8,
        });
    }
    assert_eq!(entry(&leases, &lost).0, Phase::Cancelled);
    assert_eq!(entry(&leases, &next).0, Phase::Reserved);
}

/// The parts of a payload can be gigabytes. However a grant ends, the role loop
/// does not free them itself, nor a payload that it refuses.
#[test]
fn received_kv_is_freed_off_the_role_loop() {
    use crate::distributed::disaggregated::handoff_parts::DISCARDED;
    let now = Instant::now();
    let part = |leases: &mut Reservations, id: u64| {
        let g = grant(leases, id, now).unwrap();
        held(receive(leases, &g, &g.part(0..8, 0), now));
        DISCARDED.set(0);
        g
    };
    let mut leases = node();
    let g = part(&mut leases, 1);
    leases
        .transition("p", g.ticket, Phase::Cancelled, now)
        .unwrap();
    assert_eq!(DISCARDED.get(), 1);
    part(&mut leases, 2);
    leases.expire(now + TTL);
    assert_eq!(DISCARDED.get(), 1);
    let g = part(&mut leases, 3);
    let wrong = g.ticket.payload(vec![0; TOTAL + 1].into());
    assert!(leases.begin_import("p", &g.header, wrong, now).is_err());
    // The frame and the part before it.
    assert_eq!(DISCARDED.get(), 2);
    part(&mut leases, 4);
    drop(leases);
    assert_eq!(DISCARDED.get(), 1);
}

#[tokio::test]
async fn discard_frees_on_another_thread() {
    struct Probe(Option<tokio::sync::oneshot::Sender<std::thread::ThreadId>>);
    impl Drop for Probe {
        fn drop(&mut self) {
            let _ = self.0.take().unwrap().send(std::thread::current().id());
        }
    }
    let (freed, thread) = tokio::sync::oneshot::channel();
    crate::distributed::disaggregated::handoff_parts::discard(Probe(Some(freed)));
    assert_ne!(thread.await.unwrap(), std::thread::current().id());
}

/// A NIXL sender has nothing to send while the decode node reads.
#[test]
fn a_nixl_read_in_progress_is_not_idle() {
    let now = Instant::now();
    let mut leases = node();
    let g = grant_as(&mut leases, 1, VERSION_NIXL, now);
    leases.start("p", g.ticket, String::new()).unwrap();
    for _ in 0..3 * MAX_IDLE_SWEEPS {
        leases.sweep(now, |_| bytes(0));
    }
    assert_eq!(entry(&leases, &g).0, Phase::Reserved);
}

/// A prefill node that restarted and serves again does not keep the grant that
/// it lost alive.
#[test]
fn a_later_grant_leaves_the_earlier_one_idle() {
    let now = Instant::now();
    let mut leases = Reservations::new(2, [3; 32], 8, 8, 1 << 20);
    let lost = grant(&mut leases, 1, now).unwrap();
    let next = grant(&mut leases, 2, now).unwrap();
    for second in 0..=u64::from(MAX_IDLE_SWEEPS) {
        leases.sweep(now, |_| bytes(second));
    }
    assert_eq!(entry(&leases, &lost).0, Phase::Cancelled);
    assert_eq!(entry(&leases, &next).0, Phase::Reserved);
}

/// Expiry also runs while another control frame is handled. The rejection it
/// owes waits for the next sweep.
#[test]
fn an_expired_grant_is_still_rejected_after_other_control() {
    let now = Instant::now();
    let mut leases = node();
    grant(&mut leases, 1, now).unwrap();
    let mut next = leases.entries.values().next().unwrap().offer.clone();
    next.request.id = 2;
    next.expires_ms += TTL.as_millis() as u64;
    let later = now + TTL;
    let wall = 1_000 + TTL.as_millis() as u64;
    leases.prepare("q", next, wall, later).expect("budget");
    assert_eq!(leases.take_refused(), [("p".to_owned(), 1)]);
    assert_eq!(leases.take_refused(), []);
    // What a drain cancels joins what was owed.
    leases.expire(later + TTL);
    assert_eq!(leases.cancel_reserved(), [("q".to_owned(), 1)]);
}

/// The restore gets the only reference to the payload, so it can free the bytes
/// before it allocates.
#[test]
fn the_restore_owns_the_payload() {
    struct Owner(Vec<u8>, Arc<AtomicBool>);
    impl AsRef<[u8]> for Owner {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }
    impl Drop for Owner {
        fn drop(&mut self) {
            self.1.store(true, Ordering::Relaxed);
        }
    }
    let now = Instant::now();
    let mut leases = node();
    let g = grant(&mut leases, 1, now).unwrap();
    let e = leases.entries.get_mut(&g.ticket.request).unwrap();
    e.offer.version = VERSION_FRAME;
    let freed = Arc::new(AtomicBool::new(false));
    let owner = Owner(g.data.to_vec(), Arc::clone(&freed));
    let frame = g.ticket.payload(Bytes::from_owner(owner));
    leases
        .import("p", &g.header, frame, now, |_, kv, _| {
            assert!(!freed.load(Ordering::Relaxed));
            drop(kv);
            let freed = freed.load(Ordering::Relaxed);
            assert!(freed, "another reference keeps the payload");
            Ok(())
        })
        .unwrap();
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
        Ok(Some(Control::Capabilities(1, 2, _, 8)))
    ));
    let probe = |size| Control::BulkProbe(1, Profile::Host, size, true);
    assert!(matches!(
        leases.control("p", probe(9)),
        Ok(Some(Control::PartsCapabilities(1, 2, _, 24, 12)))
    ));
    assert!(matches!(
        leases.control("p", probe(8)),
        Ok(Some(Control::Capabilities(1, 2, _, 8)))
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
            router_epoch: EPOCH,
            id: 1,
            tenant: *blake3::hash(ROUTER.as_bytes()).as_bytes(),
        },
        layout: [3; 32],
        prompt: 5,
        metadata: &metadata(1),
        feedback: None,
        bytes,
        max_frame,
    }
    .send(transport, DECODE, &mut Inbox::default(), policy)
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
            let restore = |_, kv: Bytes, _| {
                assert!(kv == want, "the payload changed on the way");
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

/// Parts work between nodes of different NIXL policies and frame caps, and a
/// node that requires NIXL refuses them.
#[tokio::test]
async fn parts_cross_policies_and_frame_caps() {
    let bytes: Bytes = (0..=255).cycle().take(1000).collect::<Vec<u8>>().into();
    for (sender, receiver, caps, part) in [
        (Policy::Prefer, Policy::Tcp, (512, 512), 403),
        (Policy::Tcp, Policy::Prefer, (512, 512), 403),
        // The smaller part limit wins in both directions.
        (Policy::Tcp, Policy::Tcp, (512, 300), 191),
        (Policy::Tcp, Policy::Tcp, (300, 512), 191),
    ] {
        let (prefill, decode) = pair().await;
        let (sent, (version, shapes)) = tokio::join!(
            send(&prefill, bytes.clone(), caps.0, sender),
            serve(&decode, caps.1, receiver, &bytes)
        );
        sent.unwrap();
        assert_eq!(version, VERSION_PARTS);
        assert_eq!(shapes[0], [part, 0], "{sender:?} to {receiver:?} {caps:?}");
    }
    let (prefill, decode) = pair().await;
    let required = async {
        let mut leases = Reservations::live(Endpoint {
            layout: [3; 32],
            max_frame: 512,
            ceiling: 16 << 30,
            policy: Policy::Required,
        });
        let (peer, probe) = decode.recv().await.unwrap();
        let answer = leases.handle(&peer, probe).unwrap();
        assert!(matches!(answer, Control::Reject(_)));
        decode.send(&peer, answer.encode().unwrap()).await.unwrap();
    };
    let (sent, ()) = tokio::join!(send(&prefill, bytes, 512, Policy::Tcp), required);
    assert!(sent.unwrap_err().to_string().contains("refused"));
    assert_eq!(prefill.sent_count(), 1, "nothing followed the probe");
}

/// An answer that does not fit the transfer ends it, and the sender cancels its
/// grant.
#[tokio::test]
async fn a_wrong_answer_ends_the_transfer_and_cancels_the_grant() {
    type Answer = fn(Ticket, u64) -> Control;
    // 1000 bytes in parts of 403: the answer comes after `parts` of them.
    let cases: [(&str, usize, Answer); 5] = [
        ("too much", 1, |t, held| Control::Received(t, held + 1)),
        ("too little", 2, |t, _| Control::Received(t, 403)),
        ("partial at the end", 3, Control::Received),
        ("early import", 1, |t, _| {
            Control::Status(t, Phase::Imported)
        }),
        ("rejection", 2, |t, _| Control::Reject(t.attempt)),
    ];
    for (name, parts, answer) in cases {
        let (prefill, decode) = pair().await;
        let peer = async {
            let mut leases = Reservations::live(Endpoint {
                layout: [3; 32],
                max_frame: 512,
                ceiling: 16 << 30,
                policy: Policy::Tcp,
            });
            let mut held = 0;
            for received in 0.. {
                let (peer, frame) = decode.recv().await.unwrap();
                let reply = if let TransportMessage::TensorData { data, .. } = &frame {
                    held += data.len() as u64;
                    let ticket = leases.entries.values().next().unwrap().ticket;
                    // The probe and the reservation came first.
                    if received - 1 == parts {
                        answer(ticket, held)
                    } else {
                        Control::Received(ticket, held)
                    }
                } else {
                    let reply = leases.handle(&peer, frame).unwrap();
                    if matches!(reply, Control::Status(_, Phase::Cancelled)) {
                        assert_eq!(received, parts + 2, "{name}: sent on");
                        return;
                    }
                    reply
                };
                decode.send(&peer, reply.encode().unwrap()).await.unwrap();
            }
        };
        let transfer = tokio::time::timeout(Duration::from_secs(20), async {
            tokio::join!(send(&prefill, vec![0; 1000].into(), 512, Policy::Tcp), peer)
        });
        let (sent, ()) = transfer.await.expect(name);
        assert!(sent.is_err(), "{name}");
    }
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

/// What a decode node sends to the prefill node when another member names that node
/// as the router of its own handoff.
fn stray_result() -> TransportMessage {
    let result = ResultFrame {
        router_epoch: RouterEpoch::random(),
        request_id: 1,
        phase: ResultPhase::Continuation,
        tokens: vec!["stray".to_owned()],
        token_ids: vec![1],
        start_sequence: 1,
        done: true,
        error: None,
        generated_tokens: Some(1),
        prompt_cache_enabled: None,
    };
    result.encode().unwrap()
}

/// Frames of the decode node that are no handoff controls do not end a transfer
/// (#4428). A malformed handoff control does.
#[tokio::test(start_paused = true)]
async fn results_of_the_decode_node_do_not_end_a_transfer() {
    for malformed in [false, true] {
        let (prefill, decode) = pair().await;
        let peer = async {
            let control = async || Control::decode(decode.recv().await.unwrap().1).unwrap();
            let reply = async |c: Control| {
                let tensor = TransportMessage::TensorData {
                    tensor_id: "stray".to_owned(),
                    shape: vec![0],
                    data: Bytes::new(),
                };
                for frame in [stray_result(), tensor, c.encode().unwrap()] {
                    decode.send(PREFILL, frame).await.unwrap();
                }
            };
            let Control::Probe(attempt) = control().await else {
                panic!()
            };
            if malformed {
                let frame = TransportMessage::Control {
                    operation: OP.to_owned(),
                    payload: Bytes::from_static(b"{}"),
                };
                return decode.send(PREFILL, frame).await.unwrap();
            }
            reply(Control::Capabilities(attempt, 2, [3; 32], 8)).await;
            let Control::Reserve(offer, _) = control().await else {
                panic!()
            };
            let ticket = Ticket {
                epoch: 2,
                nonce: 5,
                attempt,
                request: offer.request,
            };
            reply(Control::Status(ticket, Phase::Reserved)).await;
            decode.recv().await.unwrap();
            reply(Control::Status(ticket, Phase::Imported)).await;
        };
        let started = tokio::time::Instant::now();
        let data = Bytes::from_static(b"abcdefgh");
        let sent = tokio::select! {
            sent = send(&prefill, data, 256 << 20, Policy::Tcp) => sent,
            // The peer would wait forever for a sender that gave up.
            () = async { peer.await; std::future::pending().await } => unreachable!(),
        };
        assert_eq!(sent.is_err(), malformed, "{sent:?}");
        assert!(started.elapsed() < PROBE_LIMIT);
    }
}

/// A stream of such frames does not move the deadline of a wait.
#[tokio::test(start_paused = true)]
async fn a_stream_of_results_does_not_extend_a_transfer() {
    let (prefill, decode) = pair().await;
    let started = tokio::time::Instant::now();
    let step = Duration::from_millis(10);
    let flood = async {
        for _ in 0..2 * PROBE_LIMIT.as_millis() / step.as_millis() {
            for _ in 0..8 {
                decode.send(PREFILL, stray_result()).await.unwrap();
            }
            tokio::time::advance(step).await;
        }
        std::future::pending().await
    };
    let data = Bytes::from_static(b"abcdefgh");
    let sent = tokio::select! {
        sent = send(&prefill, data, 256 << 20, Policy::Tcp) => sent,
        () = flood => unreachable!(),
        () = tokio::time::sleep(PROBE_LIMIT * 2) => panic!("the probe has no deadline"),
    };
    let error = sent.unwrap_err().to_string();
    assert!(
        error.contains("did not answer the handoff probe"),
        "{error}"
    );
    assert!(started.elapsed() < PROBE_LIMIT + Duration::from_secs(1));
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
        let ticket = leases.entries.values().next().unwrap().ticket;
        for part in 0..2 {
            let (_, frame) = decode.recv().await.unwrap();
            assert!(matches!(frame, TransportMessage::TensorData { .. }));
            // The second part is never acknowledged, so the third waits.
            if part == 0 {
                let ack = Control::Received(ticket, 403).encode().unwrap();
                decode.send(PREFILL, ack).await.unwrap();
            }
        }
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
        error.contains("timed out after 55 s (403 of 1000 bytes acknowledged)"),
        "{error}"
    );
}

/// A repeat of the payload joins the running import, and the sender is not
/// idle while it waits for the end of a long one.
#[test]
fn a_running_import_keeps_its_grant_and_takes_no_repeat() -> anyhow::Result<()> {
    let now = Instant::now();
    let mut leases = Reservations::new(2, [3; 32], 4, 4, 1 << 20);
    let grant = grant(&mut leases, 1, now)?;
    let deliver = |leases: &mut Reservations| {
        let frame = TransportMessage::TensorData {
            tensor_id: grant.ticket.tag(),
            shape: vec![TOTAL],
            data: grant.data.clone(),
        };
        leases.begin_import("p", &grant.header, frame, now)
    };
    assert!(matches!(deliver(&mut leases)?, Arrival::Import(_)));
    assert!(matches!(deliver(&mut leases)?, Arrival::Running));
    for _ in 0..60 {
        leases.sweep(now, |_| bytes(0));
    }
    assert_eq!(leases.take_refused(), []);
    leases.imported("p", grant.ticket, now)?;
    assert!(matches!(
        deliver(&mut leases)?,
        Arrival::Duplicate(Control::Status(_, Phase::Imported))
    ));
    Ok(())
}
