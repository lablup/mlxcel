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

//! What one source can take from a decode node (#4386): several nodes on one
//! host against a node on another.

use super::super::source::PACE_GRACE_SWEEPS;
use super::parts_tests::bytes;
use super::tests::{ask, ask_with, prepared, wall};
use super::*;

/// One host with a node per port, and a node on another host.
fn first(port: u64) -> String {
    format!("10.0.0.1:{port}")
}
const SECOND: &str = "10.0.0.2:1";

fn node(max_entries: usize, rows: usize) -> Reservations {
    let mut leases = Reservations::new(2, [3; 32], max_entries, 64, 1 << 40);
    leases.set_free_rows(rows);
    leases
}

/// Ask as a sender that knows [`Control::Limited`].
fn ask_new(leases: &mut Reservations, id: u64, peer: &str) -> Option<Control> {
    ask_with(leases, id, peer, |offer| offer.limits = true)
}

fn ticket(answer: Option<Control>) -> Ticket {
    match answer {
        Some(Control::Status(ticket, Phase::Reserved)) => ticket,
        other => panic!("no grant: {other:?}"),
    }
}

/// Hand the payload of a grant over, up to its active stream.
fn complete(leases: &mut Reservations, peer: &str, ticket: Ticket) {
    let (_, mut meta, data) = prepared();
    meta.request_id = ticket.request.id;
    let header = serde_json::to_vec(&meta).unwrap();
    let now = Instant::now();
    let restore = |_, _, _| Ok(());
    leases
        .import(peer, &header, ticket.payload(data), now, restore)
        .unwrap();
    assert!(leases.transition(peer, ticket, Phase::Active, now).unwrap());
}

/// Take the only answer: the grant of `peer`.
fn served(leases: &mut Reservations, peer: &str) -> Ticket {
    let mut answers = leases.serve_waiting(wall(), Instant::now());
    let (to, answer) = answers.pop().expect("nobody was served");
    assert_eq!((to.as_str(), answers.len()), (peer, 0));
    ticket(Some(answer))
}

fn sweep(leases: &mut Reservations, received: impl Fn(&str) -> u64) {
    leases.sweep(Instant::now(), |peer| bytes(received(peer)));
}

/// A host that waits under many ports leaves places for others, and gets them
/// back when its reservations end.
#[test]
fn one_source_cannot_fill_the_waiting_list() {
    let mut leases = node(4096, 0);
    let limit = source_share(MAX_WAITING) as u64;
    for id in 1..=limit {
        assert!(ask(&mut leases, id, &first(id)).is_none());
    }
    let refused = SourceLimit::Waiting(48);
    assert_eq!(
        ask_new(&mut leases, 100, &first(100)),
        Some(Control::Limited(100, refused))
    );
    // Older nodes get an answer that they know.
    assert_eq!(
        ask(&mut leases, 101, &first(101)),
        Some(Control::NoSlot(101, 0))
    );
    let oldest = ask_with(&mut leases, 102, &first(102), |o| o.explain = false);
    assert_eq!(oldest, Some(Control::Reject(102)));

    assert!(ask_new(&mut leases, 200, SECOND).is_none());
    leases.set_free_rows(2);
    let answers = leases.serve_waiting(wall(), Instant::now());
    let peers: Vec<_> = answers.iter().map(|(peer, _)| peer.as_str()).collect();
    assert_eq!(peers, ["10.0.0.1:1", SECOND]);
    let granted = answers.into_iter().nth(1).unwrap().1;
    complete(&mut leases, SECOND, ticket(Some(granted)));
    // A place of the first host is free again.
    assert!(ask_new(&mut leases, 103, &first(103)).is_none());
}

/// Pairs of a reservation and its cancellation leave records for others. None is
/// evicted: each ticket stays refused until it expires.
#[test]
fn one_source_cannot_fill_the_replay_fences() {
    let mut leases = node(8, 8);
    let expires = wall().unwrap() + 30_000;
    let reserve = |leases: &mut Reservations, id: u64, limits| {
        ask_with(leases, id, &first(id), |offer| {
            offer.expires_ms = expires;
            offer.limits = limits;
        })
    };
    let mut cancelled = Vec::new();
    for id in 1..=6 {
        let ticket = ticket(reserve(&mut leases, id, true));
        let answer = leases.control(&first(id), Control::Cancel(ticket)).unwrap();
        assert_eq!(answer, Some(Control::Status(ticket, Phase::Cancelled)));
        cancelled.push(ticket);
    }
    assert_eq!(
        reserve(&mut leases, 7, true),
        Some(Control::Limited(7, SourceLimit::Grants(6)))
    );
    assert_eq!(reserve(&mut leases, 7, false), Some(Control::Reject(7)));

    let granted = ticket(ask_new(&mut leases, 20, SECOND));
    complete(&mut leases, SECOND, granted);

    for (id, ticket) in (1..).zip(&cancelled) {
        let again = reserve(&mut leases, id, true);
        assert_eq!(again, Some(Control::Status(*ticket, Phase::Cancelled)));
        let late = ticket.payload(Bytes::from_static(b"abcdefgh"));
        let peer = first(id);
        assert!(
            leases
                .begin_import(&peer, b"", late, Instant::now())
                .is_err()
        );
    }
    leases.expire(Instant::now() + Duration::from_secs(31));
    ticket(ask_new(&mut leases, 8, &first(8)));
}

/// The cancellations of routers have the same share, per host of the router.
#[test]
fn one_source_cannot_fill_the_router_cancellations() {
    let mut leases = node(8, 8);
    let mut cancel = |peer: &str, id: u64| {
        let mut key = 10u64.to_le_bytes().to_vec();
        key.extend_from_slice(&id.to_le_bytes());
        leases.cancel_router(peer, &key).is_ok()
    };
    assert!((1..=6).all(|id| cancel(&first(id), id)));
    assert!(!cancel(&first(7), 7));
    assert!(cancel(SECOND, 7));
    // A repeat takes no place.
    assert!(cancel(&first(1), 1));
}

/// A host that reserved every row and sends next to nothing loses one to another
/// host that waits, before that one gives up, and none to its own nodes.
#[test]
fn slow_grants_give_way_to_another_source_only() {
    let mut leases = node(4096, 4);
    for id in 1..=4 {
        ticket(ask(&mut leases, id, &first(id)));
    }
    assert!(ask(&mut leases, 5, &first(5)).is_none());
    // Probes keep every grant from being idle.
    let mut second = 0;
    let mut trickle = |leases: &mut Reservations| {
        second += 1;
        sweep(leases, |_| 100 * second);
        leases.serve_waiting(wall(), Instant::now())
    };
    for _ in 0..=PACE_GRACE_SWEEPS {
        assert_eq!(trickle(&mut leases), []);
    }
    assert_eq!(leases.take_refused(), []);

    assert!(ask(&mut leases, 6, SECOND).is_none());
    // The one that waited longer is of the same host as the grants.
    let granted = served(&mut leases, SECOND);
    assert_eq!(leases.take_refused().len(), 1);
    complete(&mut leases, SECOND, granted);
    leases.set_free_rows(3);
    assert_eq!(trickle(&mut leases), []);
    assert_eq!(leases.take_refused(), []);
}

/// However large the payload claims to be, bytes have to come at the pace that
/// it needs. A transfer with that pace keeps its row until its ticket expires.
#[test]
fn a_transfer_at_pace_keeps_its_row() {
    const PAYLOAD: u64 = 1 << 30;
    // Just enough to end within the lifetime of an offer.
    let pace = PAYLOAD.div_ceil(58);
    for (rate, kept) in [(pace, true), (pace / 2, false)] {
        let mut leases = node(4096, 1);
        ticket(ask_with(&mut leases, 1, &first(1), |offer| {
            offer.payload_bytes = PAYLOAD;
            offer.expires_ms += 28_000;
        }));
        let expires = wall().unwrap() + 58_000;
        let mut given_up = false;
        for second in 0..57 {
            // Its peer has sent other payloads before this one.
            sweep(&mut leases, |_| (7 << 30) + second * rate);
            if second % 20 == 0 {
                leases.waiting.clear();
                let waiting = ask_with(&mut leases, 100 + second, SECOND, |offer| {
                    offer.expires_ms = expires;
                });
                assert!(waiting.is_none());
            }
            given_up |= !leases.serve_waiting(wall(), Instant::now()).is_empty();
            if given_up {
                break;
            }
        }
        assert_eq!(given_up, !kept, "{rate}");
    }
}

/// A row that becomes free goes to the source without a grant, even if nodes of
/// the other one have waited longer. Otherwise a host could pass its rows on
/// among its ports for longer than anybody waits.
#[test]
fn a_free_row_goes_to_the_source_without_one() {
    let mut leases = node(4096, 1);
    let held = ticket(ask(&mut leases, 1, &first(1)));
    for id in 2..=5 {
        assert!(ask(&mut leases, id, &first(id)).is_none());
    }
    assert!(ask(&mut leases, 6, SECOND).is_none());
    leases.control(&first(1), Control::Cancel(held)).unwrap();
    let granted = served(&mut leases, SECOND);
    leases.control(SECOND, Control::Cancel(granted)).unwrap();
    // Then they get it, in their order.
    for id in 2..=5 {
        let granted = served(&mut leases, &first(id));
        leases
            .control(&first(id), Control::Cancel(granted))
            .unwrap();
    }
}

/// A slow grant gives back its bytes too, not only its row.
#[test]
fn a_slow_grant_does_not_keep_the_budget_from_another_source() {
    let mut leases = node(4096, 8);
    leases.byte_limit = 8;
    ticket(ask(&mut leases, 1, &first(1)));
    assert_eq!(ask(&mut leases, 2, SECOND), Some(Control::Reject(2)));
    for second in 0..=u64::from(PACE_GRACE_SWEEPS) {
        sweep(&mut leases, |_| 100 * second);
    }
    assert_eq!(ask(&mut leases, 3, &first(2)), Some(Control::Reject(3)));
    ticket(ask(&mut leases, 4, SECOND));
    assert_eq!(leases.take_refused(), [(first(1), 1)]);
}

/// One prefill node fills the batch with active streams, one handoff after the
/// other. Several nodes on one host hold as many grants as there are rows.
#[test]
fn one_source_alone_uses_every_row() {
    // Above the share of any other limit, below the 64 transfers in progress.
    const ROWS: usize = 60;
    let mut leases = node(4096, ROWS);
    for id in 1..=ROWS as u64 {
        let granted = ticket(ask(&mut leases, id, &first(1)));
        complete(&mut leases, &first(1), granted);
        leases.set_free_rows(ROWS - id as usize);
    }
    assert!(ask(&mut leases, 100, &first(1)).is_none());

    let mut leases = node(4096, ROWS);
    for id in 1..=ROWS as u64 {
        ticket(ask(&mut leases, id, &first(id)));
    }
    assert!(ask(&mut leases, 100, &first(100)).is_none());
}

/// An older node neither sends the new field nor gets the new answer, and ignores
/// the field in an offer.
#[test]
fn the_limits_field_is_optional_on_the_wire() {
    let mut leases = node(8, 0);
    ask(&mut leases, 1, SECOND);
    let mut offer = leases.waiting[0].offer.clone();
    let old = serde_json::to_value(&offer).unwrap();
    assert!(old.get("limits").is_none());
    assert_eq!(serde_json::from_value::<Offer>(old).unwrap(), offer);
    offer.limits = true;
    let new = serde_json::to_value(&offer).unwrap();
    assert_eq!(new["limits"], true);
}

/// The IPv6 addresses of one /64 are one source, like in the handshake limits.
#[test]
fn a_source_is_an_address_without_its_port() {
    let same = |a: &str, b: &str| Source::of(a) == Source::of(b);
    assert!(same("10.0.0.1:1", "10.0.0.1:2"));
    assert!(same("10.0.0.1:1", "[::ffff:10.0.0.1]:2"));
    assert!(same("[2001:db8:1:2::1]:1", "[2001:db8:1:2:3::4]:2"));
    assert!(!same("[2001:db8:1:2::1]:1", "[2001:db8:1:3::1]:1"));
    assert!(!same("10.0.0.1:1", "10.0.0.2:1"));
    assert!(same("node-a", "node-a") && !same("node-a", "node-b"));
}
