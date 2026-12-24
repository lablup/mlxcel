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
use crate::distributed::test_log::Log;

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

/// Like [`served`], but other grants end for it, whose answers come first.
fn replaced(leases: &mut Reservations, peer: &str) -> (Vec<(String, Control)>, Ticket) {
    let mut answers = leases.serve_waiting(wall(), Instant::now());
    let (to, answer) = answers.pop().expect("nobody was served");
    assert_eq!(to, peer);
    (answers, ticket(Some(answer)))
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
    let (ended, granted) = replaced(&mut leases, SECOND);
    // An older node gets an answer that it knows.
    assert!(matches!(ended.as_slice(), [(_, Control::Reject(1..=4))]));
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

/// The sources take turns even if one always has nodes that wait and the other is
/// back only after each import. Every row that becomes free is worth one second,
/// and nobody of the larger host waits so long that it gives up.
#[test]
fn unequal_sources_take_turns() {
    const THIRD: &str = "10.0.0.3:1";
    let mut leases = node(4096, 0);
    let mut id = 0;
    let mut wait = |leases: &mut Reservations, peer: &str| {
        id += 1;
        assert!(ask(leases, id, peer).is_none(), "{peer}");
    };
    let peers: Vec<_> = (1..=6).map(first).collect();
    for peer in peers.iter().map(String::as_str).chain([SECOND, THIRD]) {
        wait(&mut leases, peer);
    }
    let mut served = HashMap::new();
    for second in 0..60 {
        leases.set_free_rows(1);
        let mut answers = leases.serve_waiting(wall(), Instant::now());
        let (peer, answer) = answers.pop().expect("a free row was left");
        assert!(answers.is_empty());
        complete(&mut leases, &peer, ticket(Some(answer)));
        leases.set_free_rows(0);
        *served.entry(peer.clone()).or_insert(0) += 1;
        // Each is back at once with its next request, behind the others.
        wait(&mut leases, &peer);
        sweep(&mut leases, |_| second);
    }
    assert_eq!((served[SECOND], served[THIRD]), (20, 20));
    assert!(peers.iter().all(|peer| served[peer] >= 3), "{served:?}");
}

/// A second node of the larger host is not passed over by the only node of
/// another one, which asks again after each import.
#[test]
fn a_returning_source_does_not_pass_the_other() {
    let mut leases = node(4096, 1);
    for id in 1..=2 {
        let answer = ask(&mut leases, id, &first(id));
        assert_eq!(answer.is_some(), id == 1);
    }
    let held = leases.entries.values().next().unwrap().ticket;
    assert!(ask(&mut leases, 3, SECOND).is_none());
    complete(&mut leases, &first(1), held);
    let granted = served(&mut leases, SECOND);
    complete(&mut leases, SECOND, granted);
    assert!(ask(&mut leases, 4, SECOND).is_none());
    served(&mut leases, &first(2));
}

/// A grant can hold all the bytes, and its peer can renew it before it has to
/// show any pace. Whoever waits for the bytes comes before the renewal. An offer
/// that is larger than the whole budget does not wait.
#[test]
fn a_renewed_grant_does_not_keep_the_bytes_from_others() {
    let mut leases = node(4096, 8);
    leases.byte_limit = 8;
    ticket(ask(&mut leases, 1, &first(1)));
    for _ in 0..5 {
        sweep(&mut leases, |_| 0);
    }
    assert!(ask(&mut leases, 100, SECOND).is_none());
    let mut granted = None;
    for second in 6..=24 {
        sweep(&mut leases, |_| 0);
        if second % 9 == 0 {
            assert!(ask(&mut leases, second, &first(1)).is_none());
        }
        let mut answers = leases.serve_waiting(wall(), Instant::now());
        if let Some((peer, answer)) = answers.pop() {
            assert_eq!((peer.as_str(), second), (SECOND, 9));
            granted = Some(ticket(Some(answer)));
            break;
        }
    }
    complete(&mut leases, SECOND, granted.expect("never served"));
    let huge = ask_with(&mut leases, 200, SECOND, |o| o.payload_bytes = 9);
    assert_eq!(huge, Some(Control::Reject(200)));
}

/// A host holds every row and all bytes under one port per row, and renews one
/// grant per second, each within its grace. What one gives back is not enough for
/// the reservation of another host, and must not go to the renewal.
#[test]
fn staggered_renewals_do_not_keep_a_larger_reservation_out() {
    const PORTS: u64 = 9;
    let mut leases = node(4096, PORTS as usize);
    leases.byte_limit = 10 * PORTS;
    let renew = |leases: &mut Reservations, id: u64| {
        ask_with(leases, id, &first(id % PORTS), |o| o.payload_bytes = 10)
    };
    for id in 1..=PORTS {
        ticket(renew(&mut leases, id));
    }
    let (mut waited, mut served) = (None, 0);
    for second in 0..60 {
        if second >= 12 && waited.is_none() {
            let answer = ask_with(&mut leases, 1000 + second, SECOND, |o| {
                o.payload_bytes = 11;
            });
            assert!(answer.is_none());
            waited = Some(0);
        }
        sweep(&mut leases, |_| 0);
        renew(&mut leases, PORTS + 1 + second);
        for (peer, answer) in leases.serve_waiting(wall(), Instant::now()) {
            if peer == SECOND {
                let ticket = ticket(Some(answer));
                for phase in [Phase::Imported, Phase::Active, Phase::Released] {
                    let now = Instant::now();
                    assert!(leases.transition(SECOND, ticket, phase, now).unwrap());
                }
                served += 1;
                waited = None;
            }
        }
        if let Some(waited) = &mut waited {
            *waited += 1;
            assert!(*waited <= 3, "still waiting in second {second}");
        }
    }
    assert!(served >= 12, "{served}");
}

/// The same with renewals that were queued in advance, so that the wait of one ends
/// each second. That must not get it past the reservation of the other host.
#[test]
fn queued_renewals_do_not_keep_a_larger_reservation_out() {
    const ROWS: u64 = 9;
    // One grant per second ends, so a wait ends each second from 21 on.
    const QUEUED: usize = MAX_ROW_WAIT_SWEEPS as usize + 5;
    let mut leases = node(4096, ROWS as usize);
    leases.byte_limit = 10 * ROWS;
    let queue = |leases: &mut Reservations, id: u64| {
        ask_with(leases, id, &first(id), |o| o.payload_bytes = 10)
    };
    let mut held: VecDeque<_> = (1..=ROWS)
        .map(|id| (first(id), ticket(queue(&mut leases, id))))
        .collect();
    let (mut waited, mut served, mut renewed) = (None, 0, 0);
    let mut ids = ROWS + 1..1000;
    for second in 0..100 {
        // By then the queue is full, and the oldest renewal in it waited 20 s.
        if second >= 45 && waited.is_none() {
            let answer = ask_with(&mut leases, 1000 + second, SECOND, |o| {
                o.payload_bytes = 11;
            });
            assert!(answer.is_none());
            waited = Some(0);
        }
        sweep(&mut leases, |_| 0);
        // One per second goes, and two come until the queue is full.
        for id in ids.by_ref().take(2) {
            if leases.waiting.len() < QUEUED {
                assert!(queue(&mut leases, id).is_none());
            }
        }
        if let Some((peer, ticket)) = held.pop_front() {
            leases.control(&peer, Control::Cancel(ticket)).unwrap();
        }
        for (peer, answer) in leases.serve_waiting(wall(), Instant::now()) {
            let Control::Status(ticket, Phase::Reserved) = answer else {
                assert_ne!(peer, SECOND, "refused in second {second}: {answer:?}");
                continue;
            };
            if peer == SECOND {
                for phase in [Phase::Imported, Phase::Active, Phase::Released] {
                    let now = Instant::now();
                    assert!(leases.transition(SECOND, ticket, phase, now).unwrap());
                }
                served += 1;
                waited = None;
            } else {
                held.push_back((peer, ticket));
                renewed += 1;
            }
        }
        if let Some(waited) = &mut waited {
            *waited += 1;
            assert!(*waited <= 3, "still waiting in second {second}");
        }
    }
    assert!(served >= 12, "{served}");
    assert!(renewed >= 50, "{renewed}");
}

/// A source whose grant ended early gets behind a reservation that waited by then,
/// and is served when that one is gone. A source without a failure passes, and an
/// offer larger than the budget never waits.
#[test]
fn a_failed_grant_only_delays_its_source() {
    // Large enough that a sending peer is never too slow.
    const PART: u64 = 8 << 20;
    let part = |leases: &mut Reservations, id, peer: &str| {
        ask_with(leases, id, peer, |o| o.payload_bytes = PART)
    };
    let answered = |leases: &mut Reservations, now| {
        let answers = leases.serve_waiting(wall(), now).into_iter();
        let mut answers: Vec<_> = answers
            .map(|(peer, answer)| match answer {
                Control::Status(ticket, Phase::Reserved) => (peer, Some(ticket)),
                Control::Reject(_) => (peer, None),
                other => panic!("{other:?}"),
            })
            .collect();
        answers.sort_by(|(a, _), (b, _)| a.cmp(b));
        answers
    };
    let large = |id, leases: &mut Reservations| {
        ask_with(leases, id, SECOND, |o| o.payload_bytes = 3 * PART)
    };
    for expires in [false, true] {
        let mut leases = node(4096, 8);
        leases.byte_limit = 3 * PART;
        let mut now = Instant::now();
        ticket(part(&mut leases, 1, "10.0.0.3:1"));
        let lost = ticket(ask_with(&mut leases, 2, &first(1), |offer| {
            offer.payload_bytes = PART;
            if expires {
                offer.expires_ms -= 28_000;
            }
        }));
        assert!(large(3, &mut leases).is_none());
        if expires {
            now += Duration::from_secs(3);
        } else {
            leases.control(&first(1), Control::Cancel(lost)).unwrap();
        }
        leases.expire(now);
        let huge = ask_with(&mut leases, 4, "10.0.0.4:1", |o| {
            o.payload_bytes = 3 * PART + 1
        });
        assert_eq!(huge, Some(Control::Reject(4)));
        for _ in 0..5 {
            leases.sweep(now, |_| bytes(0));
        }
        assert!(part(&mut leases, 5, &first(1)).is_none());
        assert_eq!(answered(&mut leases, now), [], "{expires}");
        assert!(part(&mut leases, 6, "10.0.0.5:1").is_none());
        let passed = answered(&mut leases, now);
        assert!(matches!(passed.as_slice(), [(peer, Some(_))] if peer == "10.0.0.5:1"));

        // The first grant keeps sending, so the large one never fits. Its next
        // try is behind the source that failed.
        for second in 1..=u64::from(MAX_ROW_WAIT_SWEEPS) - 4 {
            leases.sweep(now, |_| bytes(second << 20));
        }
        let after = answered(&mut leases, now);
        assert!(
            matches!(after.as_slice(), [(a, Some(_)), (b, None)] if *a == first(1) && b == SECOND),
            "{after:?}"
        );
        assert!(large(7, &mut leases).is_none());
        assert_eq!(answered(&mut leases, now), []);
        assert!(leases.failures.is_empty());
    }
}

/// A failure from before a reservation came does not count against its source.
#[test]
fn an_older_failure_does_not_delay_a_source() {
    let mut leases = node(4096, 8);
    leases.byte_limit = 24;
    let large = |leases: &mut Reservations, id, peer: &str| {
        ask_with(leases, id, peer, |o| o.payload_bytes = 24)
    };
    ticket(ask(&mut leases, 1, "10.0.0.3:1"));
    let lost = ticket(ask(&mut leases, 2, &first(1)));
    // Its own source remembers the failure, since this one waited by then.
    assert!(large(&mut leases, 3, &first(2)).is_none());
    leases.control(&first(1), Control::Cancel(lost)).unwrap();
    assert!(large(&mut leases, 4, SECOND).is_none());
    assert!(ask(&mut leases, 5, &first(1)).is_none());
    served(&mut leases, &first(1));
}

/// A reservation that got a row but no bytes hears that.
#[test]
fn a_wait_for_bytes_ends_with_its_reason() {
    let mut leases = node(4096, 8);
    leases.byte_limit = 8;
    ticket(ask(&mut leases, 1, &first(1)));
    assert!(ask_new(&mut leases, 2, &first(2)).is_none());
    for second in 0..=u64::from(MAX_ROW_WAIT_SWEEPS) {
        sweep(&mut leases, |_| second << 20);
    }
    let answers = leases.serve_waiting(wall(), Instant::now());
    let reason = Control::Limited(2, SourceLimit::Room(20));
    assert_eq!(answers, [(first(2), reason)]);
}

/// A slow grant gives back its bytes, not only its row, and only to another
/// source. The node that loses it hears why.
#[test]
fn a_slow_grant_does_not_keep_the_budget_from_another_source() {
    let mut leases = node(4096, 8);
    leases.byte_limit = 8;
    ticket(ask_new(&mut leases, 1, &first(1)));
    for second in 0..=u64::from(PACE_GRACE_SWEEPS) {
        sweep(&mut leases, |_| 100 * second);
    }
    assert!(ask(&mut leases, 3, &first(2)).is_none());
    assert_eq!(leases.serve_waiting(wall(), Instant::now()), []);
    assert!(ask(&mut leases, 4, SECOND).is_none());
    let (ended, _) = replaced(&mut leases, SECOND);
    let pace = Control::Limited(1, SourceLimit::Pace(64 * 1024));
    assert_eq!(ended, [(first(1), pace)]);
    assert_eq!(leases.take_refused(), []);
}

/// Slow grants end only for a reservation that then fits, and no more of them
/// than it needs.
#[test]
fn slow_grants_do_not_end_for_nothing() {
    let slow = |sizes: &[u64], limit: u64, entries: usize| {
        let mut leases = node(entries, 8);
        leases.byte_limit = limit;
        for (id, size) in (1..).zip(sizes) {
            let grant = ask_with(&mut leases, id, &first(id), |o| o.payload_bytes = *size);
            ticket(grant);
        }
        for _ in 0..=PACE_GRACE_SWEEPS + 1 {
            sweep(&mut leases, |_| 0);
        }
        leases
    };
    let ended = |leases: &mut Reservations, size: u64| {
        let waiting = ask_with(leases, 100, SECOND, |o| o.payload_bytes = size);
        assert!(waiting.is_none());
        let answers = leases.serve_waiting(wall(), Instant::now());
        let ended = answers.iter().filter(|(peer, _)| peer != SECOND);
        (
            ended.count(),
            answers.iter().any(|(peer, _)| peer == SECOND),
        )
    };
    // Another grant, which is not slow, holds what this one needs.
    let mut leases = slow(&[8, 8], 32, 4096);
    ticket(ask_with(&mut leases, 50, "10.0.0.3:1", |o| {
        o.payload_bytes = 16;
    }));
    assert_eq!(ended(&mut leases, 24), (0, false));
    // The table has no room for another record, and an end leaves its own.
    let mut leases = slow(&[8, 8], 32, 3);
    ticket(ask(&mut leases, 50, "10.0.0.3:1"));
    assert_eq!(ended(&mut leases, 8), (0, false));
    // Two of the four are enough, or only the large one.
    assert_eq!(ended(&mut slow(&[8, 8, 8, 8], 32, 4096), 16), (2, true));
    assert_eq!(ended(&mut slow(&[4, 4, 16, 8], 32, 4096), 16), (1, true));
}

/// A direct read excludes another one, so only the end of that one helps, and not
/// that of a larger grant.
#[test]
fn a_direct_read_ends_only_the_other_one() {
    let mut leases = node(4096, 1);
    leases.policy = Policy::Prefer;
    let nixl = |offer: &mut Offer| {
        offer.version = VERSION_NIXL;
        offer.profile = Some(Profile::Host);
    };
    leases.set_free_rows(2);
    ticket(ask_with(&mut leases, 1, &first(1), |o| {
        o.payload_bytes = 100
    }));
    ticket(ask_with(&mut leases, 2, "127.0.0.1:1", nixl));
    for _ in 0..=PACE_GRACE_SWEEPS + 1 {
        sweep(&mut leases, |_| 0);
    }
    assert!(ask_with(&mut leases, 3, "[::1]:1", nixl).is_none());
    let (ended, _) = replaced(&mut leases, "[::1]:1");
    assert_eq!(ended, [("127.0.0.1:1".to_owned(), Control::Reject(2))]);
}

/// What arrives in the first second counts, and what came before the grant does
/// not.
#[test]
fn the_pace_starts_at_the_grant() {
    const PAYLOAD: u64 = 64 * 1024 * 58;
    // `early` bytes arrive between the grant and the first sweep.
    let is_slow = |early: u64| {
        let mut leases = node(4096, 1);
        ticket(ask_with(&mut leases, 1, &first(1), |offer| {
            offer.payload_bytes = PAYLOAD;
        }));
        leases.note_start(|_| bytes(1 << 30));
        for _ in 0..PACE_GRACE_SWEEPS + 1 {
            sweep(&mut leases, |_| (1 << 30) + early);
        }
        !leases.slow().is_empty()
    };
    assert!(!is_slow(64 * 1024));
    assert!(is_slow(64 * 1024 - 1));
}

/// Time does not count while the payload waits for the role loop. Other frames
/// that wait do not have that effect.
#[test]
fn a_payload_that_waits_for_the_loop_is_not_slow() {
    const PAYLOAD: u64 = 1 << 20;
    let is_slow_after = |sweeps: u32, arrived: u64, payload: u64| {
        let mut leases = node(4096, 1);
        ticket(ask_with(&mut leases, 1, &first(1), |offer| {
            offer.payload_bytes = PAYLOAD;
        }));
        leases.note_start(|_| bytes(0));
        for _ in 0..sweeps {
            leases.sweep(Instant::now(), |_| Received {
                bytes: arrived,
                waiting: true,
                payload,
            });
        }
        !leases.slow().is_empty()
    };
    let is_slow = |arrived, payload| is_slow_after(40, arrived, payload);
    assert!(!is_slow(PAYLOAD, PAYLOAD));
    // The rest of a payload in parts can be small.
    assert!(!is_slow(PAYLOAD, 1));
    // Control messages, and tensors that are not the payload.
    assert!(is_slow(PAYLOAD / 2, 0));
    assert!(is_slow(PAYLOAD / 2, 1000));
    // It could be any frame, so that does not last.
    assert!(is_slow_after(60, PAYLOAD, PAYLOAD));
}

/// The operator of the decode node sees who meets a limit.
#[test]
fn refusals_by_a_limit_are_logged() {
    // The lines beyond the budget of the process are at debug.
    let (log, guard) = Log::collect();
    let mut leases = node(4, 8);
    for id in 1..=4 {
        ask(&mut leases, id, &first(id));
        let mut key = 10u64.to_le_bytes().to_vec();
        key.extend_from_slice(&(100 + id).to_le_bytes());
        let _ = leases.cancel_router(&first(id), &key);
    }
    drop(guard);
    let log = log.text();
    for text in ["native handoff refused", "router cancellation ignored"] {
        let lines: Vec<_> = log.lines().filter(|l| l.contains(text)).collect();
        assert!(
            matches!(lines.as_slice(), [l] if l.contains("10.0.0.1:4")),
            "{log}"
        );
    }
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
