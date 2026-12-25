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

//! Decode-side admission for native TCP. The coordinator supplies the peer
//! reported by the transport, not a peer name read from a control frame.
use super::handoff_parts::{
    Assembly, OffLoop, Outgoing, PART_BYTES, Payload, frame_payload, part_payload,
};
use super::nixl::{self, Policy, Profile};
use super::serving_protocol::{
    DecodeMetaFrame, PrefillRequestFrame, RequestHead, RequestKey, ResultFrame, ResultPhase,
    RouterEpoch, cancelled_request, warn_undecodable_request,
};
use super::source::{self, Pace, Source, SourceLimit};
use crate::distributed::handshake_warn::{HandshakeWarnClass, handshake_warn_allowed};
use crate::distributed::kv_cache_serde::CacheIngestLimits;
use crate::distributed::peer_identity::same_address;
use crate::distributed::pending_handshakes::source_share;
use crate::distributed::tcp_transport::TcpTransportConfig;
use crate::distributed::transport::{Received, Transport, TransportMessage};
use anyhow::{Context, ensure};
use bytes::Bytes;
use mlxcel_core::sampling_row_step::AcceptedFeedback;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

#[derive(Serialize, Deserialize, Debug, Clone, Copy, Hash, Eq, PartialEq)]
pub(super) struct Request {
    pub router_epoch: RouterEpoch,
    pub id: u64,
    pub tenant: [u8; 32],
}

#[derive(Serialize, Deserialize, Debug, Clone, Eq, PartialEq)]
pub(super) struct Offer {
    pub request: Request,
    pub attempt: u128,
    pub receiver_epoch: u128,
    pub version: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<Profile>,
    pub model_layout: [u8; 32],
    pub prompt_tokens: u32,
    pub payload_bytes: u64,
    pub payload_digest: [u8; 32],
    pub metadata_digest: [u8; 32],
    pub expires_ms: u64,
    /// The sender understands [`Control::NoSlot`]. An older node omits the field
    /// and ignores it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub explain: bool,
    /// The sender understands [`Control::Limited`] (#4386). An older node omits
    /// the field and ignores it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub limits: bool,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, Eq, PartialEq)]
pub(super) enum Phase {
    Reserved,
    Imported,
    Active,
    Released,
    Cancelled,
}

struct Entry {
    offer: Offer,
    peer: String,
    source: Source,
    /// When it was given: see [`Reservations::events`].
    number: u64,
    pace: Pace,
    until: Instant,
    phase: Phase,
    ticket: Ticket,
    metadata: Bytes,
    /// The parts received so far. Only a reserved grant holds any.
    assembly: Option<Box<Assembly>>,
    /// Sweeps since the grant, or since anything arrived from its peer.
    idle: u32,
    /// The bytes of [`Transport::received_from`] at the last sweep, or at the
    /// grant. `None` until [`Reservations::note_start`].
    received: Option<u64>,
    /// Its peer got a later grant. What the peer sends now is not for this one.
    outdated: bool,
    /// The whole payload is here and [`Reservations::begin_import`] handed it
    /// out. The grant stays reserved, and keeps its row, until the import ends.
    importing: bool,
    /// It ended without an import, which [`Reservations::expire`] has not
    /// recorded yet.
    failed: bool,
}

impl Entry {
    /// Every phase after `Reserved` frees the parts. A terminal entry stays as
    /// a replay fence only.
    fn enter(&mut self, phase: Phase) {
        self.failed |= self.phase == Phase::Reserved && phase == Phase::Cancelled;
        self.phase = phase;
        self.assembly = None;
        self.importing = false;
    }
}

/// How an offer moves its payload. Older nodes refuse `PARTS`.
const VERSION_FRAME: u16 = 1;
const VERSION_NIXL: u16 = 2;
pub(super) const VERSION_PARTS: u16 = 3;

/// What a part leads to: the acknowledgement that asks for the next one, or the
/// whole payload.
pub(super) enum Progress {
    More(Control),
    Complete(Payload),
}

/// A valid reservation that found every decode row, or the budget it needs,
/// taken. It holds none itself.
struct Waiting {
    peer: String,
    source: Source,
    offer: Offer,
    metadata: String,
    until: Instant,
    /// When it came: see [`Reservations::events`].
    arrived: u64,
    /// Sweeps since it arrived.
    sweeps: u32,
}

/// What the grants in progress leave for the next one.
#[derive(Clone)]
struct Room {
    /// Decode rows. Negative if fewer are free than the grants hold.
    rows: i64,
    transfers: usize,
    bytes: u64,
    /// Entries of the table. An ended grant keeps its own.
    records: usize,
    /// Direct reads in progress. Each excludes any other.
    reads: usize,
}

impl Room {
    /// Whether the budget has room for `offer`. A decode row is not part of it.
    fn has_budget(&self, offer: &Offer) -> bool {
        self.records > 0
            && self.transfers > 0
            && offer.payload_bytes <= self.bytes
            && (offer.profile.is_none() || self.reads == 0)
    }

    fn fits(&self, offer: &Offer) -> bool {
        self.rows > 0 && self.has_budget(offer)
    }

    fn take(&mut self, offer: &Offer) {
        self.rows -= 1;
        self.transfers -= 1;
        self.bytes -= offer.payload_bytes;
        self.reads += usize::from(offer.profile.is_some());
    }

    fn give_back(&mut self, offer: &Offer) {
        self.rows += 1;
        self.transfers += 1;
        self.bytes += offer.payload_bytes;
        self.reads -= usize::from(offer.profile.is_some());
    }
}

/// How many one-second sweeps a reservation waits for a decode row. Without the
/// wait, a request would be lost that used to succeed because a row freed up
/// during its transfer. If the transfer takes no longer than this, such a row
/// frees up within the wait, and the transfer still ends inside the sender's
/// 55 s. The bound also limits how long a full decode node holds a prefill node,
/// which serves one request at a time.
const MAX_ROW_WAIT_SWEEPS: u32 = 20;
/// Waiting reservations. A prefill node has at most one: see
/// [`Reservations::supersede`]. One source gets [`source_share`] of them.
const MAX_WAITING: usize = 64;

/// The payload of a grant, handed out to be verified, restored and then
/// reported to [`Reservations::imported`].
pub(super) struct Import {
    pub ticket: Ticket,
    pub header: Header<DecodeMetaFrame>,
    pub prompt: u32,
    pub data: Bytes,
    want: [u8; 32],
    /// The digest of `data`, if the parts were hashed as they arrived.
    digest: Option<blake3::Hash>,
}

impl Import {
    /// Compare the payload with its digest. This hashes a one-frame payload,
    /// which takes long enough to belong off the role loop.
    pub fn verify(&self) -> anyhow::Result<()> {
        let digest = self.digest.unwrap_or_else(|| blake3::hash(&self.data));
        ensure!(digest.as_bytes() == &self.want, "mismatched handoff");
        Ok(())
    }
}

/// What [`Reservations::check`] made of an offer.
#[derive(PartialEq)]
enum Admission {
    /// It can be granted until this instant.
    New(Instant),
    /// The same, once other handoffs have ended.
    Busy(Instant),
    /// It has a grant already, whose status this is.
    Known(Control),
}

/// What to do with a payload that arrived whole.
pub(super) enum Arrival {
    Import(Box<Import>),
    /// A repeat of an imported payload, with the answer it gets.
    Duplicate(Control),
    /// A repeat of a payload whose import is still running. The import answers.
    Running,
}

/// A grant whose peer sends nothing for this many one-second sweeps is
/// cancelled, so that a dead sender does not hold its slot and its budget until
/// the ticket expires (#4374). The transport counts the bytes of a frame that is
/// still arriving, so the size of the payload and the speed of the link do not
/// matter. A NIXL sender is silent from its [`Control::Read`] on: neither the
/// read nor a running import counts as idle.
const MAX_IDLE_SWEEPS: u32 = 20;

type Completion = (String, Ticket, anyhow::Result<Bytes>);

struct PendingRead {
    ticket: Ticket,
    size: u64,
    task: futures::future::BoxFuture<'static, Completion>,
}

pub(super) struct Reservations {
    policy: Policy,
    pending: Option<PendingRead>,
    /// The payload being hashed and parsed, with its size. The task cannot be
    /// interrupted, so this outlives the grant.
    parsing: Option<(Ticket, u64)>,
    epoch: u128,
    model_layout: [u8; 32],
    max_entries: usize,
    max_transfers: usize,
    byte_limit: u64,
    /// Largest payload in one frame, and largest payload in parts.
    payload_limit: u64,
    parts_limit: u64,
    /// Largest single part.
    part_limit: usize,
    /// The peer and attempt of each grant that ended here with nobody told.
    refused: Vec<(String, u128)>,
    /// Decode rows without an active sequence. Grants not yet imported hold
    /// some of them.
    free_rows: usize,
    /// Reservations waiting for a row or for budget, in arrival order.
    waiting: VecDeque<Waiting>,
    /// Counts grants, their failures and waiting reservations, to tell which
    /// came first.
    events: u64,
    /// When a grant of each source last ended without an import, as far as a
    /// reservation still waits since before that.
    failures: HashMap<Source, u64>,
    /// The grants since the last [`Self::note_start`].
    started: Vec<Request>,
    /// At most [`source_share`] of `max_entries` belong to one source.
    entries: HashMap<Request, Entry>,
    /// Until when each is refused, and the source of the cancellation, which
    /// gets at most [`source_share`] of `max_entries`.
    cancelled: HashMap<Request, (Instant, Source)>,
    clock: Option<(Instant, u64)>,
}

impl Reservations {
    pub fn new(
        epoch: u128,
        model_layout: [u8; 32],
        max_entries: usize,
        max_transfers: usize,
        byte_limit: u64,
    ) -> Self {
        Self {
            policy: Policy::Tcp,
            pending: None,
            parsing: None,
            epoch,
            model_layout,
            max_entries,
            max_transfers,
            byte_limit,
            payload_limit: byte_limit,
            parts_limit: byte_limit,
            part_limit: PART_BYTES,
            refused: Vec::new(),
            free_rows: usize::MAX,
            waiting: VecDeque::new(),
            events: 0,
            failures: HashMap::new(),
            started: Vec::new(),
            entries: HashMap::new(),
            cancelled: HashMap::new(),
            clock: None,
        }
    }

    // Keep terminal records through ticket expiry. Never evict an unexpired
    // replay fence to make room for a new request. A grant whose KV never came
    // is owed a rejection: see `take_refused`.
    pub fn expire(&mut self, now: Instant) {
        self.cancelled.retain(|_, (until, _)| now < *until);
        let refused = &mut self.refused;
        self.entries.retain(|_, e| {
            let live = e.phase == Phase::Active || now < e.until;
            if std::mem::take(&mut e.failed) || (!live && e.phase == Phase::Reserved) {
                self.events += 1;
                self.failures.insert(e.source.clone(), self.events);
            }
            if !live && e.phase == Phase::Reserved {
                refused.push((e.peer.clone(), e.offer.attempt));
            }
            live
        });
        self.waiting.retain(|w| {
            let live = now < w.until;
            if !live {
                refused.push((w.peer.clone(), w.offer.attempt));
            }
            live
        });
    }

    /// The role loop's one-second housekeeping: expire grants, cancel those
    /// whose sender went silent, and count the wait for a row. `received` is
    /// [`Transport::received_from`].
    pub fn sweep(&mut self, now: Instant, received: impl Fn(&str) -> Received) {
        self.expire(now);
        self.note_start(&received);
        let reading = self.pending.as_ref().map(|read| read.ticket);
        for e in self.entries.values_mut() {
            if e.phase != Phase::Reserved || e.importing || Some(e.ticket) == reading {
                continue;
            }
            let Received {
                bytes,
                waiting,
                payload,
            } = received(&e.peer);
            let before = e.received.replace(bytes).unwrap_or(bytes);
            // The count falls to 0 when the peer's connections close.
            let arriving = bytes != before && bytes != 0;
            let new = bytes.checked_sub(before).unwrap_or(bytes);
            let (new, queued) = if e.outdated { (0, 0) } else { (new, payload) };
            e.pace.sweep(new, queued, e.offer.payload_bytes);
            // A frame that waits for the role loop may be the payload.
            if (arriving || waiting) && !e.outdated {
                e.idle = 0;
            }
            e.idle += 1;
            if e.idle > MAX_IDLE_SWEEPS {
                tracing::warn!(
                    request_id = e.offer.request.id,
                    peer = %e.peer,
                    "native handoff given up: nothing arrived for about {MAX_IDLE_SWEEPS} s"
                );
                e.enter(Phase::Cancelled);
                self.refused.push((e.peer.clone(), e.offer.attempt));
            }
        }
        for w in &mut self.waiting {
            w.sweeps += 1;
        }
    }

    /// Note what had arrived from the peers of the new grants before they got
    /// them, so that all that follows counts for their pace. The role loop calls
    /// this before it sends a grant.
    pub fn note_start(&mut self, received: impl Fn(&str) -> Received) {
        for request in self.started.drain(..) {
            if let Some(e) = self.entries.get_mut(&request) {
                e.received.get_or_insert_with(|| received(&e.peer).bytes);
            }
        }
    }

    /// The rejections owed since the last call. The prefill node serves one
    /// request at a time and would otherwise wait out its own deadline.
    pub fn take_refused(&mut self) -> Vec<(String, u128)> {
        std::mem::take(&mut self.refused)
    }

    /// The decode rows that a new grant may take: those neither an active
    /// sequence nor an earlier grant holds.
    fn spare_rows(&self) -> usize {
        let granted = self.entries.values();
        let granted = granted.filter(|e| e.phase == Phase::Reserved).count();
        self.free_rows.saturating_sub(granted)
    }

    /// Tell how many decode rows have no active sequence. The role loop calls
    /// this before each frame and before [`Self::serve_waiting`].
    pub fn set_free_rows(&mut self, rows: usize) {
        self.free_rows = rows;
    }

    fn room(&self) -> Room {
        let rows = i64::try_from(self.free_rows).unwrap_or(i64::MAX);
        let mut room = Room {
            rows,
            transfers: self.max_transfers,
            bytes: self.byte_limit,
            records: self.max_entries.saturating_sub(self.entries.len()),
            reads: 0,
        };
        let mut charge = |size: u64| {
            room.transfers = room.transfers.saturating_sub(1);
            room.bytes = room.bytes.saturating_sub(size);
        };
        // Charge the read itself, even when cancellation or expiry removes
        // its reservation from the active set. Do not count a live grant twice.
        let reading = self.pending.as_ref().map(|read| {
            charge(read.size);
            read.ticket
        });
        let parsing = self.parsing.map(|(ticket, size)| {
            charge(size);
            ticket
        });
        let mut reads = usize::from(reading.is_some());
        for e in self.entries.values() {
            if !matches!(e.phase, Phase::Reserved | Phase::Imported) {
                continue;
            }
            room.rows -= i64::from(e.phase == Phase::Reserved);
            if Some(e.ticket) == reading {
                continue;
            }
            reads += usize::from(e.offer.profile.is_some());
            if Some(e.ticket) != parsing {
                room.transfers = room.transfers.saturating_sub(1);
                room.bytes = room.bytes.saturating_sub(e.offer.payload_bytes);
            }
        }
        room.reads = reads;
        room
    }

    /// The grants whose KV cannot arrive in time at the pace it has, the largest
    /// first. Without an end to them, a peer could reserve every row and keep the
    /// grants with a few bytes now and then (#4386).
    fn slow(&self) -> Vec<Request> {
        let reading = self.pending.as_ref().map(|read| read.ticket);
        let slow = self.entries.values().filter(|e| {
            e.phase == Phase::Reserved
                && !e.importing
                && Some(e.ticket) != reading
                && e.pace.is_too_slow(e.offer.payload_bytes)
        });
        let mut slow: Vec<_> = slow.collect();
        slow.sort_unstable_by_key(|e| (Reverse(e.offer.payload_bytes), e.number));
        slow.into_iter().map(|e| e.offer.request).collect()
    }

    /// Which of the `slow` grants have to end so that `next` fits: none if it
    /// fits anyway. `None` if it would not fit even then. Nobody loses a grant to
    /// a node of its own source, or for nothing.
    fn to_end(&self, next: &Waiting, room: &Room, slow: &[Request]) -> Option<Vec<Request>> {
        let mut room = room.clone();
        let mut ended = Vec::new();
        let grants = slow.iter().filter_map(|request| self.entries.get(request));
        for e in grants.filter(|e| e.phase == Phase::Reserved && e.source != next.source) {
            if room.fits(&next.offer) {
                break;
            }
            room.give_back(&e.offer);
            ended.push(e);
        }
        if !room.fits(&next.offer) {
            return None;
        }
        // Only the end of another direct read helps a direct read, for example.
        ended.retain(|e| {
            room.take(&e.offer);
            let needed = !room.fits(&next.offer);
            if needed {
                room.give_back(&e.offer);
            }
            needed
        });
        Some(ended.into_iter().map(|e| e.offer.request).collect())
    }

    /// Answer the waiting reservations that can be answered now: with a grant, or
    /// with a refusal once the wait is over. The source whose last grant is the
    /// oldest comes first, and within one source the order of arrival counts. So
    /// the sources take turns, however many nodes each has and whenever they
    /// ask.
    ///
    /// One that does not fit yet keeps its place and lets the others pass, except
    /// those of a source that lost a grant without an import in the meantime. A
    /// host could otherwise renew one grant after the other, and what each gives
    /// back would never add up to what the earlier reservation needs. An honest
    /// source waits no longer than the earlier one does, and is refused if its own
    /// wait ends first.
    ///
    /// `wall` is `None` while the wall clock cannot be read. Nothing is granted
    /// then, and the waits still end.
    pub fn serve_waiting(&mut self, wall: Option<u64>, now: Instant) -> Vec<(String, Control)> {
        // `check` expires too, which must not move the queue below.
        self.expire(now);
        let mut answers = Vec::new();
        let Some(oldest) = self.waiting.front().map(|w| w.arrived) else {
            self.failures.clear();
            return answers;
        };
        self.failures.retain(|_, failed| *failed > oldest);
        let is_over = |w: &Waiting| w.sweeps > MAX_ROW_WAIT_SWEEPS;
        let mut room = self.room();
        let slow = wall.map(|_| self.slow()).unwrap_or_default();
        let grantable = wall.is_some()
            && (!slow.is_empty() || self.waiting.iter().any(|w| room.fits(&w.offer)));
        if !grantable && !self.waiting.iter().any(is_over) {
            return answers;
        }
        let sources = self.waiting.iter().map(|w| (w.source.clone(), None));
        let mut last: HashMap<Source, Option<u64>> = sources.collect();
        for e in self.entries.values() {
            if let Some(last) = last.get_mut(&e.source) {
                *last = (*last).max(Some(e.number));
            }
        }
        let mut queue: Vec<_> = std::mem::take(&mut self.waiting)
            .into_iter()
            .enumerate()
            .collect();
        let mut kept: Vec<(usize, Waiting)> = Vec::new();
        while let Some(i) = (0..queue.len()).min_by_key(|&i| last[&queue[i].1.source]) {
            let (place, next) = queue.remove(i);
            let failed = self.failures.get(&next.source);
            let must_wait = failed.is_some_and(|failed| {
                let mut earlier = kept.iter().map(|(_, w)| w);
                earlier.any(|w| w.source != next.source && w.arrived < *failed)
            });
            // This holds at the end of the wait too, or a host could queue its
            // renewals in advance.
            let ended = wall
                .filter(|_| !must_wait)
                .and_then(|_| self.to_end(&next, &room, &slow));
            if ended.is_none() && !is_over(&next) {
                kept.push((place, next));
                continue;
            }
            let checked = match wall {
                Some(wall) => self.check(&next.peer, &next.offer, wall, now),
                None => Err("no wall clock"),
            };
            let answer = match (checked, ended) {
                (Ok(Admission::New(until) | Admission::Busy(until)), Some(ended)) => {
                    for e in ended {
                        answers.extend(self.end_slow(e, &mut room));
                    }
                    room.take(&next.offer);
                    room.records -= 1;
                    let answer = self.insert(&next.peer, next.offer, next.metadata.into(), until);
                    last.insert(next.source, Some(self.events));
                    answer
                }
                (Ok(Admission::Known(status)), _) => status,
                (Err(SOURCE_FULL), _) => self.too_many_grants(&next.peer, &next.offer),
                (_, None) if room.rows <= 0 => no_slot(&next.offer, MAX_ROW_WAIT_SWEEPS),
                (Ok(_), None) => {
                    let limit = SourceLimit::Room(MAX_ROW_WAIT_SWEEPS);
                    limited(&next.peer, &next.offer, limit)
                }
                _ => Control::Reject(next.offer.attempt),
            };
            answers.push((next.peer, answer));
        }
        kept.sort_unstable_by_key(|(place, _)| *place);
        self.waiting = kept.into_iter().map(|(_, waiting)| waiting).collect();
        answers
    }

    /// End a grant of [`Self::slow`], and return the answer for its peer.
    fn end_slow(&mut self, request: Request, room: &mut Room) -> Option<(String, Control)> {
        let e = self.entries.get_mut(&request)?;
        e.enter(Phase::Cancelled);
        room.give_back(&e.offer);
        let pace = SourceLimit::Pace(source::pace(e.offer.payload_bytes));
        Some((e.peer.clone(), limited(&e.peer, &e.offer, pace)))
    }

    /// Give up what `peer` still holds or waits for. A prefill node serves one
    /// request at a time, so its new reservation proves that it has ended the
    /// earlier one, even if its cancellation never came or it has restarted.
    fn supersede(&mut self, peer: &str) {
        let refused = &mut self.refused;
        self.waiting.retain(|w| {
            let other = w.peer != peer;
            if !other {
                refused.push((w.peer.clone(), w.offer.attempt));
            }
            other
        });
        for e in self.entries.values_mut() {
            if e.peer == peer && e.phase == Phase::Reserved {
                e.enter(Phase::Cancelled);
                refused.push((e.peer.clone(), e.offer.attempt));
            }
        }
    }

    /// Record that the payload of `import` is being hashed and parsed, which
    /// keeps its bytes charged until [`Self::parsed`].
    pub fn parsing(&mut self, import: &Import) {
        self.parsing = Some((import.ticket, import.data.len() as u64));
    }

    pub fn parsed(&mut self) {
        self.parsing = None;
    }

    #[cfg(test)]
    fn reserve(
        &mut self,
        peer: &str,
        offer: Offer,
        wall_ms: u64,
        now: Instant,
    ) -> Result<Phase, &'static str> {
        let answer = match self.check(peer, &offer, wall_ms, now)? {
            Admission::Known(status) => status,
            Admission::New(until) => self.insert(peer, offer, Bytes::new(), until),
            Admission::Busy(_) => return Err("handoff capacity exceeded"),
        };
        let Control::Status(_, phase) = answer else {
            unreachable!()
        };
        Ok(phase)
    }

    /// Check `offer` against the capabilities, the fences and the budget. A
    /// free decode row is not part of it.
    fn check(
        &mut self,
        peer: &str,
        offer: &Offer,
        wall_ms: u64,
        now: Instant,
    ) -> Result<Admission, &'static str> {
        self.expire(now);
        // A wall-clock correction must not resurrect an expired ticket.
        let floor = self.clock.map_or(wall_ms, |(start, base)| {
            base.saturating_add(now.saturating_duration_since(start).as_millis() as u64)
        });
        if self.clock.is_none() || wall_ms > floor {
            self.clock = Some((now, wall_ms));
        }
        let ttl = offer.expires_ms.saturating_sub(wall_ms.max(floor));
        let limit = match (offer.version, offer.profile) {
            (VERSION_FRAME, None) if self.policy != Policy::Required => self.payload_limit,
            (VERSION_PARTS, None) if self.policy != Policy::Required => self.parts_limit,
            (VERSION_NIXL, Some(Profile::Host))
                if self.policy.accepts(peer, offer.payload_bytes) =>
            {
                self.payload_limit
            }
            _ => 0,
        };
        if !(1..=60_000).contains(&ttl)
            || offer.receiver_epoch != self.epoch
            || offer.model_layout != self.model_layout
            || peer.is_empty()
            || offer.attempt == 0
            || offer.prompt_tokens == 0
            || offer.payload_bytes == 0
            || offer.payload_bytes > limit.min(self.byte_limit)
        {
            return Err("expired or incompatible handoff");
        }
        if self.cancelled.contains_key(&offer.request) {
            return Err("router cancelled request");
        }
        if let Some(e) = self.entries.get(&offer.request) {
            return if e.peer == peer && e.offer == *offer {
                Ok(Admission::Known(Control::Status(e.ticket, e.phase)))
            } else {
                Err("request already owned")
            };
        }
        // A terminal grant stays until its ticket expires, so a source could
        // fill the table with grants that it cancels. Refuse it before that,
        // since evicting a record would let its ticket be replayed.
        let source = Source::of(peer);
        let held = self.entries.values().filter(|e| e.source == source);
        if held.count() >= source_share(self.max_entries) {
            return Err(SOURCE_FULL);
        }
        let until = now + Duration::from_millis(ttl);
        if self.room().has_budget(offer) {
            Ok(Admission::New(until))
        } else {
            Ok(Admission::Busy(until))
        }
    }

    fn too_many_grants(&self, peer: &str, offer: &Offer) -> Control {
        let limit = SourceLimit::Grants(source_share(self.max_entries) as u32);
        limited(peer, offer, limit)
    }

    /// Grant `offer` until `until`, and return the answer that says so.
    fn insert(&mut self, peer: &str, offer: Offer, metadata: Bytes, until: Instant) -> Control {
        self.events += 1;
        self.started.push(offer.request);
        let ticket = Ticket {
            epoch: self.epoch,
            nonce: uuid::Uuid::new_v4().as_u128(),
            attempt: offer.attempt,
            request: offer.request,
        };
        tracing::debug!(
            request_id = offer.request.id,
            peer,
            size = offer.payload_bytes,
            "native handoff granted"
        );
        for e in self.entries.values_mut().filter(|e| e.peer == peer) {
            e.outdated = true;
        }
        self.entries.insert(
            offer.request,
            Entry {
                ticket,
                metadata,
                peer: peer.to_owned(),
                source: Source::of(peer),
                number: self.events,
                pace: Pace::default(),
                offer,
                until,
                phase: Phase::Reserved,
                assembly: None,
                idle: 0,
                received: None,
                outdated: false,
                importing: false,
                failed: false,
            },
        );
        Control::Status(ticket, Phase::Reserved)
    }

    // true means the caller owns the transition. A repeated import ACK
    // cannot activate a second scheduler row.
    fn advance(
        &mut self,
        peer: &str,
        offer: &Offer,
        next: Phase,
        now: Instant,
    ) -> Result<bool, &'static str> {
        let e = self
            .entries
            .get_mut(&offer.request)
            .ok_or("unknown handoff")?;
        if e.peer != peer || e.offer != *offer || (now >= e.until && e.phase != Phase::Active) {
            return Err("handoff owner or deadline mismatch");
        }
        use Phase::*;
        match (e.phase, next) {
            (Reserved, Imported | Cancelled)
            | (Imported, Active | Cancelled)
            | (Active, Released | Cancelled) => {
                e.enter(next);
                Ok(true)
            }
            (Released | Active, Imported) => Ok(false),
            (a, b) if a == b => Ok(false),
            _ => Err("invalid handoff transition"),
        }
    }
}

/// The source of the peer has as many grants as one may have, for now.
const SOURCE_FULL: &str = "too many handoffs from one address";

/// The refusal of the `offer` of `peer` by `limit`, in terms its sender knows.
fn limited(peer: &str, offer: &Offer, limit: SourceLimit) -> Control {
    let id = offer.request.id;
    if handshake_warn_allowed(HandshakeWarnClass::SourceLimit) {
        tracing::warn!(request_id = id, peer, "native handoff refused: {limit}");
    } else {
        tracing::debug!(request_id = id, peer, "native handoff refused: {limit}");
    }
    match limit {
        _ if offer.limits => Control::Limited(offer.attempt, limit),
        SourceLimit::Waiting(_) => no_slot(offer, 0),
        SourceLimit::Grants(_) | SourceLimit::Pace(_) | SourceLimit::Room(_) => {
            Control::Reject(offer.attempt)
        }
    }
}

/// The refusal of `offer` after `waited` seconds without a free decode row.
fn no_slot(offer: &Offer, waited: u32) -> Control {
    if offer.explain {
        Control::NoSlot(offer.attempt, waited)
    } else {
        Control::Reject(offer.attempt)
    }
}

pub(super) const OP: &str = "serve.native_handoff.v1";
pub(super) const OFFER_TTL_MS: u64 = 58_000;
const MAX_CONTROL: usize = 16 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Ticket {
    pub(super) epoch: u128,
    pub(super) nonce: u128,
    pub(super) attempt: u128,
    pub(super) request: Request,
}

// Externally tagged so serde_json can deserialize full-width u128 IDs.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub(super) enum Control {
    Probe(u128),
    BulkProbe(u128, Profile, u64, bool),
    BulkCapabilities(u128, u128, [u8; 32], u64, Profile),
    Read(Ticket, String),
    Capabilities(u128, u128, [u8; 32], u64),
    /// The answer to a probe that names a payload above one frame, from a node
    /// that assembles parts: its payload limit, and its limit per part. An older
    /// node answers `Capabilities`.
    PartsCapabilities(u128, u128, [u8; 32], u64, u64),
    Reserve(Offer, String),
    Reject(u128),
    /// A refused reservation: no decode row became free within this many
    /// seconds, or, with 0, too many others wait for one already. Only a sender
    /// that sets [`Offer::explain`] gets it.
    NoSlot(u128, u32),
    /// A reservation refused, or a grant ended, by a [`SourceLimit`]. Only a
    /// sender that sets [`Offer::limits`] gets it.
    Limited(u128, SourceLimit),
    Status(Ticket, Phase),
    /// A part arrived, and with it this many bytes of the payload.
    Received(Ticket, u64),
    Cancel(Ticket),
}

impl Control {
    pub fn encode(&self) -> anyhow::Result<TransportMessage> {
        let payload = serde_json::to_vec(self)?;
        ensure!(payload.len() <= MAX_CONTROL, "oversized handoff control");
        Ok(TransportMessage::Control {
            operation: OP.into(),
            payload: payload.into(),
        })
    }
    pub fn decode(frame: TransportMessage) -> anyhow::Result<Self> {
        let TransportMessage::Control { operation, payload } = frame else {
            anyhow::bail!("expected handoff control")
        };
        ensure!(
            operation == OP && payload.len() <= MAX_CONTROL,
            "invalid handoff control"
        );
        Ok(serde_json::from_slice(&payload)?)
    }
}

impl Ticket {
    // The frame header names the grant, not just the worker or request.
    // The actual serialized KV in data is unchanged.
    pub(super) fn tag(self) -> String {
        format!(
            "kv-cache-handoff/v1/{:032x}/{:032x}",
            self.epoch, self.nonce
        )
    }
    pub fn payload(self, data: Bytes) -> TransportMessage {
        TransportMessage::TensorData {
            tensor_id: self.tag(),
            shape: vec![data.len()],
            data,
        }
    }
}

impl Reservations {
    #[cfg(test)]
    pub fn prepare(
        &mut self,
        peer: &str,
        offer: Offer,
        wall_ms: u64,
        now: Instant,
    ) -> anyhow::Result<Control> {
        let key = offer.request;
        let phase = self
            .reserve(peer, offer, wall_ms, now)
            .map_err(anyhow::Error::msg)?;
        Ok(Control::Status(self.entries[&key].ticket, phase))
    }

    pub fn transition(
        &mut self,
        peer: &str,
        ticket: Ticket,
        phase: Phase,
        now: Instant,
    ) -> anyhow::Result<bool> {
        let e = self
            .entries
            .get(&ticket.request)
            .context("unknown request")?;
        ensure!(ticket == e.ticket, "wrong grant");
        let offer = e.offer.clone();
        self.advance(peer, &offer, phase, now)
            .map_err(anyhow::Error::msg)
    }

    /// Cancel every grant whose KV has not been imported, and every reservation
    /// still waiting for one, and return the peer and attempt of each rejection
    /// now owed (#4263). A payload that still arrives for one of them is
    /// rejected by [`Self::begin_import`].
    pub fn cancel_reserved(&mut self) -> Vec<(String, u128)> {
        let mut refused = self.take_refused();
        refused.extend(self.waiting.drain(..).map(|w| (w.peer, w.offer.attempt)));
        refused.extend(
            self.entries
                .values_mut()
                .filter(|e| e.phase == Phase::Reserved)
                .map(|e| {
                    e.enter(Phase::Cancelled);
                    (e.peer.clone(), e.offer.attempt)
                }),
        );
        refused
    }

    pub fn takes_parts(&self, t: Ticket) -> bool {
        self.entries
            .get(&t.request)
            .is_some_and(|e| e.ticket == t && e.offer.version == VERSION_PARTS)
    }

    /// Whether `ticket` is a grant that is not imported, cancelled or expired.
    pub fn is_reserved(&self, ticket: Ticket, now: Instant) -> bool {
        self.entries
            .get(&ticket.request)
            .is_some_and(|e| e.ticket == ticket && e.phase == Phase::Reserved && now < e.until)
    }

    /// Whether any grant still waits for its KV to be imported.
    pub fn has_reserved(&self) -> bool {
        let mut entries = self.entries.values();
        entries.any(|e| e.phase == Phase::Reserved)
    }

    /// Whether the payload of `ticket` arrived whole and is being imported.
    pub fn is_importing(&self, ticket: Ticket) -> bool {
        self.entries
            .get(&ticket.request)
            .is_some_and(|e| e.ticket == ticket && e.importing)
    }

    /// Take the next part of `ticket`'s payload, to [`Self::begin_import`] once it is
    /// whole. A part that is not the expected one, or is late, cancels the grant.
    /// One that arrives after the grant left `Reserved` changes nothing.
    pub fn receive_part(
        &mut self,
        peer: &str,
        ticket: Ticket,
        frame: &TransportMessage,
        now: Instant,
    ) -> anyhow::Result<Progress> {
        let TransportMessage::TensorData {
            tensor_id,
            shape,
            data,
        } = frame
        else {
            anyhow::bail!("expected a KV part")
        };
        let e = self
            .entries
            .get_mut(&ticket.request)
            .filter(|e| e.ticket == ticket && e.peer == peer)
            .context("unreserved payload")?;
        ensure!(e.phase == Phase::Reserved, "inactive ticket");
        if now >= e.until {
            // The caller answers this one, so the sweep must not.
            e.enter(Phase::Cancelled);
            anyhow::bail!("expired ticket");
        }
        e.idle = 0;
        let total = e.offer.payload_bytes;
        let assembly = e.assembly.get_or_insert_default();
        match assembly.append(shape, data, self.part_limit, total) {
            Ok(held) if held < total => Ok(Progress::More(Control::Received(ticket, held))),
            Ok(_) => {
                let assembly = e.assembly.take().context("missing parts")?;
                Ok(Progress::Complete(Payload::Parts {
                    tag: tensor_id.clone(),
                    whole: assembly.finish(),
                }))
            }
            Err(error) => {
                e.enter(Phase::Cancelled);
                Err(error)
            }
        }
    }

    /// Take the whole payload of a grant. The grant stays reserved while the
    /// caller verifies and restores the payload, which ends with
    /// [`Self::imported`] or with a cancelled grant. A second delivery never
    /// starts a second import.
    pub fn begin_import(
        &mut self,
        peer: &str,
        metadata: &[u8],
        payload: impl Into<Payload>,
        now: Instant,
    ) -> anyhow::Result<Arrival> {
        // `digest` is `None` for a frame, whose bytes are hashed later.
        let (tag, data, framed, digest) = match payload.into() {
            Payload::Frame(TransportMessage::TensorData {
                tensor_id,
                shape,
                data,
            }) => {
                let framed = shape == [data.len()];
                (tensor_id, data, framed, None)
            }
            Payload::Frame(_) => anyhow::bail!("expected KV payload"),
            Payload::Parts { tag, whole } => (tag, whole.bytes.into(), true, Some(whole.digest)),
        };
        // A payload that is refused below is freed off the role loop: `data` is
        // declared later than `spare`, so it goes first.
        let spare = OffLoop(data);
        let data = spare.0.clone();
        let nonce = self.parse_tag(&tag);
        let e = self
            .entries
            .values_mut()
            .find(|e| e.peer == peer && Some(e.ticket.nonce) == nonce)
            .context("unreserved payload")?;
        ensure!(e.phase != Phase::Cancelled, "inactive ticket");
        if now >= e.until {
            if e.phase == Phase::Reserved {
                // The caller answers this one, so the sweep must not.
                e.enter(Phase::Cancelled);
            }
            anyhow::bail!("expired ticket");
        }
        if e.importing {
            return Ok(Arrival::Running);
        }
        // Hash the exact frame, not a JSON round trip of sampling parameters.
        let header = (metadata.len() <= MAX_CONTROL
            && blake3::hash(metadata).as_bytes() == &e.offer.metadata_digest)
            .then(|| serde_json::from_slice::<Header<DecodeMetaFrame>>(metadata).ok())
            .flatten()
            .filter(|m| m.meta.request_id == e.offer.request.id);
        let sized = framed && data.len() as u64 == e.offer.payload_bytes;
        let import = header.filter(|_| sized).map(|header| Import {
            ticket: e.ticket,
            header,
            prompt: e.offer.prompt_tokens,
            data,
            want: e.offer.payload_digest,
            digest,
        });
        if e.phase != Phase::Reserved {
            // A frame is not hashed here, on the role loop: the answer tells the
            // state of the grant and uses none of these bytes.
            let same = import.is_some_and(|i| i.digest.is_none() || i.verify().is_ok());
            ensure!(same, "conflicting duplicate");
            return Ok(Arrival::Duplicate(Control::Status(e.ticket, e.phase)));
        }
        let Some(import) = import else {
            e.enter(Phase::Cancelled);
            anyhow::bail!("mismatched handoff");
        };
        e.importing = true;
        Ok(Arrival::Import(Box::new(import)))
    }

    /// Record that the import of `ticket` succeeded, and return its
    /// acknowledgement. The caller must drop the restored sequence if this
    /// fails, or if the acknowledgement cannot be delivered.
    pub fn imported(
        &mut self,
        peer: &str,
        ticket: Ticket,
        now: Instant,
    ) -> anyhow::Result<Control> {
        ensure!(
            self.transition(peer, ticket, Phase::Imported, now)?,
            "imported twice"
        );
        if let Some(Entry { offer, .. }) = self.entries.get(&ticket.request) {
            let provider = offer.profile.map_or("tcp", |_| "nixl-ucx-tcp-lo-dram");
            let digest = blake3::Hash::from_bytes(offer.payload_digest);
            tracing::debug!(provider, size = offer.payload_bytes, %digest, "native KV restored");
        }
        Ok(Control::Status(ticket, Phase::Imported))
    }

    /// The import in one call, for tests of the grant's side of it.
    #[cfg(test)]
    pub fn import<T>(
        &mut self,
        peer: &str,
        metadata: &[u8],
        payload: impl Into<Payload>,
        now: Instant,
        restore: impl FnOnce(Header<DecodeMetaFrame>, Bytes, u32) -> anyhow::Result<T>,
    ) -> anyhow::Result<(Control, Option<T>)> {
        let import = match self.begin_import(peer, metadata, payload, now)? {
            Arrival::Import(import) => import,
            Arrival::Duplicate(answer) => return Ok((answer, None)),
            Arrival::Running => anyhow::bail!("the import is running"),
        };
        let ticket = import.ticket;
        let restored = import
            .verify()
            .and_then(|()| restore(import.header, import.data, import.prompt));
        match restored {
            Ok(row) => Ok((self.imported(peer, ticket, now)?, Some(row))),
            Err(error) => {
                self.transition(peer, ticket, Phase::Cancelled, now)?;
                Err(error)
            }
        }
    }
}

/// Largest request a prefill node takes, in bytes of its JSON. The largest one a
/// router sends is about 31 MiB: its 2 MiB HTTP body holds at most 2 Mi tokens of up
/// to 7 bytes each, and a bias on every token of a 262,144 token vocabulary takes up
/// to 67 bytes each. A prompt of 128 Ki tokens without a bias is under 1 MiB.
const MAX_REQUEST: usize = 64 << 20;
/// Requests that wait while a handoff runs, and their bytes together: 4 MiB each if
/// all places are taken.
const MAX_QUEUED: usize = 64;
const MAX_QUEUED_BYTES: usize = 256 << 20;

#[derive(Debug, Clone, Copy)]
pub(super) struct InboxLimits {
    pub request: usize,
    pub total: usize,
}

impl Default for InboxLimits {
    fn default() -> Self {
        Self {
            request: MAX_REQUEST,
            total: MAX_QUEUED_BYTES,
        }
    }
}

impl InboxLimits {
    /// Why a request of `bytes` bytes is not taken, whether the node is idle or not.
    pub fn refuses(self, bytes: usize) -> Option<&'static str> {
        (bytes > self.request).then_some("the request is too large for the prefill node")
    }
}

/// The requests that reached a prefill node while a handoff ran.
#[derive(Default)]
pub(super) struct Inbox {
    frames: VecDeque<(String, TransportMessage)>,
    bytes: usize,
    limits: InboxLimits,
}

impl Inbox {
    pub fn new(limits: InboxLimits) -> Self {
        Self {
            limits,
            ..Self::default()
        }
    }

    /// Queue a request, or give it back with the reason of its refusal.
    fn push(
        &mut self,
        from: &str,
        frame: TransportMessage,
    ) -> Result<(), (TransportMessage, &'static str)> {
        let bytes = frame.payload_size();
        if let Some(why) = self.limits.refuses(bytes) {
            return Err((frame, why));
        }
        if self.frames.len() >= MAX_QUEUED || bytes > self.limits.total.saturating_sub(self.bytes) {
            return Err((frame, "prefill queue full"));
        }
        self.bytes += bytes;
        self.frames.push_back((from.to_owned(), frame));
        Ok(())
    }

    pub fn pop_front(&mut self) -> Option<(String, TransportMessage)> {
        let next = self.frames.pop_front()?;
        self.bytes -= next.1.payload_size();
        Some(next)
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.frames.len()
    }
}

#[cfg(test)]
impl FromIterator<(String, TransportMessage)> for Inbox {
    fn from_iter<T: IntoIterator<Item = (String, TransportMessage)>>(frames: T) -> Self {
        let frames = VecDeque::from_iter(frames);
        Self {
            bytes: frames.iter().map(|(_, frame)| frame.payload_size()).sum(),
            frames,
            ..Self::default()
        }
    }
}

/// End a request that this node does not take. The refusal goes to the peer that
/// asked, which may not read it.
///
/// Used by: the prefill role loop, and its requests while a handoff runs.
pub(super) async fn refuse_request(
    transport: &dyn Transport,
    from: &str,
    frame: TransportMessage,
    why: &str,
) {
    let TransportMessage::Control { payload, .. } = frame else {
        return;
    };
    let head = match RequestHead::decode(&payload) {
        Ok(head) => head,
        Err(e) => return warn_undecodable_request(&e),
    };
    drop(payload);
    let Some(head) = head.accepted_from(from) else {
        return;
    };
    let refusal = ResultFrame {
        router_epoch: head.key().router_epoch,
        request_id: head.key().request_id,
        phase: ResultPhase::FirstToken,
        start_sequence: 0,
        tokens: Vec::new(),
        token_ids: Vec::new(),
        done: true,
        error: Some(why.to_owned()),
        generated_tokens: None,
        prompt_cache_enabled: None,
    };
    if let Ok(refusal) = refusal.encode() {
        let sent = transport.send(&head.reply_to, refusal);
        let _ = tokio::time::timeout(Duration::from_millis(100), sent).await;
    }
}

pub(crate) struct Checkpoint<'a> {
    pub model: &'a std::path::Path,
    pub adapter: Option<&'a std::path::Path>,
    pub adapters: &'a [crate::lora::LoraAdapterSpec],
}

impl Checkpoint<'_> {
    fn digest(&self) -> anyhow::Result<blake3::Hash> {
        use crate::distributed::external_prefix::identity::ModelIdentity;
        let model = ModelIdentity::from_model_dir(
            self.model,
            "native-v1",
            None,
            self.adapter,
            "checkpoint",
        )?;
        let mut hash = blake3::Hasher::new();
        for field in [
            model.weights_revision,
            model.tokenizer_revision,
            model.adapter_revision,
        ] {
            hash.update(&(field.len() as u64).to_le_bytes());
            hash.update(&field);
        }
        // A generation_config sidecar can override the model's stop IDs.
        let eos = crate::read_eos_token_ids(self.model);
        hash.update(&(eos.len() as u64).to_le_bytes());
        for id in eos {
            hash.update(&id.to_le_bytes());
        }
        for spec in self.adapters.iter().filter(|spec| spec.apply) {
            hash.update(&ModelIdentity::adapter_digest(Some(&spec.path))?);
            hash.update(&spec.scale.to_le_bytes());
        }
        Ok(hash.finalize())
    }
}

pub(super) fn layout(
    checkpoint: Checkpoint<'_>,
    scheduler: &mut crate::server::batch::BatchScheduler,
) -> anyhow::Result<[u8; 32]> {
    let g = scheduler.ensure_handoff_geometry()?;
    let mut hash = blake3::Hasher::new();
    hash.update(
        format!(
            "native-v1/{}/{}/{}/{}/{}",
            g.num_layers, g.block_size, g.n_kv_heads, g.head_dim, g.dtype
        )
        .as_bytes(),
    );
    hash.update(checkpoint.digest()?.as_bytes());
    Ok(*hash.finalize().as_bytes())
}

pub(super) fn wall_ms() -> anyhow::Result<u64> {
    Ok(std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_millis()
        .try_into()?)
}

impl Request {
    /// The native router currently exposes one trust domain per listener.
    pub fn new(request: RequestKey, router: &str) -> Self {
        Self {
            router_epoch: request.router_epoch,
            id: request.request_id,
            tenant: *blake3::hash(router.as_bytes()).as_bytes(),
        }
    }

    pub fn of(meta: &DecodeMetaFrame) -> Self {
        Self::new(meta.key(), &meta.reply_to)
    }
}

async fn reply(
    transport: &dyn Transport,
    peer: &str,
    inbox: &mut Inbox,
    attempt: u128,
) -> anyhow::Result<Control> {
    loop {
        let (from, frame) = transport.recv().await?;
        if matches!(&frame,TransportMessage::Control{operation,..} if operation==PrefillRequestFrame::OPERATION)
        {
            if let Err((frame, why)) = inbox.push(&from, frame) {
                // This request is unrelated to the in-flight grant. Reject it
                // directly rather than aborting the transfer and losing both.
                refuse_request(transport, &from, frame, why).await;
            }
            continue;
        }
        // An unspecified IP is no pattern here: every member could answer.
        if !same_address(peer, &from) {
            continue;
        }
        // The decode node sends more than handoff controls: another member can
        // direct the results of its own handoff here (#4428). Every caller has a
        // deadline, which such frames do not move.
        if !matches!(&frame, TransportMessage::Control { operation, .. } if operation == OP) {
            continue;
        }
        match Control::decode(frame)? {
            Control::Reject(a) if a == attempt => anyhow::bail!("handoff refused"),
            Control::NoSlot(a, 0) if a == attempt => {
                anyhow::bail!("too many requests wait for a batch slot of the decode node")
            }
            Control::NoSlot(a, waited) if a == attempt => {
                anyhow::bail!("the decode node had no free batch slot within {waited} s")
            }
            Control::Limited(a, limit) if a == attempt => anyhow::bail!("{limit}"),
            c @ (Control::Capabilities(a, ..)
            | Control::BulkCapabilities(a, ..)
            | Control::PartsCapabilities(a, ..))
                if a == attempt =>
            {
                return Ok(c);
            }
            Control::Received(t, held) if t.attempt == attempt => {
                return Ok(Control::Received(t, held));
            }
            Control::Status(t, p) if t.attempt == attempt => return Ok(Control::Status(t, p)),
            _ => continue,
        }
    }
}

// Only the native ticket envelope carries feedback. The metadata digest binds
// it to the request without changing the public control frame or KV format.
#[derive(Serialize, Deserialize)]
pub(super) struct Header<T> {
    #[serde(flatten)]
    pub meta: T,
    pub feedback: Option<AcceptedFeedback>,
}

pub(super) struct Transfer<'a> {
    pub request: Request,
    pub layout: [u8; 32],
    pub prompt: u32,
    pub metadata: &'a DecodeMetaFrame,
    pub feedback: Option<AcceptedFeedback>,
    pub bytes: Bytes,
    /// This node's transport frame cap. A larger payload goes in parts.
    pub max_frame: usize,
}

/// The transport's error names the peer's address. The outermost message of a
/// failed handoff reaches the client, so it must not.
async fn deliver(
    transport: &dyn Transport,
    peer: &str,
    message: TransportMessage,
) -> anyhow::Result<()> {
    let sent = transport.send(peer, message).await;
    sent.context("the decode node could not be reached")
}

const PROBE_LIMIT: Duration = Duration::from_secs(10);
const TRANSFER_LIMIT: Duration = Duration::from_secs(55);

impl Transfer<'_> {
    pub async fn send(
        self,
        transport: &dyn Transport,
        peer: &str,
        inbox: &mut Inbox,
        policy: Policy,
    ) -> anyhow::Result<()> {
        let attempt = uuid::Uuid::new_v4().as_u128();
        let metadata = serde_json::to_string(&Header {
            meta: self.metadata,
            feedback: self.feedback,
        })?;
        let size = self.bytes.len() as u64;
        let bulk = policy.accepts(peer, size);
        ensure!(
            bulk || policy != Policy::Required,
            "NIXL requires a local peer and 1..=64 MiB"
        );
        let in_parts = size > frame_payload(self.max_frame) as u64;
        // `BulkProbe` names the size, and a node that cannot assemble parts
        // still answers it with its one-frame limit. A probe variant such a
        // node cannot decode would get no answer at all.
        let probe = if bulk || in_parts {
            Control::BulkProbe(attempt, Profile::Host, size, policy != Policy::Required)
        } else {
            Control::Probe(attempt)
        };
        let mut part = part_payload(self.max_frame);
        let (epoch, layout, max_payload, version) = tokio::time::timeout(PROBE_LIMIT, async {
            deliver(transport, peer, probe.encode()?).await?;
            match reply(transport, peer, inbox, attempt).await? {
                Control::Capabilities(_, epoch, layout, max) if policy != Policy::Required => {
                    Ok((epoch, layout, max, VERSION_FRAME))
                }
                Control::PartsCapabilities(_, epoch, layout, max, limit)
                    if policy != Policy::Required =>
                {
                    part = part.min(usize::try_from(limit).unwrap_or(usize::MAX));
                    ensure!(part > 0, "the decode node takes no KV parts");
                    Ok((epoch, layout, max, VERSION_PARTS))
                }
                Control::BulkCapabilities(_, epoch, layout, max, Profile::Host) if bulk => {
                    Ok((epoch, layout, max, VERSION_NIXL))
                }
                _ => anyhow::bail!("incompatible handoff capabilities"),
            }
        })
        .await
        .context("the decode node did not answer the handoff probe within 10 s")??;
        ensure!(layout == self.layout, "incompatible native model/layout");
        ensure!(
            size <= max_payload && (!in_parts || version != VERSION_FRAME),
            "the KV is {size} bytes, over the decode node's limit of {max_payload} bytes per handoff{}",
            if version == VERSION_FRAME {
                " (it takes a handoff in one frame only)"
            } else {
                ""
            }
        );
        let nixl = version == VERSION_NIXL;
        let offer = Offer {
            request: self.request,
            attempt,
            receiver_epoch: epoch,
            version,
            profile: nixl.then_some(Profile::Host),
            model_layout: layout,
            prompt_tokens: self.prompt,
            payload_bytes: size,
            payload_digest: *blake3::hash(&self.bytes).as_bytes(),
            metadata_digest: *blake3::hash(metadata.as_bytes()).as_bytes(),
            // Leave headroom for clock skew in either direction between
            // the sender timeout (55 s) and the receiver ceiling (60 s).
            expires_ms: wall_ms()? + OFFER_TTL_MS,
            explain: true,
            limits: true,
        };
        let deadline = tokio::time::Instant::now() + TRANSFER_LIMIT;
        let ticket = tokio::time::timeout_at(deadline, async {
            deliver(transport, peer, Control::Reserve(offer, metadata).encode()?).await?;
            let Control::Status(ticket, Phase::Reserved) =
                reply(transport, peer, inbox, attempt).await?
            else {
                anyhow::bail!("missing handoff grant")
            };
            ensure!(
                ticket.epoch == epoch && ticket.request == self.request,
                "unexpected grant"
            );
            Ok::<_, anyhow::Error>(ticket)
        })
        .await
        .context("the decode node did not answer the handoff reservation within 55 s")??;
        // Own the child outside the timed future, including during registration.
        let mut source = None;
        let mut outgoing = Outgoing::new(
            self.bytes.clone(),
            (version == VERSION_PARTS).then_some(part),
        );
        let mut acknowledged = 0;
        let result = tokio::time::timeout_at(deadline, async {
            if nixl {
                mlxcel_core::synchronize_default();
                let helper = source.insert(nixl::Source::new(size)?);
                let descriptor = helper.register(&self.bytes).await?;
                deliver(transport, peer, Control::Read(ticket, descriptor).encode()?).await?;
            } else if let Some(frame) = outgoing.next(ticket.tag()) {
                deliver(transport, peer, frame).await?;
            }
            loop {
                match reply(transport, peer, inbox, attempt).await? {
                    // Ignore only an exact repeat under the original deadline.
                    Control::Status(t, Phase::Reserved) if t == ticket => continue,
                    Control::Received(t, held) => {
                        ensure!(
                            t == ticket && held == outgoing.sent(),
                            "wrong part acknowledgement"
                        );
                        acknowledged = held;
                        let frame = outgoing
                            .next(ticket.tag())
                            .context("the decode node acknowledged the last part as partial")?;
                        deliver(transport, peer, frame).await?;
                    }
                    Control::Status(t, Phase::Imported) => {
                        ensure!(
                            t == ticket && (nixl || outgoing.is_sent()),
                            "wrong import acknowledgement"
                        );
                        return Ok::<_, anyhow::Error>(());
                    }
                    _ => anyhow::bail!("missing import acknowledgement"),
                }
            }
        })
        .await
        .with_context(|| {
            format!(
                "the KV transfer timed out after 55 s ({acknowledged} of {size} bytes acknowledged)"
            )
        })
        .and_then(|r| r);
        if result.is_err() {
            let _ = tokio::time::timeout(
                Duration::from_secs(1),
                transport.send(peer, Control::Cancel(ticket).encode()?),
            )
            .await;
        }
        if let Some(source) = source
            && let Err(error) = source.finish(result.is_ok()).await
        {
            tracing::warn!("NIXL source cleanup failed: {error}");
        }
        result
    }
}

#[derive(Clone, Copy)]
pub(super) struct Endpoint {
    pub layout: [u8; 32],
    pub max_frame: usize,
    /// The largest payload this node hands off or takes, in however many parts.
    pub ceiling: u64,
    pub policy: Policy,
}

impl Endpoint {
    pub fn new(layout: [u8; 32], bind: &TcpTransportConfig) -> anyhow::Result<Self> {
        Ok(Self {
            layout,
            max_frame: bind.max_frame_size,
            ceiling: CacheIngestLimits::default().max_frame_bytes as u64,
            policy: Policy::configured(bind)?,
        })
    }

    /// Refuse a prompt whose KV cannot be handed off, before it is computed.
    /// `kv` is a lower bound of the payload, so this never refuses one that
    /// fits; [`Transfer::send`] checks the exact size against the decode node.
    pub fn admit(&self, kv: u64, prompt_tokens: usize) -> anyhow::Result<()> {
        let limit = if self.policy == Policy::Required {
            self.ceiling.min(nixl::LIMIT)
        } else {
            self.ceiling
        };
        ensure!(
            kv <= limit,
            "the KV of a {prompt_tokens}-token prompt is at least {kv} bytes, over the limit of {limit} bytes per handoff"
        );
        Ok(())
    }
}

impl Reservations {
    pub fn live(endpoint: Endpoint) -> Self {
        // The budget covers every grant in flight. One payload may use all of
        // it, but no single frame may exceed the transport's cap.
        let mut leases = Self::new(
            uuid::Uuid::new_v4().as_u128(),
            endpoint.layout,
            4096,
            64,
            endpoint.ceiling,
        );
        leases.policy = endpoint.policy;
        leases.parts_limit = endpoint.ceiling;
        leases.part_limit = part_payload(endpoint.max_frame);
        leases.payload_limit = endpoint
            .ceiling
            .min(frame_payload(endpoint.max_frame) as u64);
        leases
    }
    fn parse_tag(&self, tag: &str) -> Option<u128> {
        let tail = tag.strip_prefix("kv-cache-handoff/v1/")?;
        let (epoch, nonce) = tail.split_once('/')?;
        if epoch.len() != 32
            || nonce.len() != 32
            || u128::from_str_radix(epoch, 16).ok()? != self.epoch
        {
            return None;
        }
        u128::from_str_radix(nonce, 16).ok()
    }
    // Restoring the KV row can itself run past the deadline. Check again
    // before sending an import acknowledgement, while the row is reversible.
    pub fn import_deadline(&self, ticket: Ticket, now: Instant) -> Option<Instant> {
        let e = self.entries.get(&ticket.request)?;
        (e.ticket == ticket && e.phase == Phase::Imported && now < e.until).then_some(e.until)
    }

    pub fn metadata(&self, peer: &str, tag: &str) -> anyhow::Result<(Ticket, Bytes)> {
        let nonce = self.parse_tag(tag).context("invalid ticket tag")?;
        let e = self
            .entries
            .values()
            .find(|e| e.ticket.nonce == nonce && e.peer == peer)
            .context("unknown ticket")?;
        Ok((e.ticket, e.metadata.clone()))
    }
    // The router may disconnect before prefill has even requested a grant.
    // Match using its transport identity, not a return address in the frame.
    pub fn cancel_router(&mut self, peer: &str, payload: &[u8]) -> anyhow::Result<Option<Ticket>> {
        let key = Request::new(cancelled_request(payload)?, peer);
        let now = Instant::now();
        self.expire(now);
        if let Some(e) = self.entries.get_mut(&key) {
            if matches!(e.phase, Phase::Released | Phase::Cancelled) {
                return Ok(None);
            }
            // The prefill node may be waiting for the end of the import.
            if e.phase == Phase::Reserved {
                self.refused.push((e.peer.clone(), e.offer.attempt));
            }
            e.enter(Phase::Cancelled);
            return Ok(Some(e.ticket));
        }
        // The fence below also refuses a repeat of a waiting reservation.
        if let Some(i) = self.waiting.iter().position(|w| w.offer.request == key)
            && let Some(w) = self.waiting.remove(i)
        {
            self.refused.push((w.peer, w.offer.attempt));
        }
        // A duplicate must neither consume a slot nor extend the fence.
        if self.cancelled.contains_key(&key) {
            return Ok(None);
        }
        let source = Source::of(peer);
        let held = self.cancelled.values().filter(|(_, s)| *s == source);
        if self.cancelled.len() >= self.max_entries
            || held.count() >= source_share(self.max_entries)
        {
            // The request runs to its end, and the caller has nobody to tell.
            if handshake_warn_allowed(HandshakeWarnClass::SourceLimit) {
                tracing::warn!(
                    request_id = key.id,
                    peer,
                    "router cancellation ignored: too many"
                );
            } else {
                tracing::debug!(
                    request_id = key.id,
                    peer,
                    "router cancellation ignored: too many"
                );
            }
            anyhow::bail!("cancellation queue full");
        }
        let until = now + Duration::from_secs(60);
        self.cancelled.insert(key, (until, source));
        Ok(None)
    }
    // One outstanding read, including cancelled registrations. Poll it alongside
    // control and decode ticks. Never release capacity just because the grant
    // was cancelled; import rechecks the ticket after completion.
    pub async fn completion(&mut self) -> Completion {
        let Some(pending) = &mut self.pending else {
            return std::future::pending().await;
        };
        let result = (&mut pending.task).await;
        self.pending = None;
        result
    }

    pub fn start(&mut self, peer: &str, t: Ticket, descriptor: String) -> anyhow::Result<()> {
        let e = self.entries.get(&t.request).context("unknown NIXL grant")?;
        ensure!(
            e.ticket == t
                && e.peer == peer
                && e.phase == Phase::Reserved
                && e.offer.profile == Some(Profile::Host)
                && Instant::now() < e.until,
            "inactive or mismatched NIXL grant"
        );
        ensure!(self.pending.is_none(), "NIXL registration busy");
        let peer = peer.to_owned();
        let size = e.offer.payload_bytes;
        let deadline = e.until;
        let task = Box::pin(async move {
            let bytes = nixl::read(size, descriptor, deadline.into()).await;
            (peer, t, bytes)
        });
        self.pending = Some(PendingRead {
            ticket: t,
            size,
            task,
        });
        Ok(())
    }

    pub fn uses_nixl(&self, t: Ticket) -> bool {
        self.entries
            .get(&t.request)
            .is_some_and(|e| e.ticket == t && e.offer.profile.is_some())
    }

    #[cfg(test)]
    pub fn handle(&mut self, peer: &str, frame: TransportMessage) -> anyhow::Result<Control> {
        self.control(peer, Control::decode(frame)?)?
            .context("no answer yet")
    }

    /// The answer to `control`, or `None` if it comes later: see
    /// [`Self::serve_waiting`].
    pub fn control(&mut self, peer: &str, control: Control) -> anyhow::Result<Option<Control>> {
        if let Control::Reserve(offer, metadata) = control {
            return self.request(peer, offer, metadata);
        }
        self.answer(peer, control).map(Some)
    }

    fn answer(&mut self, peer: &str, control: Control) -> anyhow::Result<Control> {
        let now = Instant::now();
        self.expire(now);
        match control {
            Control::BulkProbe(a, Profile::Host, size, _)
                if self.policy.accepts(peer, size) && size <= self.payload_limit =>
            {
                Ok(Control::BulkCapabilities(
                    a,
                    self.epoch,
                    self.model_layout,
                    self.payload_limit.min(nixl::LIMIT),
                    Profile::Host,
                ))
            }
            Control::BulkProbe(a, _, _, false) => Ok(Control::Reject(a)),
            Control::Probe(a) | Control::BulkProbe(a, ..) if self.policy == Policy::Required => {
                Ok(Control::Reject(a))
            }
            // Only a sender that can split its payload names one this large.
            Control::BulkProbe(a, _, size, _) if size > self.payload_limit => {
                Ok(Control::PartsCapabilities(
                    a,
                    self.epoch,
                    self.model_layout,
                    self.parts_limit,
                    self.part_limit as u64,
                ))
            }
            Control::Probe(a) | Control::BulkProbe(a, ..) => Ok(Control::Capabilities(
                a,
                self.epoch,
                self.model_layout,
                self.payload_limit,
            )),
            Control::Cancel(t) => {
                self.transition(peer, t, Phase::Cancelled, now)?;
                Ok(Control::Status(t, Phase::Cancelled))
            }
            _ => anyhow::bail!("unexpected handoff control"),
        }
    }

    fn request(
        &mut self,
        peer: &str,
        offer: Offer,
        metadata: String,
    ) -> anyhow::Result<Option<Control>> {
        let now = Instant::now();
        self.expire(now);
        let (request, attempt) = (offer.request, offer.attempt);
        let valid = blake3::hash(metadata.as_bytes()).as_bytes() == &offer.metadata_digest
            && serde_json::from_slice::<Header<DecodeMetaFrame>>(metadata.as_bytes()).is_ok_and(
                |m| {
                    // The answers name the router of the grant.
                    Request::of(&m.meta) == request
                        && m.meta.max_tokens > 1
                        // Never a host name: its lookups would hold the threads
                        // that parse the imports.
                        && m.meta.reply_to.parse::<std::net::SocketAddr>().is_ok()
                },
            );
        if !valid {
            // Without the metadata: it has the epoch of the router.
            super::coordinator::warn_refused(format_args!(
                "decode role: refused the handoff metadata of {peer}, which does not decode or \
                 does not match its grant (if that prefill node runs another mlxcel version, \
                 upgrade routers, prefill and decode nodes together)"
            ));
            return Ok(Some(Control::Reject(attempt)));
        }
        if let Some(w) = self.waiting.iter().find(|w| w.offer.request == request) {
            // A repeat gets the answer that the first one waits for.
            let repeat = w.peer == peer && w.offer == offer;
            return Ok((!repeat).then_some(Control::Reject(attempt)));
        }
        let source = Source::of(peer);
        let wall = wall_ms()?;
        let mut checked = self.check(peer, &offer, wall, now);
        if matches!(checked, Ok(Admission::Busy(_))) {
            // What is in the way may be an earlier grant of this peer.
            self.supersede(peer);
            checked = self.check(peer, &offer, wall, now);
        }
        let (until, busy) = match checked {
            Ok(Admission::New(until)) => (until, false),
            Ok(Admission::Busy(until)) => (until, true),
            Ok(Admission::Known(status)) => return Ok(Some(status)),
            Err(SOURCE_FULL) => return Ok(Some(self.too_many_grants(peer, &offer))),
            Err(_) => return Ok(Some(Control::Reject(attempt))),
        };
        // A new reservation does not take what a waiting one could get. One that
        // renews its grant gets behind it, too.
        if busy || !self.waiting.is_empty() || self.spare_rows() == 0 {
            self.supersede(peer);
            let held = self.waiting.iter().filter(|w| w.source == source);
            if held.count() >= source_share(MAX_WAITING) {
                let limit = SourceLimit::Waiting(source_share(MAX_WAITING) as u32);
                return Ok(Some(limited(peer, &offer, limit)));
            }
            if self.waiting.len() >= MAX_WAITING {
                return Ok(Some(no_slot(&offer, 0)));
            }
            self.events += 1;
            self.waiting.push_back(Waiting {
                arrived: self.events,
                peer: peer.to_owned(),
                source,
                offer,
                metadata,
                until,
                sweeps: 0,
            });
            return Ok(None);
        }
        Ok(Some(self.insert(peer, offer, metadata.into(), until)))
    }
}

#[cfg(test)]
#[path = "native_handoff_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "native_handoff_parts_tests.rs"]
mod parts_tests;

#[cfg(test)]
#[path = "native_handoff_source_tests.rs"]
mod source_tests;
