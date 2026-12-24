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

//! What a decode node limits per source of handoffs (#4386).
//!
//! A peer proves its IP address but declares its own port, so one host can
//! speak for many identities. Whatever the node holds for its peers is
//! therefore counted per host, with the key of the connection limits.

use std::fmt;
use std::net::{IpAddr, SocketAddr};

use serde::{Deserialize, Serialize};

use crate::distributed::pending_handshakes::source_key;

/// Where a peer connects from: its IPv4 address or IPv6 /64.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum Source {
    Address(IpAddr),
    /// A transport that does not name its peers by address.
    Name(String),
}

impl Source {
    pub fn of(peer: &str) -> Self {
        match peer.parse::<SocketAddr>() {
            Ok(address) => Self::Address(source_key(address.ip())),
            Err(_) => Self::Name(peer.to_owned()),
        }
    }
}

/// The limit that refused a reservation or ended a grant, with its value. A node
/// that does not know a variant cannot decode the answer, so a new one needs a new
/// field in the offer.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SourceLimit {
    /// Reservations of one source that wait for a decode row.
    Waiting(u32),
    /// Grants of one source whose tickets have not expired, ended ones included.
    Grants(u32),
    /// The bytes per second that a grant needs while another source waits.
    Pace(u64),
    /// Not per source: the seconds that a reservation waited in vain for the
    /// bytes of other handoffs, with a decode row free.
    Room(u32),
}

/// The text reaches the client, so it does not name the address.
impl fmt::Display for SourceLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Waiting(max) => write!(
                f,
                "{max} requests from the prefill node's address already wait for a batch slot of the decode node, its limit per address"
            ),
            Self::Grants(max) => write!(
                f,
                "the decode node granted {max} handoffs to the prefill node's address within a minute, its limit per address"
            ),
            Self::Pace(least) => write!(
                f,
                "the KV arrived at less than {} KiB/s, the least that the decode node accepts while a node at another address waits",
                least.div_ceil(1024)
            ),
            Self::Room(waited) => write!(
                f,
                "the decode node had no room for the KV beside other handoffs within {waited} s"
            ),
        }
    }
}

/// Sweeps before a grant has to keep pace: half of the wait for a row, so that
/// the source that waits still gets the row in time.
pub(super) const PACE_GRACE_SWEEPS: u32 = 10;
/// Sweeps of one grant that do not count because its payload waits for the role
/// loop. The loop can be busy with the import of another node for some seconds.
/// Nobody checks what such a frame holds, so without a bound a peer could stop the
/// clock with any frame.
const MAX_EXEMPT_SWEEPS: u32 = 20;
/// The slowest pace, in bytes per sweep. The KV of the smallest prompt is
/// megabytes for most models, so no transfer succeeds at less.
const MIN_PACE: u64 = 64 * 1024;
/// How long a transfer can take: the lifetime of an offer, in seconds.
const TRANSFER_SECONDS: u64 = super::native_handoff::OFFER_TTL_MS / 1000;

/// What arrived for a grant since it was given.
#[derive(Debug, Default)]
pub(super) struct Pace {
    sweeps: u32,
    /// Sweeps that did not count.
    exempt: u32,
    arrived: u64,
}

/// The pace that `payload` bytes need, in bytes per sweep.
pub(super) fn pace(payload: u64) -> u64 {
    (payload / TRANSFER_SECONDS).max(MIN_PACE)
}

impl Pace {
    /// Count one sweep in which `bytes` arrived for a grant of `payload` bytes.
    ///
    /// It does not count as time while a frame of the payload waits for the role
    /// loop: the sender has done its part. `queued` is the size of such frames.
    /// Tiny ones do not stop the clock, or a peer could stop it for nothing. The
    /// last frame of a payload may be tiny.
    pub fn sweep(&mut self, bytes: u64, queued: u64, payload: u64) {
        self.arrived = self.arrived.saturating_add(bytes);
        let last = queued > 0 && self.arrived >= payload;
        if (queued >= MIN_PACE || last) && self.exempt < MAX_EXEMPT_SWEEPS {
            self.exempt += 1;
        } else {
            self.sweeps += 1;
        }
    }

    /// Whether so little of `payload` arrived that, at this pace, the ticket
    /// expires first. A payload that should have been complete by now counts
    /// too, whatever else its peer sends.
    pub fn is_too_slow(&self, payload: u64) -> bool {
        let due = u64::from(self.sweeps.saturating_sub(PACE_GRACE_SWEEPS));
        due.saturating_mul(pace(payload)) > self.arrived.min(payload)
    }
}
