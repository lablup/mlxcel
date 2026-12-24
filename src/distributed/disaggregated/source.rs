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
#[derive(Debug, Clone, PartialEq, Eq)]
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

/// The limit that refused a reservation, with its value.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SourceLimit {
    /// Reservations of one source that wait for a decode row.
    Waiting(u32),
    /// Grants of one source whose tickets have not expired, ended ones included.
    Grants(u32),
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
        }
    }
}

/// Sweeps before a grant has to keep pace: half of the wait for a row, so that
/// the source that waits still gets the row in time.
pub(super) const PACE_GRACE_SWEEPS: u32 = 10;
/// The slowest pace, in bytes per sweep. The KV of the smallest prompt is
/// megabytes for most models, so no transfer succeeds at less.
const MIN_PACE: u64 = 64 * 1024;
/// How long a transfer can take: the lifetime of an offer, in seconds.
const TRANSFER_SECONDS: u64 = super::native_handoff::OFFER_TTL_MS / 1000;

/// What arrived for a grant since it was given.
#[derive(Debug, Default)]
pub(super) struct Pace {
    sweeps: u32,
    arrived: u64,
}

impl Pace {
    /// Count one sweep in which `bytes` arrived. What the first one sees may be
    /// older than the grant.
    pub fn sweep(&mut self, bytes: u64) {
        if self.sweeps > 0 {
            self.arrived = self.arrived.saturating_add(bytes);
        }
        self.sweeps += 1;
    }

    /// Whether so little of `payload` arrived that, at this pace, the ticket
    /// expires first. A payload that should have been complete by now counts
    /// too, whatever else its peer sends.
    pub fn is_too_slow(&self, payload: u64) -> bool {
        let due = u64::from(self.sweeps.saturating_sub(PACE_GRACE_SWEEPS));
        let pace = (payload / TRANSFER_SECONDS).max(MIN_PACE);
        due.saturating_mul(pace) > self.arrived.min(payload)
    }
}
