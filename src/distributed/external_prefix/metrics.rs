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

//! Counters of the external prefix tier (issue #3699), shared by the
//! scheduler, the I/O worker, `/metrics` and `/v1/cache/stats`.
//!
//! The unit of success is tokens a request actually skipped, so the token
//! counters move only when a restored prefix is attached to a sequence. A
//! lookup hit alone moves nothing but the lookup counters. Label values are
//! closed enums, so cardinality is fixed.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Why a request that asked the tier prefilled from its local boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FallbackReason {
    /// The store holds nothing past the local hit.
    Miss,
    /// Too many restores already in flight.
    ReadBackpressure,
    /// The pool could not set aside the destination blocks up front.
    NoCapacity,
    /// The reservation was given up to a decode row or lost before attach.
    CapacityLost,
    /// The restore missed its deadline.
    Timeout,
    /// The client went away while the restore was in flight.
    Cancelled,
    /// A shard or manifest failed verification.
    Corrupt,
    /// The store failed or evicted the chunk between lookup and fetch.
    StoreError,
    /// Read staging was full.
    StagingFull,
    /// The local boundary moved below the first fetched chunk.
    LocalBoundaryMoved,
    /// Writing the verified bytes into the pool failed.
    AttachFailed,
}

impl FallbackReason {
    pub const ALL: [Self; 11] = [
        Self::Miss,
        Self::ReadBackpressure,
        Self::NoCapacity,
        Self::CapacityLost,
        Self::Timeout,
        Self::Cancelled,
        Self::Corrupt,
        Self::StoreError,
        Self::StagingFull,
        Self::LocalBoundaryMoved,
        Self::AttachFailed,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Miss => "miss",
            Self::ReadBackpressure => "read_backpressure",
            Self::NoCapacity => "no_capacity",
            Self::CapacityLost => "capacity_lost",
            Self::Timeout => "timeout",
            Self::Cancelled => "cancelled",
            Self::Corrupt => "corrupt",
            Self::StoreError => "store_error",
            Self::StagingFull => "staging_full",
            Self::LocalBoundaryMoved => "local_boundary_moved",
            Self::AttachFailed => "attach_failed",
        }
    }
}

/// Why a publication did not reach the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PublishDrop {
    /// The write queue was full.
    WriteBackpressure,
    /// Write staging was full.
    StagingFull,
    /// The store refused the bytes (quota).
    Quota,
    /// A different committed chunk already holds the key.
    Conflict,
    /// The store failed.
    StoreError,
    /// The sequence's blocks could not be read as an immutable prefix.
    SourceUnavailable,
    /// The server was shutting down.
    Shutdown,
}

impl PublishDrop {
    pub const ALL: [Self; 7] = [
        Self::WriteBackpressure,
        Self::StagingFull,
        Self::Quota,
        Self::Conflict,
        Self::StoreError,
        Self::SourceUnavailable,
        Self::Shutdown,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::WriteBackpressure => "write_backpressure",
            Self::StagingFull => "staging_full",
            Self::Quota => "quota",
            Self::Conflict => "conflict",
            Self::StoreError => "store_error",
            Self::SourceUnavailable => "source_unavailable",
            Self::Shutdown => "shutdown",
        }
    }
}

/// The frontiers of one restore, in tokens from token zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RestoreFrontiers {
    /// Contiguous chunks the store's manifests cover.
    pub manifest: usize,
    /// Prefix whose shards were fetched and verified.
    pub verified: usize,
    /// Prefix length of the sequence after the attach.
    pub attached: usize,
    /// Tokens the local prompt cache contributed to `attached`.
    pub local_hit: usize,
    /// Prompt tokens the request still prefilled.
    pub suffix: usize,
}

#[derive(Debug, Default)]
pub struct ExternalPrefixMetrics {
    enabled: AtomicBool,
    pub lookups_total: AtomicU64,
    pub lookup_hits_total: AtomicU64,
    pub restores_total: AtomicU64,
    pub tokens_adopted_total: AtomicU64,
    pub suffix_tokens_total: AtomicU64,
    pub local_hit_tokens_total: AtomicU64,
    fallbacks: [AtomicU64; FallbackReason::ALL.len()],
    pub late_completions_total: AtomicU64,
    pub bytes_read_total: AtomicU64,
    pub bytes_written_total: AtomicU64,
    pub chunks_published_total: AtomicU64,
    pub publish_duplicates_total: AtomicU64,
    publish_dropped: [AtomicU64; PublishDrop::ALL.len()],
    pub pending_reads: AtomicU64,
    pub pending_writes: AtomicU64,
    pub staging_bytes: AtomicU64,
    pub reserved_blocks: AtomicU64,
    pub source_pins: AtomicU64,
    last_manifest_tokens: AtomicU64,
    last_verified_tokens: AtomicU64,
    last_attached_tokens: AtomicU64,
    last_local_hit_tokens: AtomicU64,
    last_suffix_tokens: AtomicU64,
}

fn load(counter: &AtomicU64) -> u64 {
    counter.load(Ordering::Relaxed)
}

impl ExternalPrefixMetrics {
    /// Mark the tier configured, which is what makes it appear in `/metrics`
    /// and `/v1/cache/stats`. A server without the tier reports nothing.
    pub fn set_enabled(&self) {
        self.enabled.store(true, Ordering::Relaxed);
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    pub fn record_fallback(&self, reason: FallbackReason) {
        let index = FallbackReason::ALL.iter().position(|r| *r == reason);
        if let Some(index) = index {
            self.fallbacks[index].fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn fallbacks(&self, reason: FallbackReason) -> u64 {
        FallbackReason::ALL
            .iter()
            .position(|r| *r == reason)
            .map_or(0, |index| load(&self.fallbacks[index]))
    }

    pub fn record_publish_drop(&self, reason: PublishDrop) {
        let index = PublishDrop::ALL.iter().position(|r| *r == reason);
        if let Some(index) = index {
            self.publish_dropped[index].fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn publish_dropped(&self, reason: PublishDrop) -> u64 {
        PublishDrop::ALL
            .iter()
            .position(|r| *r == reason)
            .map_or(0, |index| load(&self.publish_dropped[index]))
    }

    /// Record a restore that was attached to a sequence.
    pub fn record_restore(&self, frontiers: RestoreFrontiers) {
        let adopted = frontiers.attached.saturating_sub(frontiers.local_hit);
        self.restores_total.fetch_add(1, Ordering::Relaxed);
        self.tokens_adopted_total
            .fetch_add(adopted as u64, Ordering::Relaxed);
        self.suffix_tokens_total
            .fetch_add(frontiers.suffix as u64, Ordering::Relaxed);
        self.local_hit_tokens_total
            .fetch_add(frontiers.local_hit as u64, Ordering::Relaxed);
        self.record_frontiers(frontiers);
    }

    /// Record the frontiers of the most recent restore attempt, attached or
    /// not, so a fallback still shows how far each stage got.
    pub fn record_frontiers(&self, frontiers: RestoreFrontiers) {
        for (gauge, value) in [
            (&self.last_manifest_tokens, frontiers.manifest),
            (&self.last_verified_tokens, frontiers.verified),
            (&self.last_attached_tokens, frontiers.attached),
            (&self.last_local_hit_tokens, frontiers.local_hit),
            (&self.last_suffix_tokens, frontiers.suffix),
        ] {
            gauge.store(value as u64, Ordering::Relaxed);
        }
    }

    pub fn last_frontiers(&self) -> RestoreFrontiers {
        RestoreFrontiers {
            manifest: load(&self.last_manifest_tokens) as usize,
            verified: load(&self.last_verified_tokens) as usize,
            attached: load(&self.last_attached_tokens) as usize,
            local_hit: load(&self.last_local_hit_tokens) as usize,
            suffix: load(&self.last_suffix_tokens) as usize,
        }
    }

    /// Prometheus exposition text, empty when the tier is off.
    pub fn render_prometheus(&self) -> String {
        use std::fmt::Write as _;
        if !self.is_enabled() {
            return String::new();
        }
        let mut out = String::new();
        let mut metric = |name: &str, kind: &str, help: &str, value: u64| {
            let _ = write!(
                out,
                "# HELP mlxcel_external_prefix_{name} {help}\n\
                 # TYPE mlxcel_external_prefix_{name} {kind}\n\
                 mlxcel_external_prefix_{name} {value}\n"
            );
        };
        for (name, help, counter) in [
            (
                "lookups_total",
                "External prefix restore lookups",
                &self.lookups_total,
            ),
            (
                "lookup_hits_total",
                "Lookups whose manifests covered tokens past the local hit",
                &self.lookup_hits_total,
            ),
            (
                "restores_total",
                "Restored prefixes attached to a sequence",
                &self.restores_total,
            ),
            (
                "tokens_adopted_total",
                "Prompt tokens skipped because an external prefix was attached",
                &self.tokens_adopted_total,
            ),
            (
                "suffix_tokens_total",
                "Prompt tokens prefilled by requests that attached an external prefix",
                &self.suffix_tokens_total,
            ),
            (
                "local_hit_tokens_total",
                "Local prompt-cache tokens kept under an attached external prefix",
                &self.local_hit_tokens_total,
            ),
            (
                "late_completions_total",
                "Restore completions dropped because their request generation was gone",
                &self.late_completions_total,
            ),
            (
                "bytes_read_total",
                "Verified payload bytes read from the store",
                &self.bytes_read_total,
            ),
            (
                "bytes_written_total",
                "Object bytes committed to the store",
                &self.bytes_written_total,
            ),
            (
                "chunks_published_total",
                "Chunks committed to the store",
                &self.chunks_published_total,
            ),
            (
                "publish_duplicates_total",
                "Publications skipped because the chunk was already stored",
                &self.publish_duplicates_total,
            ),
        ] {
            metric(name, "counter", help, load(counter));
        }
        for (name, help, gauge) in [
            ("pending_reads", "Restores in flight", &self.pending_reads),
            (
                "pending_writes",
                "Publications queued or in flight",
                &self.pending_writes,
            ),
            (
                "staging_bytes",
                "Host bytes held by read and write staging",
                &self.staging_bytes,
            ),
            (
                "reserved_blocks",
                "Pool blocks set aside for restores in flight",
                &self.reserved_blocks,
            ),
            (
                "source_pins",
                "Pool blocks pinned while a publication copies them to staging",
                &self.source_pins,
            ),
            (
                "last_manifest_frontier_tokens",
                "Manifest frontier of the most recent restore",
                &self.last_manifest_tokens,
            ),
            (
                "last_verified_frontier_tokens",
                "Verified frontier of the most recent restore",
                &self.last_verified_tokens,
            ),
            (
                "last_attached_frontier_tokens",
                "Attached frontier of the most recent restore",
                &self.last_attached_tokens,
            ),
            (
                "last_local_hit_tokens",
                "Local prompt-cache tokens under the most recent restore",
                &self.last_local_hit_tokens,
            ),
            (
                "last_suffix_tokens",
                "Prompt tokens prefilled after the most recent restore",
                &self.last_suffix_tokens,
            ),
        ] {
            metric(name, "gauge", help, load(gauge));
        }
        let _ = writeln!(
            out,
            "# HELP mlxcel_external_prefix_fallbacks_total Requests that asked the store and prefilled from their local boundary, by reason\n\
             # TYPE mlxcel_external_prefix_fallbacks_total counter"
        );
        for reason in FallbackReason::ALL {
            let _ = writeln!(
                out,
                "mlxcel_external_prefix_fallbacks_total{{reason=\"{}\"}} {}",
                reason.as_str(),
                self.fallbacks(reason)
            );
        }
        let _ = writeln!(
            out,
            "# HELP mlxcel_external_prefix_publish_dropped_total Publications that did not reach the store, by reason\n\
             # TYPE mlxcel_external_prefix_publish_dropped_total counter"
        );
        for reason in PublishDrop::ALL {
            let _ = writeln!(
                out,
                "mlxcel_external_prefix_publish_dropped_total{{reason=\"{}\"}} {}",
                reason.as_str(),
                self.publish_dropped(reason)
            );
        }
        out
    }

    /// The `external_prefix` object of `/v1/cache/stats`, `None` when off.
    pub fn to_json(&self) -> Option<serde_json::Value> {
        if !self.is_enabled() {
            return None;
        }
        let last = self.last_frontiers();
        let fallbacks: serde_json::Map<_, _> = FallbackReason::ALL
            .iter()
            .map(|r| (r.as_str().to_string(), self.fallbacks(*r).into()))
            .collect();
        let dropped: serde_json::Map<_, _> = PublishDrop::ALL
            .iter()
            .map(|r| (r.as_str().to_string(), self.publish_dropped(*r).into()))
            .collect();
        Some(serde_json::json!({
            "lookups": load(&self.lookups_total),
            "lookup_hits": load(&self.lookup_hits_total),
            "restores": load(&self.restores_total),
            "tokens_adopted": load(&self.tokens_adopted_total),
            "suffix_tokens": load(&self.suffix_tokens_total),
            "local_hit_tokens": load(&self.local_hit_tokens_total),
            "fallbacks": fallbacks,
            "late_completions": load(&self.late_completions_total),
            "bytes_read": load(&self.bytes_read_total),
            "bytes_written": load(&self.bytes_written_total),
            "chunks_published": load(&self.chunks_published_total),
            "publish_duplicates": load(&self.publish_duplicates_total),
            "publish_dropped": dropped,
            "pending_reads": load(&self.pending_reads),
            "pending_writes": load(&self.pending_writes),
            "staging_bytes": load(&self.staging_bytes),
            "reserved_blocks": load(&self.reserved_blocks),
            "source_pins": load(&self.source_pins),
            "last_restore": {
                "manifest_frontier_tokens": last.manifest,
                "verified_frontier_tokens": last.verified,
                "attached_frontier_tokens": last.attached,
                "local_hit_tokens": last.local_hit,
                "suffix_tokens": last.suffix,
            },
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_disabled_tier_reports_nothing() {
        let metrics = ExternalPrefixMetrics::default();
        metrics.record_fallback(FallbackReason::Timeout);
        assert!(metrics.render_prometheus().is_empty());
        assert!(metrics.to_json().is_none());
    }

    #[test]
    fn adopted_tokens_exclude_the_local_hit() {
        let metrics = ExternalPrefixMetrics::default();
        metrics.set_enabled();
        metrics.record_restore(RestoreFrontiers {
            manifest: 512,
            verified: 512,
            attached: 512,
            local_hit: 64,
            suffix: 40,
        });
        metrics.record_fallback(FallbackReason::Corrupt);
        assert_eq!(load(&metrics.tokens_adopted_total), 448);
        assert_eq!(load(&metrics.suffix_tokens_total), 40);
        let text = metrics.render_prometheus();
        assert!(text.contains("mlxcel_external_prefix_tokens_adopted_total 448"));
        assert!(text.contains("mlxcel_external_prefix_fallbacks_total{reason=\"corrupt\"} 1"));
        let json = metrics.to_json().unwrap();
        assert_eq!(json["last_restore"]["attached_frontier_tokens"], 512);
        assert_eq!(json["fallbacks"]["corrupt"], 1);
    }
}
