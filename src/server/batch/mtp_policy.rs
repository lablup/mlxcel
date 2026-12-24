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

//! Adaptive MTP enable/decline policy (issue #333).
//!
//! ## What this replaces
//!
//! Before #333 the singleton (B=1) MTP burst was gated by a purely static
//! per-hardware rule ([`super::speculative_burst::mtp_b1_default`], issue
//! #165, revised by #1217): non-batchable 12B targets default on everywhere,
//! batch-capable 31B targets default on from Apple GPU generation 15 (and,
//! since #3929, off Apple Silicon when the verify block runs the measured
//! fully batched plan, which is Nemotron-H, #3960). Those
//! static gates are correct for the
//! pairings they were measured on, but they leave performance on the table
//! when a new (target, drafter, hardware) pairing is favorable yet the static
//! rule declines it, and they keep running MTP on a pairing that turns out
//! unfavorable.
//!
//! ## What it does instead
//!
//! This module profiles the first few B=1 burst requests of a
//! (target, drafter, hardware) pairing and settles to a data-driven verdict:
//!
//! - **Profiling.** While profiling, [`MtpPolicy::should_attempt_b1`] forces
//!   MTP on so the burst path runs and reports its acceptance + latency split
//!   ([`MtpBurstProfile`]). This is the only way to discover a pairing the
//!   static gate would have declined. The cost is bounded to
//!   [`PROFILE_SAMPLE_TARGET`] qualifying requests and is paid once: the
//!   verdict is persisted, so a restart on the same pairing skips profiling.
//! - **Settling.** After [`PROFILE_SAMPLE_TARGET`] qualifying samples the
//!   accumulated profile yields an optimistic speedup estimate (see
//!   [`estimate_speedup`]). A clearly favorable estimate enables MTP, a clearly
//!   unfavorable one declines it (both overriding the static gate), and an
//!   ambiguous estimate falls back to the static per-hardware default (which
//!   already encodes the M1-Ultra-vs-M5 reality).
//! - **Manual override.** `MLXCEL_ENABLE_MTP_B1` still pins the decision in
//!   both directions; when it is set the policy never profiles. Setting
//!   `MLXCEL_MTP_ADAPTIVE=0` disables the adaptive path entirely and restores
//!   the pre-#333 pure-static gates.
//!
//! ## Exactness is untouched
//!
//! MTP speculative decode is mathematically exact: the drafter proposes, the
//! target verifies, and accepted tokens are exactly what the target would have
//! produced. At `temperature == 0` MTP output is byte-identical to classic
//! decode. This policy only decides *when* to run MTP; it never touches the
//! tokens the burst emits, so the exactness guarantee is preserved.
//!
//! ## What is persisted
//!
//! Only a coarse per-pairing hint: the enable/decline verdict, the coarse
//! measured acceptance rate, and the sample count. No prompt data, no token
//! ids, nothing request-identifying. Hints live one file per pairing under
//! `${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/mtp-policy/<key-hash>.json`.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use mlxcel_core::speculative::mtp::MtpAcceptanceSummary;

/// Number of qualifying B=1 samples (each with at least one speculative round)
/// to accumulate before settling on a verdict. "A few requests" per the issue;
/// kept small so the profiling cost is bounded and paid once per pairing.
pub(crate) const PROFILE_SAMPLE_TARGET: usize = 4;

/// Classic-step probe rounds requested per profiled burst (issue #736). While
/// profiling, the burst's generator runs this many drafterless rounds whose
/// `[1, 1]` verify forward is shape-identical to a classic decode step; the
/// measured mean is the classic single-token step time the measured-cost
/// estimator divides by. Each probe emits one real greedy token (no wasted
/// compute), so the total profiling overhead is
/// `PROFILE_SAMPLE_TARGET * PROFILE_PROBE_ROUNDS_PER_BURST` classic-paced
/// tokens per pairing lifetime.
pub(crate) const PROFILE_PROBE_ROUNDS_PER_BURST: usize = 2;

/// Optimistic speedup at or above which MTP is auto-enabled (overriding a
/// static decline). [`estimate_speedup`] is an upper bound: it assumes the
/// K-wide verify forward costs the same as a single classic decode forward.
/// Real speedup is never higher, so requiring a comfortable margin above 1.0
/// keeps the enable decision robust to verify-forward inflation on
/// compute-bound GPUs.
pub(crate) const ENABLE_SPEEDUP_FLOOR: f64 = 1.5;

/// Optimistic speedup at or below which MTP is auto-declined (overriding a
/// static enable). At or below 1.0 the pairing cannot beat classic decode even
/// under the most generous assumption, so declining is safe.
pub(crate) const DECLINE_SPEEDUP_CEIL: f64 = 1.0;

/// On-disk hint format version. Bump when the schema changes OR when verdict
/// semantics change; older/newer versions are ignored on load so a stale file
/// just triggers a re-profile.
/// v2: added `block_size` to `PolicyKey` and `PolicyHint` (K affects acceptance
/// length and verify latency, so a verdict profiled at one K must not be reused
/// if K changes).
/// v3: verdicts are settled by the measured-cost estimator (issue #736) on top
/// of the multirow-qmv verify kernel (issue #725). v2 verdicts on CUDA were
/// settled against the pre-#725 per-row verify (and the sqrt(K) heuristic), so
/// they are systematically stale in both directions and must re-profile.
/// v4: an ambiguous profile now resolves through a static default that
/// enables a batch-capable target off Apple Silicon when its verify block
/// batches its weight reads (issue #3929). v3 verdicts for Nemotron-H on
/// CUDA were settled before that, and most of them before the batched
/// verify of #3912 existed, so they say decline and must re-profile.
/// v5: the hint records `verify_batches_weight_reads`, the static-default
/// input it was settled under (issue #3960). A hint whose recorded value
/// differs from the current one is not reused, so turning the batched plan
/// off (`MLXCEL_GEMV_ROWS=0`, `MLXCEL_MTP_VERIFY_BLOCK=0`) or on retires the
/// verdict and the pairing re-profiles. v4 hints carry no plan and are
/// ignored once.
const HINT_VERSION: u32 = 5;

/// Subdirectory under the mlxcel cache root that holds per-pairing hints.
const HINT_SUBDIR: &str = "mtp-policy";

// ── Pure decision core ──────────────────────────────────────────────────────

/// Optimistic upper-bound speedup of MTP over classic decode for one
/// aggregated profile.
///
/// Per speculative round the MTP path pays `drafter_ms + verify_ms` and yields
/// `accepted_len + 1` tokens (the accepted draft prefix plus the target's
/// bonus/correction token). Classic decode pays one target forward per token;
/// the K-wide verify forward costs about one classic forward in the
/// memory-bandwidth-bound regime, so we approximate `classic_ms ≈ verify_ms`.
/// That gives:
///
/// ```text
/// speedup = (accepted_len + 1) / (1 + drafter_ms / verify_ms)
/// ```
///
/// This is an *upper* bound because a K-wide verify is never cheaper than a
/// 1-wide forward; on a compute-bound GPU it is strictly more expensive, so
/// the real speedup is lower. Returns `None` when there is no timing signal
/// (`verify_ms <= 0`), which the caller treats as "ambiguous".
// Retained as the closed-form (bandwidth-bound) reference exercised by the unit
// tests; production settles through `estimate_speedup_scaled` with a
// backend-specific multiple (issue #638).
#[allow(dead_code)]
#[must_use]
pub(crate) fn estimate_speedup(accepted_len: f64, verify_ms: f64, drafter_ms: f64) -> Option<f64> {
    // Bandwidth-bound (Apple Silicon) default: the K-wide verify amortizes to
    // about one classic decode forward, so the verify-cost multiple is 1.0.
    estimate_speedup_scaled(accepted_len, verify_ms, drafter_ms, 1.0)
}

/// Backend-scaled variant of [`estimate_speedup`] (issue #638).
///
/// `verify_cost_multiple` is how many classic decode forwards one K-wide verify
/// forward costs. On memory-bandwidth-bound hardware (Apple Silicon) a K-wide
/// verify reads the weights once, so it costs about one classic forward
/// (`multiple == 1.0`) and this reduces to the original estimate. On
/// compute-bound hardware (GB10 / Blackwell) the target GPU is already saturated
/// at B=1, so a K-wide verify does *not* run for free; the round cost grows with
/// K and the optimistic `multiple == 1.0` model over-predicts the speedup.
///
/// One round yields `accepted_len + 1` tokens and costs
/// `verify_cost_multiple` classic-forward-equivalents for the verify plus the
/// drafter's share (`verify_cost_multiple * drafter_ms / verify_ms`), giving:
///
/// ```text
/// speedup = (accepted_len + 1) / (verify_cost_multiple * (1 + drafter_ms / verify_ms))
/// ```
///
/// which recovers the original formula exactly at `verify_cost_multiple == 1.0`.
#[must_use]
pub(crate) fn estimate_speedup_scaled(
    accepted_len: f64,
    verify_ms: f64,
    drafter_ms: f64,
    verify_cost_multiple: f64,
) -> Option<f64> {
    if !verify_ms.is_finite()
        || verify_ms <= 0.0
        || drafter_ms < 0.0
        || accepted_len < 0.0
        || !verify_cost_multiple.is_finite()
        || verify_cost_multiple <= 0.0
    {
        return None;
    }
    Some((accepted_len + 1.0) / (verify_cost_multiple * (1.0 + drafter_ms / verify_ms)))
}

/// Measured-cost speedup estimate (issue #736).
///
/// One speculative round yields `accepted_len + 1` tokens and costs
/// `round_ms` (verify + drafter + walk/finalize/re-arm overhead). Classic
/// decode yields one token per `classic_step_ms` (measured from the burst's
/// classic-step probe rounds, whose `[1, 1]` verify forward is
/// shape-identical to a classic decode step). So:
///
/// ```text
/// speedup = (accepted_len + 1) * classic_step_ms / round_ms
/// ```
///
/// Unlike [`estimate_speedup_scaled`], this makes no assumption about how
/// the K-wide verify relates to a classic forward: on hardware where the
/// verify amortizes (Apple Silicon, post-#725 CUDA multirow qmv) the measured
/// ratio reflects it, and on hardware where it does not (pre-#725 per-row
/// qmv, unknown backends) the measured ratio reflects that too. The probe's
/// verify carries the shared-KV capture that classic decode does not pay, so
/// `classic_step_ms` is slightly over-measured, which mildly INFLATES the
/// estimate (a slower-looking classic baseline raises the ratio; measured
/// +1.7% on GB10, probe 76.3 ms vs forced-classic ~75 ms), well inside the
/// 1.5x enable margin. Returns `None` without a usable signal.
#[must_use]
pub(crate) fn estimate_speedup_measured(
    accepted_len: f64,
    round_ms: f64,
    classic_step_ms: f64,
) -> Option<f64> {
    if !round_ms.is_finite()
        || round_ms <= 0.0
        || !classic_step_ms.is_finite()
        || classic_step_ms <= 0.0
        || accepted_len < 0.0
    {
        return None;
    }
    Some((accepted_len + 1.0) * classic_step_ms / round_ms)
}

/// Which side of the decision an estimated speedup falls on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpeedupZone {
    /// Clearly favorable: enable MTP, overriding a static decline.
    Enable,
    /// Clearly unfavorable: decline MTP, overriding a static enable.
    Decline,
    /// Neither clearly favorable nor unfavorable: defer to the static default.
    Ambiguous,
}

/// Classify an estimated speedup into a decision zone.
#[must_use]
pub(crate) fn classify_speedup(speedup: f64) -> SpeedupZone {
    if speedup <= DECLINE_SPEEDUP_CEIL {
        SpeedupZone::Decline
    } else if speedup >= ENABLE_SPEEDUP_FLOOR {
        SpeedupZone::Enable
    } else {
        SpeedupZone::Ambiguous
    }
}

/// Resolve a speedup zone (plus the static per-hardware default) into a
/// concrete run/decline boolean. The ambiguous zone and a missing estimate
/// both defer to `static_default`.
#[must_use]
pub(crate) fn resolve_verdict(zone: Option<SpeedupZone>, static_default: bool) -> bool {
    match zone {
        Some(SpeedupZone::Enable) => true,
        Some(SpeedupZone::Decline) => false,
        Some(SpeedupZone::Ambiguous) | None => static_default,
    }
}

// ── Per-request profile sample ────────────────────────────────────────────────

/// One B=1 MTP burst's coarse profile, handed back to the scheduler so it can
/// feed [`MtpPolicy::record_b1_sample`]. Built from the generator's
/// [`MtpAcceptanceSummary`] plus the batch size and prompt length the issue
/// asks the profiler to record. Carries no prompt data.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MtpBurstProfile {
    /// Concurrent batch size of the burst (1 for the singleton path).
    pub batch_size: usize,
    /// Prompt length in tokens (the prompt-shape dimension; eligibility is
    /// already enforced by `should_burst_for_sequence`).
    pub prompt_len: usize,
    /// Speculative rounds executed.
    pub rounds: usize,
    /// Total draft tokens proposed across all rounds.
    pub proposed_tokens: usize,
    /// Total draft tokens accepted across all rounds.
    pub accepted_draft_tokens: usize,
    /// Cumulative drafter latency (ms) across all rounds.
    pub draft_ms: f64,
    /// Cumulative verify-forward latency (ms) across all rounds.
    pub verify_forward_ms: f64,
    /// Cumulative non-forward round overhead (ms): speculative walk, verify
    /// finalize, and drafter shared-KV re-arm (issue #736).
    pub overhead_ms: f64,
    /// Classic-step probe rounds the burst executed while profiling
    /// (issue #736).
    pub probe_rounds: usize,
    /// Cumulative probe verify-forward latency (ms); `probe_ms /
    /// probe_rounds` is the measured classic single-token step time.
    pub probe_ms: f64,
}

impl MtpBurstProfile {
    /// Build a profile sample from a generator acceptance summary plus the
    /// batch size and prompt length.
    #[must_use]
    pub(crate) fn from_summary(
        summary: MtpAcceptanceSummary,
        batch_size: usize,
        prompt_len: usize,
    ) -> Self {
        Self {
            batch_size,
            prompt_len,
            rounds: summary.rounds,
            proposed_tokens: summary.proposed_tokens,
            accepted_draft_tokens: summary.accepted_draft_tokens,
            draft_ms: summary.draft_ms,
            verify_forward_ms: summary.verify_forward_ms,
            overhead_ms: summary.overhead_ms,
            probe_rounds: summary.probe_rounds,
            probe_ms: summary.probe_ms,
        }
    }
}

// ── Profile accumulator ───────────────────────────────────────────────────────

/// Running aggregate over the profiling window. Weights every round equally by
/// summing totals and dividing at verdict time, so a longer request
/// contributes proportionally more signal than a short one.
#[derive(Debug, Default, Clone)]
pub(crate) struct ProfileAccumulator {
    samples: usize,
    total_rounds: usize,
    total_proposed: usize,
    total_accepted: usize,
    total_draft_ms: f64,
    total_verify_ms: f64,
    /// Largest concurrent batch size seen (the batch-size dimension the issue
    /// asks the profiler to record). Always 1 for the singleton B=1 path.
    max_batch_size: usize,
    /// Total prompt length across samples, for the mean (prompt-shape
    /// dimension). Burst eligibility itself is enforced upstream by
    /// `should_burst_for_sequence`.
    total_prompt_len: usize,
    /// Largest prompt length seen.
    max_prompt_len: usize,
    /// Cumulative non-forward round overhead (ms) across samples
    /// (issue #736).
    total_overhead_ms: f64,
    /// Per-burst mean classic-step probe times (ms), one entry per sample
    /// that ran probes (issue #736). The estimator takes the MEDIAN of
    /// these: the first burst's probes absorb one-time CUDA kernel/graph
    /// compilation for the `[1, 1]` verify shape (measured ~1.6 s vs the
    /// ~74 ms steady state on GB10), and a median over per-burst means is
    /// robust to that one-off pollution where a plain mean is not.
    probe_burst_means: Vec<f64>,
}

impl ProfileAccumulator {
    /// Fold one sample in. Samples with zero speculative rounds carry no
    /// acceptance or per-round timing signal (the request hit EOS on the seed
    /// bonus or the budget went to probe rounds), so they neither count
    /// toward [`PROFILE_SAMPLE_TARGET`] nor skew the speculative aggregate.
    /// Their classic-step probe measurements are still folded in (issue
    /// #736): a probe's signal is independent of whether the same burst also
    /// completed a speculative round.
    pub(crate) fn add(&mut self, profile: &MtpBurstProfile) {
        // Cap the probe-mean history: the median only needs a handful of
        // bursts, and without a cap a pairing that never settles (an
        // all-tiny-completion workload where probes consume every round
        // budget) would grow this vec by one entry per request for the
        // process lifetime.
        const MAX_PROBE_BURST_MEANS: usize = 2 * PROFILE_SAMPLE_TARGET;
        if profile.probe_rounds > 0 && self.probe_burst_means.len() < MAX_PROBE_BURST_MEANS {
            let mean = profile.probe_ms / profile.probe_rounds as f64;
            if mean.is_finite() && mean > 0.0 {
                self.probe_burst_means.push(mean);
            }
        }
        if profile.rounds == 0 {
            return;
        }
        self.samples += 1;
        self.total_rounds += profile.rounds;
        self.total_proposed += profile.proposed_tokens;
        self.total_accepted += profile.accepted_draft_tokens;
        self.total_draft_ms += profile.draft_ms;
        self.total_verify_ms += profile.verify_forward_ms;
        self.total_overhead_ms += profile.overhead_ms;
        self.max_batch_size = self.max_batch_size.max(profile.batch_size);
        self.total_prompt_len += profile.prompt_len;
        self.max_prompt_len = self.max_prompt_len.max(profile.prompt_len);
    }

    /// Number of qualifying samples accumulated so far.
    #[must_use]
    pub(crate) fn samples(&self) -> usize {
        self.samples
    }

    /// Mean accepted draft tokens per round.
    #[must_use]
    pub(crate) fn accepted_len(&self) -> f64 {
        if self.total_rounds == 0 {
            0.0
        } else {
            self.total_accepted as f64 / self.total_rounds as f64
        }
    }

    /// Mean drafter latency (ms) per round.
    #[must_use]
    pub(crate) fn drafter_ms(&self) -> f64 {
        if self.total_rounds == 0 {
            0.0
        } else {
            self.total_draft_ms / self.total_rounds as f64
        }
    }

    /// Mean verify-forward latency (ms) per round.
    #[must_use]
    pub(crate) fn verify_ms(&self) -> f64 {
        if self.total_rounds == 0 {
            0.0
        } else {
            self.total_verify_ms / self.total_rounds as f64
        }
    }

    /// Mean non-forward overhead (ms) per round (walk + finalize + shared-KV
    /// re-arm; issue #736).
    #[must_use]
    pub(crate) fn overhead_ms(&self) -> f64 {
        if self.total_rounds == 0 {
            0.0
        } else {
            self.total_overhead_ms / self.total_rounds as f64
        }
    }

    /// Mean full round cost (ms): verify + drafter + overhead (issue #736).
    #[must_use]
    pub(crate) fn round_cost_ms(&self) -> f64 {
        self.verify_ms() + self.drafter_ms() + self.overhead_ms()
    }

    /// Measured classic single-token step time (ms): the MEDIAN of the
    /// per-burst probe means, or `None` when no probe ran (issue #736). The
    /// median discards the first burst's one-time CUDA kernel/graph
    /// compilation cost, which would inflate a plain mean by an order of
    /// magnitude and produce a nonsense speedup estimate.
    #[must_use]
    pub(crate) fn classic_step_ms(&self) -> Option<f64> {
        if self.probe_burst_means.is_empty() {
            return None;
        }
        let mut sorted = self.probe_burst_means.clone();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        let median = if n % 2 == 1 {
            sorted[n / 2]
        } else {
            (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
        };
        (median.is_finite() && median > 0.0).then_some(median)
    }

    /// Coarse acceptance rate (accepted / proposed) across the window.
    #[must_use]
    pub(crate) fn acceptance_rate(&self) -> f64 {
        if self.total_proposed == 0 {
            0.0
        } else {
            self.total_accepted as f64 / self.total_proposed as f64
        }
    }

    /// Largest concurrent batch size observed during profiling.
    #[must_use]
    pub(crate) fn max_batch_size(&self) -> usize {
        self.max_batch_size
    }

    /// Largest prompt length observed during profiling.
    #[must_use]
    pub(crate) fn max_prompt_len(&self) -> usize {
        self.max_prompt_len
    }

    /// Mean prompt length across profiling samples (0 with no samples).
    #[must_use]
    pub(crate) fn mean_prompt_len(&self) -> usize {
        self.total_prompt_len.checked_div(self.samples).unwrap_or(0)
    }

    /// Optimistic speedup estimate from the aggregate, or `None` when there is
    /// no timing signal yet. Assumes bandwidth-bound verify amortization
    /// (`verify_cost_multiple == 1.0`); the policy uses
    /// [`Self::estimated_speedup_scaled`] with a backend-specific multiple.
    /// Retained for the no-signal unit test; production uses the scaled form.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn estimated_speedup(&self) -> Option<f64> {
        estimate_speedup(self.accepted_len(), self.verify_ms(), self.drafter_ms())
    }

    /// Speedup estimate scaled by a backend-specific verify-cost multiple
    /// (issue #638). `verify_cost_multiple == 1.0` reproduces
    /// [`Self::estimated_speedup`] exactly (Apple Silicon); a value `> 1.0`
    /// de-rates the estimate for hardware where a K-wide verify does not
    /// amortize to one classic forward. Since issue #736 this is the
    /// fallback used only when no classic-step probe measurement exists
    /// ([`Self::estimated_speedup_measured`] returns `None`).
    #[must_use]
    pub(crate) fn estimated_speedup_scaled(&self, verify_cost_multiple: f64) -> Option<f64> {
        estimate_speedup_scaled(
            self.accepted_len(),
            self.verify_ms(),
            self.drafter_ms(),
            verify_cost_multiple,
        )
    }

    /// Measured-cost speedup estimate (issue #736): tokens per round divided
    /// by the measured round-cost-to-classic-step ratio. `None` when no
    /// classic-step probe measurement or no speculative round exists yet;
    /// the caller then falls back to [`Self::estimated_speedup_scaled`].
    #[must_use]
    pub(crate) fn estimated_speedup_measured(&self) -> Option<f64> {
        let classic = self.classic_step_ms()?;
        estimate_speedup_measured(self.accepted_len(), self.round_cost_ms(), classic)
    }
}

// ── Pairing key + hardware label ──────────────────────────────────────────────

/// Identity of a (target, drafter, hardware, block_size) pairing. The persisted
/// hint is keyed on this; the file name is a hash so model basenames never have
/// to be filesystem-safe, and the readable fields are stored inside the file.
///
/// `block_size` (K) is included because acceptance length and verify latency
/// both depend on K: a verdict profiled at K=8 must not be reused at K=4 (or
/// vice versa). Changing `--draft-block-size` / `MLXCEL_DRAFT_BLOCK_SIZE`
/// therefore produces a different key and triggers a fresh profiling window.
/// See [`crate::cli::speculative_args::resolve_draft_block_size`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PolicyKey {
    target: String,
    drafter: String,
    hardware: String,
    block_size: u32,
}

impl PolicyKey {
    pub(crate) fn new(target: String, drafter: String, hardware: String, block_size: u32) -> Self {
        Self {
            target,
            drafter,
            hardware,
            block_size,
        }
    }

    /// Human-readable key (`target|drafter|hardware|K{block_size}`) for logs
    /// and the stored hint body.
    #[must_use]
    pub(crate) fn display(&self) -> String {
        format!(
            "{}|{}|{}|K{}",
            self.target, self.drafter, self.hardware, self.block_size
        )
    }

    /// Stable short hash used as the hint file stem.
    #[must_use]
    pub(crate) fn hash(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.display().as_bytes());
        let digest = hasher.finalize();
        // 16 hex chars (8 bytes) is ample to avoid collisions across the
        // handful of pairings a host ever profiles.
        digest[..8].iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// Coarse hardware-class label used as the `hardware` component of [`PolicyKey`].
///
/// Apple hosts keep the generation-plus-core spelling, e.g. `"M5-16c"` /
/// `"M1-20c"`. That form is the #165 discriminator (M1 Max vs M1 Ultra) and is
/// byte-stable so existing Apple profiles keep loading.
///
/// Non-Apple hosts used to collapse to `"Unknown-0c"` (`silicon_gen` is
/// `Unknown` and `gpu_core_count` is 0 on every CUDA and ROCm host), so a
/// verdict profiled on one backend was loaded on the other. The label now
/// prefixes the GPU backend (`cuda` / `rocm`) and, when the backend publishes
/// one, the device architecture, e.g. `"cuda-Unknown-0c"` /
/// `"rocm-gfx1151-Unknown-0c"` (issue #1887).
///
/// Hint files written under the old `"Unknown-0c"` spelling are not migrated.
/// The stored `hardware` field is the ambiguous string and records no vendor,
/// so any mapping would be a guess, and a wrong guess reuses a cross-vendor
/// verdict. A new spelling hashes to a different path, [`PolicyStore::load`]
/// returns `None`, and the host re-profiles once. Orphaned files are left in
/// the cache directory; sweeping them is not a load-path side effect.
#[must_use]
pub(crate) fn hardware_label() -> String {
    hardware_label_for(mlxcel_core::hardware::get_hardware())
}

/// Test seam: same spelling as [`hardware_label`], driven by injected
/// capabilities so a CUDA-vs-ROCm key split can be asserted on every backend.
#[must_use]
pub(crate) fn hardware_label_for(hw: &mlxcel_core::hardware::HardwareCapabilities) -> String {
    let class = format!("{}-{}c", hw.silicon_gen, hw.gpu_core_count);
    // Generation detection can fail on Apple hosts (or a future chip).
    // Preserve their persisted spelling based on vendor, not generation.
    if hw.vendor == mlxcel_core::hardware::GpuVendor::Apple {
        return class;
    }
    // Backend tags rather than `GpuVendor` Debug names: the cache key is a
    // host/backend identity (CUDA vs ROCm), which is what #1887 splits.
    // `GpuVendor` is `#[non_exhaustive]`; an unnamed vendor still needs its
    // own prefix, so the wildcard is `unknown` rather than a panic.
    let backend = match hw.vendor {
        mlxcel_core::hardware::GpuVendor::Nvidia => "cuda",
        mlxcel_core::hardware::GpuVendor::Amd => "rocm",
        mlxcel_core::hardware::GpuVendor::Apple => "metal",
        _ => "unknown",
    };
    match hw.device_architecture.as_deref() {
        Some(arch) if !arch.is_empty() => format!("{backend}-{arch}-{class}"),
        _ => format!("{backend}-{class}"),
    }
}

// ── Persisted hint ────────────────────────────────────────────────────────────

/// The enable/decline verdict as persisted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    Enable,
    Decline,
}

impl Verdict {
    #[must_use]
    pub fn from_run(run: bool) -> Self {
        if run {
            Verdict::Enable
        } else {
            Verdict::Decline
        }
    }

    #[must_use]
    pub fn runs(self) -> bool {
        matches!(self, Verdict::Enable)
    }
}

/// On-disk hint. Deliberately coarse: a verdict, the coarse acceptance rate,
/// and the sample count, plus the readable key fields for debuggability. No
/// prompt data, no token ids, nothing request-identifying.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PolicyHint {
    pub version: u32,
    pub target: String,
    pub drafter: String,
    pub hardware: String,
    /// Draft block size (K) profiled under. A hint is only loaded when the
    /// current K matches; changing block size re-profiles.
    pub block_size: u32,
    pub verdict: Verdict,
    /// Coarse measured acceptance rate, rounded to two decimals.
    pub acceptance_rate: f64,
    /// Qualifying samples behind the verdict.
    pub samples: usize,
    /// Whether the target's verify block ran the measured batched plan when
    /// the verdict settled (issue #3960). A hint is only reused when the
    /// current value matches; a different plan re-profiles.
    pub verify_batches_weight_reads: bool,
}

impl PolicyHint {
    fn new(
        key: &PolicyKey,
        verdict: Verdict,
        acceptance_rate: f64,
        samples: usize,
        verify_batches_weight_reads: bool,
    ) -> Self {
        Self {
            version: HINT_VERSION,
            target: key.target.clone(),
            drafter: key.drafter.clone(),
            hardware: key.hardware.clone(),
            block_size: key.block_size,
            verdict,
            // Round to two decimals so the persisted value stays coarse.
            acceptance_rate: (acceptance_rate * 100.0).round() / 100.0,
            samples,
            verify_batches_weight_reads,
        }
    }
}

// ── Persistence store ─────────────────────────────────────────────────────────

/// Reads and writes per-pairing hints. `dir == None` (no resolvable cache
/// root) makes persistence a silent no-op; the policy still works in-memory
/// for the session.
#[derive(Debug, Clone)]
pub(crate) struct PolicyStore {
    dir: Option<PathBuf>,
}

impl PolicyStore {
    /// Resolve the store under the mlxcel cache root
    /// (`${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/mtp-policy`).
    #[must_use]
    pub(crate) fn from_cache_root() -> Self {
        Self {
            dir: mlxcel_core::cache_root().map(|root| root.join(HINT_SUBDIR)),
        }
    }

    /// Construct a store rooted at an explicit directory (test injection).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_dir(dir: Option<PathBuf>) -> Self {
        Self { dir }
    }

    /// The store [`MtpPolicy::initialize`] hands a pairing: none for a
    /// known-slower verify (issue #4336) that `MLXCEL_ENABLE_MTP_B1` does
    /// not pin, which settles without restoring or writing a verdict, so a
    /// hint left by an earlier profiling run is not read (nor logged as
    /// loaded); the cache root otherwise.
    ///
    /// Used by: [`MtpPolicy::initialize`].
    #[must_use]
    pub(crate) fn for_pairing(
        verify_slower_than_decode: Option<&'static str>,
        force: Option<bool>,
    ) -> Self {
        if verify_slower_than_decode.is_some() && force.is_none() {
            Self { dir: None }
        } else {
            Self::from_cache_root()
        }
    }

    fn hint_file(&self, key: &PolicyKey) -> Option<PathBuf> {
        self.dir
            .as_ref()
            .map(|dir| dir.join(format!("{}.json", key.hash())))
    }

    /// Load a stored hint for `key`, or `None` when there is no usable hint
    /// (missing file, unreadable, unparseable, wrong version, key mismatch from
    /// a hash collision, or a block_size mismatch meaning the hint was profiled
    /// under a different K and must not be reused).
    #[must_use]
    pub(crate) fn load(&self, key: &PolicyKey) -> Option<PolicyHint> {
        let path = self.hint_file(key)?;
        let raw = std::fs::read_to_string(&path).ok()?;
        let hint: PolicyHint = serde_json::from_str(&raw).ok()?;
        if hint.version != HINT_VERSION
            || hint.target != key.target
            || hint.drafter != key.drafter
            || hint.hardware != key.hardware
            || hint.block_size != key.block_size
        {
            return None;
        }
        Some(hint)
    }

    /// Persist a hint. Best-effort: creates the directory, writes to a
    /// temporary file, and renames it into place (atomic on the same volume).
    /// One file per pairing, so concurrent writers for different pairings
    /// never contend. Returns the IO error for the caller to log; never
    /// panics. On rename failure the temporary file is cleaned up so no
    /// orphaned `.tmp.<pid>` files accumulate.
    pub(crate) fn save(&self, hint: &PolicyHint) -> std::io::Result<()> {
        let Some(dir) = self.dir.clone() else {
            return Ok(());
        };
        let key = PolicyKey::new(
            hint.target.clone(),
            hint.drafter.clone(),
            hint.hardware.clone(),
            hint.block_size,
        );
        let Some(path) = self.hint_file(&key) else {
            return Ok(());
        };
        std::fs::create_dir_all(&dir)?;
        let body = serde_json::to_string_pretty(hint)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let tmp = dir.join(format!("{}.json.tmp.{}", key.hash(), std::process::id()));
        std::fs::write(&tmp, body.as_bytes())?;
        if let Err(e) = std::fs::rename(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    }
}

// ── Environment overrides ─────────────────────────────────────────────────────

/// Values that read as "off" for the boolean env knobs, matching the existing
/// `mtp_b1_default` convention.
fn env_is_off(value: &str) -> bool {
    matches!(value, "0" | "false" | "FALSE" | "no" | "off")
}

/// Parse `MLXCEL_ENABLE_MTP_B1` into a manual force: `Some(true)` forces MTP
/// on, `Some(false)` forces it off, `None` leaves the decision adaptive.
#[must_use]
pub(crate) fn parse_force_override(value: Option<&str>) -> Option<bool> {
    value.map(|v| !env_is_off(v))
}

/// Whether the adaptive policy is enabled. Defaults on; `MLXCEL_MTP_ADAPTIVE`
/// set to an off value restores the pre-#333 pure-static gates.
#[must_use]
pub(crate) fn adaptive_enabled(value: Option<&str>) -> bool {
    value.map(|v| !env_is_off(v)).unwrap_or(true)
}

// ── Published policy view (issue #1257) ──────────────────────────────────────

/// Which state the adaptive MTP policy is in, as published through the
/// supported read interface (`GET /v1/internal/mtp-policy`, issue #1257).
///
/// [`Forced`](Self::Forced) is deliberately distinct from
/// [`Settled`](Self::Settled). An operator pin (`MLXCEL_ENABLE_MTP_B1`) is not
/// a measured verdict, and a consumer that rendered it as "this machine
/// measured MTP as worth it here" would be reporting something nobody
/// measured. Collapsing the two would make the interface lie in exactly the
/// case an operator is most likely to have forced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MtpPolicyStatus {
    /// No adaptive policy is running for this server. The companion
    /// [`MtpPolicyUnavailableReason`] says why.
    Unavailable,
    /// `MLXCEL_ENABLE_MTP_B1` pinned the decision, so nothing was profiled and
    /// there is no measured verdict.
    Forced,
    /// Still accumulating qualifying samples; no verdict yet.
    Profiling,
    /// A verdict is in effect, either settled in this process or loaded from a
    /// persisted hint.
    Settled,
    /// The runtime exactness probe declined the pairing
    /// (`models::speculative_exactness`), so the B=1 burst never dispatches
    /// and requests serve classic decode. Distinct from
    /// [`Profiling`](Self::Profiling) precisely so a vetoed pairing does not
    /// report a verdict as pending forever, which is the ambiguity #1257
    /// exists to remove, and distinct from [`Settled`](Self::Settled)
    /// because this policy measured nothing: the veto happened upstream of
    /// it (issue #1298).
    ExactnessDeclined,
}

impl MtpPolicyStatus {
    /// Stable lowercase snake_case wire label. Part of the endpoint contract:
    /// these strings are what a consumer matches on, so they only change with
    /// a schema-version bump.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unavailable => "unavailable",
            Self::Forced => "forced",
            Self::Profiling => "profiling",
            Self::Settled => "settled",
            Self::ExactnessDeclined => "exactness_declined",
        }
    }
}

/// Why no adaptive policy is running, for [`MtpPolicyStatus::Unavailable`].
///
/// The point of naming these separately is that "still profiling" must not be
/// indistinguishable from "nothing is configured": that ambiguity is the
/// failure issue #1257 exists to remove.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MtpPolicyUnavailableReason {
    /// The server has no MTP speculative dispatch (no drafter, or a different
    /// speculative kind), so there is no pairing to profile and the B=1 MTP
    /// burst never runs.
    NoMtpDispatch,
    /// `MLXCEL_MTP_ADAPTIVE` is off. The pre-#333 static per-hardware gate
    /// decides instead, and nothing is measured or persisted.
    AdaptiveDisabled,
    /// The server runs a DFlash-kind speculative dispatch (for example the
    /// Inkling 2 bundled DSpark drafter, issue #3374). The adaptive policy
    /// manages only the MTP burst, so nothing is profiled, but the pairing
    /// fields name the DFlash pairing and its exactness gate passed.
    DflashDispatch,
    /// No batch worker has published a policy state yet: the model is still
    /// loading. This is transient. Every worker variant publishes at
    /// startup, including the ones with no MTP path at all (the legacy
    /// single-sequence worker, the XLA worker), which publish
    /// [`MtpPolicyUnavailableReason::NoMtpDispatch`] immediately rather than
    /// leaving this reason as their steady state.
    WorkerNotReady,
}

impl MtpPolicyUnavailableReason {
    /// Stable lowercase snake_case wire label; see
    /// [`MtpPolicyStatus::as_str`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoMtpDispatch => "no_mtp_dispatch",
            Self::DflashDispatch => "dflash_dispatch",
            Self::AdaptiveDisabled => "adaptive_disabled",
            Self::WorkerNotReady => "worker_not_ready",
        }
    }
}

/// Point-in-time view of the adaptive MTP policy, published by the worker
/// thread into [`super::observability::BatchObservability`] and read back by
/// the `GET /v1/internal/mtp-policy` handler (issue #1257).
///
/// The pairing fields are `Option` because they only exist when a policy
/// exists; they are all `Some` for every status except
/// [`MtpPolicyStatus::Unavailable`], where only the `dflash_dispatch` reason
/// fills them. Everything the persisted hint carries is
/// here too, so a consumer reading this endpoint never needs the on-disk file.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MtpPolicySnapshot {
    /// Which state the policy is in.
    pub status: MtpPolicyStatus,
    /// Set only when `status` is [`MtpPolicyStatus::Unavailable`].
    pub reason: Option<MtpPolicyUnavailableReason>,
    /// The exactness probe's one-line reason when `status` is
    /// [`MtpPolicyStatus::ExactnessDeclined`]: the same sentence the
    /// boot-time WARN logs, so the endpoint and the log tell one story
    /// (issue #1298). Also set on a `settled` decline the policy reached
    /// without profiling because the target's verify block is known to cost
    /// more than classic decode on this backend (issue #4336); a measured
    /// verdict leaves it unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decline_detail: Option<String>,
    /// Target identity (the served model directory's basename).
    pub target: Option<String>,
    /// Drafter identity (the draft model directory's basename).
    pub drafter: Option<String>,
    /// Coarse hardware-class label, e.g. `"M5-16c"`.
    pub hardware: Option<String>,
    /// Draft block size (K) this pairing is keyed on.
    pub block_size: Option<u32>,
    /// Whether the B=1 MTP burst runs right now. `true` while profiling
    /// (profiling forces MTP on to collect the sample), so this is the live
    /// gate, not the verdict: read `verdict` for the settled answer.
    pub mtp_enabled: Option<bool>,
    /// The settled verdict, or `None` when there is not one yet (profiling,
    /// forced, or unavailable).
    pub verdict: Option<Verdict>,
    /// Coarse measured acceptance rate: the running value while profiling,
    /// the value behind the verdict once settled, `None` when nothing has
    /// been measured.
    pub acceptance_rate: Option<f64>,
    /// Qualifying samples accumulated so far, or behind the settled verdict.
    /// Zero when forced or unavailable, because neither measured anything.
    pub samples: usize,
    /// Qualifying samples a profiling window needs before it settles
    /// ([`PROFILE_SAMPLE_TARGET`]). Reported in every state so a consumer can
    /// render "2 of 4" without hard-coding the constant.
    pub samples_required: usize,
}

impl MtpPolicySnapshot {
    /// The "no adaptive policy here" view.
    ///
    /// `mtp_enabled` is whatever decides the B=1 burst in this server instead
    /// of the policy: `Some(false)` when there is no MTP dispatch at all, the
    /// static per-hardware gate's answer when the adaptive path is switched
    /// off, and `None` when nothing has resolved it yet.
    #[must_use]
    pub fn unavailable(reason: MtpPolicyUnavailableReason, mtp_enabled: Option<bool>) -> Self {
        Self {
            status: MtpPolicyStatus::Unavailable,
            reason: Some(reason),
            decline_detail: None,
            target: None,
            drafter: None,
            hardware: None,
            block_size: None,
            mtp_enabled,
            verdict: None,
            acceptance_rate: None,
            samples: 0,
            samples_required: PROFILE_SAMPLE_TARGET,
        }
    }

    /// The "exactness probe vetoed this pairing" view (issue #1298).
    ///
    /// Published instead of the attached policy's own snapshot when
    /// `mtp_capable_target` is false for the resolved MTP dispatch: the
    /// policy would otherwise report `profiling` forever, because the burst
    /// it waits to sample never dispatches. `mtp_enabled` is `false`, no
    /// verdict exists, and nothing was measured; `decline_detail` carries
    /// the probe's reason when the gate recorded one.
    #[must_use]
    pub fn exactness_declined(
        target: String,
        drafter: String,
        block_size: u32,
        decline_detail: Option<String>,
    ) -> Self {
        Self {
            status: MtpPolicyStatus::ExactnessDeclined,
            reason: None,
            decline_detail,
            target: Some(target),
            drafter: Some(drafter),
            hardware: Some(hardware_label()),
            block_size: Some(block_size),
            mtp_enabled: Some(false),
            verdict: None,
            acceptance_rate: None,
            samples: 0,
            samples_required: PROFILE_SAMPLE_TARGET,
        }
    }

    /// The "a DFlash pairing is served" view (issue #3374): `unavailable`
    /// with reason `dflash_dispatch`, because the adaptive policy manages only
    /// the MTP burst, and the pairing fields filled so a consumer can show
    /// which target and drafter are paired at which block width. A DFlash
    /// pairing whose exactness probe declined is published through
    /// [`Self::exactness_declined`] instead.
    #[must_use]
    pub fn dflash_dispatch(target: String, drafter: String, block_size: u32) -> Self {
        Self {
            target: Some(target),
            drafter: Some(drafter),
            hardware: Some(hardware_label()),
            block_size: Some(block_size),
            ..Self::unavailable(MtpPolicyUnavailableReason::DflashDispatch, Some(false))
        }
    }

    /// Qualifying samples still needed before the window settles, or `None`
    /// when the policy is not profiling (nothing is pending in that case, and
    /// reporting a countdown would invite a consumer to render one).
    #[must_use]
    pub fn samples_remaining(&self) -> Option<usize> {
        matches!(self.status, MtpPolicyStatus::Profiling)
            .then(|| self.samples_required.saturating_sub(self.samples))
    }
}

/// Why `model`'s MTP verify block is known to cost more than the tokens it
/// adds over classic decode on this backend, or `None` (issue #4336). Only a
/// Qwen4-Exp target answers: off Apple Silicon with dense non-expert
/// projections (the ModelOpt NVFP4 pack, see
/// `Qwen4ExpModel::mtp_verify_slower_than_decode` for what was measured).
/// The adaptive policy then declines without profiling and the static gate
/// declines too; `MLXCEL_ENABLE_MTP_B1=1` still forces the burst.
///
/// Used by: `BatchScheduler::with_mtp_policy`, `BatchScheduler::mtp_b1_should_run`.
pub(crate) fn mtp_verify_slower_than_decode(model: &crate::LoadedModel) -> Option<&'static str> {
    match model {
        crate::LoadedModel::Qwen4ExpVLM(vlm) => vlm.text_model.mtp_verify_slower_than_decode(),
        _ => None,
    }
}

/// The static B = 1 default ([`super::speculative_burst::mtp_b1_burst_enabled`])
/// with a known-slower verify (issue #4336) declining unless
/// `MLXCEL_ENABLE_MTP_B1` pins the burst on. This is the gate with the
/// adaptive policy off (`MLXCEL_MTP_ADAPTIVE=0`).
///
/// Used by: `BatchScheduler::mtp_b1_should_run`, `BatchScheduler::with_mtp_policy`.
pub(crate) fn static_b1_gate(
    env_override: Option<&str>,
    static_default: bool,
    verify_slower_than_decode: Option<&'static str>,
) -> bool {
    match parse_force_override(env_override) {
        Some(forced) => forced,
        None => static_default && verify_slower_than_decode.is_none(),
    }
}

// ── Stateful policy ───────────────────────────────────────────────────────────

/// Internal policy state machine.
#[derive(Debug, Clone)]
enum PolicyState {
    /// `MLXCEL_ENABLE_MTP_B1` pinned the decision; never profiles.
    Forced(bool),
    /// Profiling: force MTP on and accumulate until the window closes.
    Profiling(ProfileAccumulator),
    /// A verdict is in effect (from profiling or a loaded hint).
    ///
    /// The measurement behind the verdict rides along so the published
    /// snapshot (issue #1257) can report it without re-reading the hint file:
    /// `acceptance_rate` and `samples` come from the profiling window that
    /// settled it, or from the loaded hint when the verdict was restored.
    Settled {
        run: bool,
        acceptance_rate: f64,
        samples: usize,
    },
    /// The target's verify block is known to cost more than the tokens it
    /// adds over classic decode on this backend (issue #4336), so the burst
    /// is declined without profiling and nothing is persisted. Carries the
    /// reason the snapshot reports. `MLXCEL_ENABLE_MTP_B1` still forces.
    KnownSlower(&'static str),
}

/// Adaptive MTP enable/decline policy for one worker's (target, drafter,
/// hardware) pairing. Single-threaded: the scheduler owns it on the worker
/// thread, so it needs no locking. Consult [`Self::should_attempt_b1`] before
/// dispatching a B=1 MTP burst and feed [`Self::record_b1_sample`] afterward.
#[derive(Debug, Clone)]
pub(crate) struct MtpPolicy {
    key: PolicyKey,
    target_supports_batching: bool,
    /// The host's Apple GPU generation reduced to whether an affine-quantized
    /// projection at `M >= 2` runs as one wide pass (generation 15+). Feeds
    /// [`super::speculative_burst::mtp_b1_default`] when a profiling window
    /// comes out ambiguous; see that function for the measurements behind it.
    wide_quantized_projections: bool,
    /// Whether the target's verify block is proven to batch its dense
    /// projections and LM head (issue #3912), the per-family half of the
    /// static default (issue #3929); see
    /// [`super::speculative_burst::mtp_verify_batches_weight_reads`].
    verify_batches_weight_reads: bool,
    /// True on compute-bound (non-Apple-Silicon, e.g. CUDA / GB10) hardware,
    /// where a K-wide verify forward does not amortize to one classic decode
    /// forward. Drives the backend-specific verify-cost multiple (issue #638).
    compute_bound: bool,
    state: PolicyState,
    store: PolicyStore,
}

impl MtpPolicy {
    /// Build the policy for the current process.
    ///
    /// Returns `None` when the adaptive path is disabled
    /// (`MLXCEL_MTP_ADAPTIVE=0`); the caller then keeps the pre-#333 static
    /// gate. Reads `MLXCEL_ENABLE_MTP_B1` and `MLXCEL_MTP_ADAPTIVE` exactly
    /// once here, mirroring the env-caching pattern, so the per-request gate
    /// touches no environment.
    ///
    /// `block_size` is the resolved draft block size (K) for this pairing. It
    /// is part of the key so a verdict profiled at one K is never reused when K
    /// changes (acceptance length and verify latency both depend on K).
    ///
    /// `verify_batches_weight_reads` is the per-family half of the static
    /// default (issue #3929), read by the scheduler after the exactness gate
    /// has run at the served width. It is passed here, before the persisted
    /// hint is consulted, so a hint settled under a different value is
    /// discarded rather than restored (issue #3960).
    #[must_use]
    pub(crate) fn initialize(
        target_id: String,
        drafter_id: String,
        block_size: u32,
        target_supports_batching: bool,
        verify_batches_weight_reads: bool,
        verify_slower_than_decode: Option<&'static str>,
    ) -> Option<Self> {
        if !adaptive_enabled(std::env::var("MLXCEL_MTP_ADAPTIVE").ok().as_deref()) {
            return None;
        }
        let key = PolicyKey::new(target_id, drafter_id, hardware_label(), block_size);
        let hw = mlxcel_core::hardware::get_hardware();
        let wide_quantized_projections = hw.silicon_gen.wide_quantized_projections();
        // Compute-bound = non-Apple-Silicon (CUDA / GB10 / ROCm): the runtime
        // hardware probe reports `AppleSiliconGen::Unknown` off Apple GPUs. On
        // such hosts the K-wide verify does not amortize (issue #638), so the
        // policy de-rates its optimistic speedup estimate. Caveat: `parse_silicon_gen`
        // also maps Apple generations newer than the enumerated ones to
        // `Unknown`, so the "Apple byte-identical" guarantee is scoped to the
        // enumerated gens; extend the enum when a new Apple generation ships
        // (same staleness contract as `wide_quantized_projections`).
        let compute_bound = !hw.is_apple_silicon();
        let force = parse_force_override(std::env::var("MLXCEL_ENABLE_MTP_B1").ok().as_deref());
        let store = PolicyStore::for_pairing(verify_slower_than_decode, force);
        Some(
            Self::from_parts(
                key,
                target_supports_batching,
                wide_quantized_projections,
                verify_batches_weight_reads,
                compute_bound,
                force,
                store,
            )
            .with_verify_slower_than_decode(verify_slower_than_decode),
        )
    }

    /// Decline the burst up front when the target's verify block is known to
    /// cost more than the tokens it adds over classic decode (issue #4336,
    /// [`mtp_verify_slower_than_decode`]): no profiling window runs, so no
    /// request pays the slower path to rediscover it, a restored verdict is
    /// replaced and none is written ([`PolicyStore::for_pairing`] keeps
    /// [`Self::initialize`] from reading one). A forced policy
    /// (`MLXCEL_ENABLE_MTP_B1`) is left as it is.
    #[must_use]
    pub(crate) fn with_verify_slower_than_decode(mut self, reason: Option<&'static str>) -> Self {
        if let Some(reason) = reason
            && !matches!(self.state, PolicyState::Forced(_))
        {
            tracing::info!(
                "adaptive MTP policy: declining {} without profiling: {reason}; \
                 set MLXCEL_ENABLE_MTP_B1=1 to force the burst",
                self.key.display(),
            );
            self.state = PolicyState::KnownSlower(reason);
        }
        self
    }

    /// Assemble the policy from resolved parts (test seam: lets a test inject a
    /// store directory and pre-resolved env/hardware without touching the real
    /// cache or process environment).
    #[must_use]
    pub(crate) fn from_parts(
        key: PolicyKey,
        target_supports_batching: bool,
        wide_quantized_projections: bool,
        verify_batches_weight_reads: bool,
        compute_bound: bool,
        force: Option<bool>,
        store: PolicyStore,
    ) -> Self {
        let hint = store.load(&key).filter(|hint| {
            let same_plan = hint.verify_batches_weight_reads == verify_batches_weight_reads;
            if !same_plan && force.is_none() {
                tracing::info!(
                    "adaptive MTP policy: ignoring persisted verdict {:?} for {}: it was \
                     settled with verify_batches_weight_reads={}, now {}; re-profiling",
                    hint.verdict,
                    key.display(),
                    hint.verify_batches_weight_reads,
                    verify_batches_weight_reads,
                );
            }
            same_plan
        });
        let state = if let Some(forced) = force {
            PolicyState::Forced(forced)
        } else if let Some(hint) = hint {
            tracing::info!(
                "adaptive MTP policy: loaded persisted verdict {:?} (acceptance≈{:.2}) for {}",
                hint.verdict,
                hint.acceptance_rate,
                key.display(),
            );
            PolicyState::Settled {
                run: hint.verdict.runs(),
                acceptance_rate: hint.acceptance_rate,
                samples: hint.samples,
            }
        } else {
            PolicyState::Profiling(ProfileAccumulator::default())
        };
        Self {
            key,
            target_supports_batching,
            wide_quantized_projections,
            verify_batches_weight_reads,
            compute_bound,
            state,
            store,
        }
    }

    /// Backend-specific verify-cost multiple for the FALLBACK speedup
    /// estimate (issue #638), used only when the profiling window collected
    /// no classic-step probe measurement (issue #736). `1.0` on
    /// bandwidth-bound Apple Silicon (the K-wide verify amortizes to one
    /// classic forward). `sqrt(K)` on non-Apple hosts, a shape heuristic
    /// calibrated against the pre-#725 per-row-qmv verify; it is known to be
    /// wrong in both directions across kernel eras (it under-costed the
    /// pre-#725 linear-in-K verify and over-costs the post-#725 multirow
    /// verify), which is exactly why the measured estimator replaced it as
    /// the primary path.
    #[must_use]
    fn verify_cost_multiple(&self) -> f64 {
        if self.compute_bound {
            (self.key.block_size as f64).max(1.0).sqrt()
        } else {
            1.0
        }
    }

    /// Classic-step probe rounds the burst should run for the next request
    /// (issue #736): a few per burst while profiling, zero once forced or
    /// settled, so the steady state carries no probe cost.
    #[must_use]
    pub(crate) fn profile_probe_rounds(&self) -> usize {
        match &self.state {
            PolicyState::Profiling(_) => PROFILE_PROBE_ROUNDS_PER_BURST,
            PolicyState::Forced(_) | PolicyState::Settled { .. } | PolicyState::KnownSlower(_) => 0,
        }
    }

    /// The static per-hardware default ([`super::speculative_burst::mtp_b1_default`]
    /// with no env override) used to resolve an ambiguous profile.
    #[must_use]
    fn static_default(&self) -> bool {
        super::speculative_burst::mtp_b1_default(
            None,
            self.target_supports_batching,
            self.wide_quantized_projections,
            self.verify_batches_weight_reads,
        )
    }

    /// Whether to run the B=1 MTP burst for the next request.
    ///
    /// - `Forced(b)` → `b`.
    /// - `Profiling` → `true` (force MTP on to collect a sample; this is what
    ///   lets the policy discover a pairing the static gate would decline).
    /// - `Settled(b)` → `b`.
    ///
    /// This is a pure read with no allocation or IO, so once the verdict has
    /// settled there is no per-request (and certainly no per-token) overhead
    /// beyond the match.
    #[must_use]
    pub(crate) fn should_attempt_b1(&self) -> bool {
        match &self.state {
            PolicyState::Forced(run) => *run,
            PolicyState::Profiling(_) => true,
            PolicyState::Settled { run, .. } => *run,
            PolicyState::KnownSlower(_) => false,
        }
    }

    /// Whether the policy has finished profiling (forced or settled). Once true,
    /// [`Self::record_b1_sample`] is a no-op. Test/diagnostic accessor.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_settled(&self) -> bool {
        !matches!(self.state, PolicyState::Profiling(_))
    }

    /// Whether the policy is still accumulating samples.
    ///
    /// The scheduler uses this to republish the snapshot (issue #1257) only
    /// while the state can still change: once forced or settled the published
    /// view is fixed, so the steady state pays nothing.
    #[must_use]
    pub(crate) fn is_profiling(&self) -> bool {
        matches!(self.state, PolicyState::Profiling(_))
    }

    /// Point-in-time view of the policy for the supported read interface
    /// (issue #1257).
    ///
    /// Cheap but not free (it clones the three key strings), so the caller
    /// publishes it at state transitions rather than per request, and never
    /// per token. See [`MtpPolicySnapshot`] for what each state reports.
    #[must_use]
    pub(crate) fn snapshot(&self) -> MtpPolicySnapshot {
        let (status, mtp_enabled, verdict, acceptance_rate, samples) = match &self.state {
            // A pin measured nothing, so it reports no verdict, no acceptance
            // rate, and no samples. `mtp_enabled` is still the truth about
            // whether the burst runs.
            PolicyState::Forced(run) => (MtpPolicyStatus::Forced, *run, None, None, 0),
            // Profiling forces MTP on to collect the sample, so the live gate
            // is `true` even though no verdict exists yet. The acceptance rate
            // is the running partial measurement, absent until a qualifying
            // sample has landed.
            PolicyState::Profiling(acc) => (
                MtpPolicyStatus::Profiling,
                true,
                None,
                (acc.samples() > 0).then(|| acc.acceptance_rate()),
                acc.samples(),
            ),
            PolicyState::Settled {
                run,
                acceptance_rate,
                samples,
            } => (
                MtpPolicyStatus::Settled,
                *run,
                Some(Verdict::from_run(*run)),
                Some(*acceptance_rate),
                *samples,
            ),
            // A known-slower verify (issue #4336) is a decline verdict that
            // nothing measured in this process: no acceptance, no samples.
            PolicyState::KnownSlower(_) => (
                MtpPolicyStatus::Settled,
                false,
                Some(Verdict::Decline),
                None,
                0,
            ),
        };
        let decline_detail = match &self.state {
            PolicyState::KnownSlower(reason) => Some((*reason).to_string()),
            _ => None,
        };
        MtpPolicySnapshot {
            status,
            reason: None,
            decline_detail,
            target: Some(self.key.target.clone()),
            drafter: Some(self.key.drafter.clone()),
            hardware: Some(self.key.hardware.clone()),
            block_size: Some(self.key.block_size),
            mtp_enabled: Some(mtp_enabled),
            verdict,
            acceptance_rate,
            samples,
            samples_required: PROFILE_SAMPLE_TARGET,
        }
    }

    /// Record one completed B=1 burst's profile. Folds the sample into the
    /// accumulator while profiling and, once [`PROFILE_SAMPLE_TARGET`]
    /// qualifying samples are in, settles the verdict and persists the coarse
    /// hint. A no-op in the forced/settled states, so this never runs once the
    /// decision is fixed.
    pub(crate) fn record_b1_sample(&mut self, profile: MtpBurstProfile) {
        // Resolve the backend-scaled verify-cost multiple of the FALLBACK
        // estimator before borrowing `self.state` mutably below (issue #638).
        // The primary estimator is the measured-cost one (issue #736); the
        // fallback only applies when the window collected no classic-step
        // probe measurement.
        let verify_cost_multiple = self.verify_cost_multiple();
        let PolicyState::Profiling(acc) = &mut self.state else {
            return;
        };
        acc.add(&profile);
        if acc.samples() < PROFILE_SAMPLE_TARGET {
            return;
        }
        // Read everything off the accumulator first so its borrow of
        // `self.state` ends before we touch other `self` fields or reassign
        // the state below.
        //
        // Estimator preference (issue #736): the measured-cost estimate
        // (tokens per round over the measured round-cost-to-classic-step
        // ratio) makes no assumption about verify amortization, so it is
        // correct across backends and kernel eras. The shape-heuristic
        // fallback only fires when no probe measurement exists.
        let measured = acc.estimated_speedup_measured();
        let speedup = measured.or_else(|| acc.estimated_speedup_scaled(verify_cost_multiple));
        let estimator = if measured.is_some() {
            "measured"
        } else {
            "heuristic-fallback"
        };
        let acceptance_rate = acc.acceptance_rate();
        let samples = acc.samples();
        let accepted_len = acc.accepted_len();
        let drafter_ms = acc.drafter_ms();
        let verify_ms = acc.verify_ms();
        let overhead_ms = acc.overhead_ms();
        let classic_step_ms = acc.classic_step_ms();
        let max_batch_size = acc.max_batch_size();
        let max_prompt_len = acc.max_prompt_len();
        let mean_prompt_len = acc.mean_prompt_len();
        let zone = speedup.map(classify_speedup);
        let static_default = self.static_default();
        let run = resolve_verdict(zone, static_default);
        tracing::info!(
            "adaptive MTP policy: settled verdict {} for {} after {} samples \
             (accepted_len={:.2}, drafter_ms={:.2}, verify_ms={:.2}, overhead_ms={:.2}, \
             classic_step_ms={}, acceptance≈{:.2}, est_speedup={} [{}], zone={:?}, \
             static_default={}, max_batch={}, prompt_len mean={}/max={})",
            if run { "ENABLE" } else { "DECLINE" },
            self.key.display(),
            samples,
            accepted_len,
            drafter_ms,
            verify_ms,
            overhead_ms,
            classic_step_ms
                .map(|c| format!("{c:.2}"))
                .unwrap_or_else(|| "n/a".to_string()),
            acceptance_rate,
            speedup
                .map(|s| format!("{s:.2}"))
                .unwrap_or_else(|| "n/a".to_string()),
            estimator,
            zone,
            static_default,
            max_batch_size,
            mean_prompt_len,
            max_prompt_len,
        );
        let hint = PolicyHint::new(
            &self.key,
            Verdict::from_run(run),
            acceptance_rate,
            samples,
            self.verify_batches_weight_reads,
        );
        if let Err(e) = self.store.save(&hint) {
            tracing::warn!(
                "adaptive MTP policy: failed to persist verdict for {}: {e}; \
                 keeping it in memory for this session",
                self.key.display(),
            );
        }
        // Publish the same rounded acceptance rate the hint file carries, so
        // the endpoint (issue #1257) and the persisted hint never disagree by
        // a rounding step for a consumer comparing the two.
        self.state = PolicyState::Settled {
            run,
            acceptance_rate: hint.acceptance_rate,
            samples: hint.samples,
        };
    }
}

#[cfg(test)]
#[path = "mtp_policy_tests.rs"]
mod tests;
