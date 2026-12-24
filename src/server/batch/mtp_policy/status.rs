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

//! The published adaptive MTP policy view (issue #1257): the status, the
//! unavailable reason, and the snapshot `GET /v1/internal/mtp-policy` serves.

use super::*;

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
/// thread into [`crate::server::batch::observability::BatchObservability`] and read back by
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
