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

//! Runtime block-vs-chain exactness gate for MTP speculative decoding.
//!
//! ## Why this exists
//!
//! MTP's temperature-0 contract is that a `T = K` verify block emits the
//! same tokens as `K` single-token decode steps. Issue #1165 shipped a
//! static gate for that contract: Metal available, plus a gated-delta
//! geometry check. Both conditions are necessary and neither is
//! sufficient, because the contract also depends on **which MLX kernel a
//! quantized projection dispatches to at `M = K` versus `M = 1`**, and
//! that is decided per GPU generation, per quantization mode, per operand
//! size and per block width:
//!
//! - `use_qmv_wide` in
//!   [`mlx/backend/metal/quantized.cpp`](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/quantized.cpp)
//!   is `mode != "affine" || arch_gen >= 15`. When it holds, `M >= 2`
//!   takes `qmv_wide` while `M == 1` takes `qmv`, and the two reduce over
//!   K with different lane counts. Measured: an affine 4-bit projection is
//!   byte-equal below the batch limit on an M1 Ultra (generation 13) and
//!   diverges from `M = 2` on an M5 Max (generation 17+). An mxfp4
//!   projection diverges from `M = 2` on **both**, by 1 to 11 bytes of
//!   10240 rather than the 39% the affine row moves once it breaks.
//!   nvfp4 without a global scale takes the same split on every
//!   generation, so a row of an `M = 3` product differs from the `M = 1`
//!   product on an M3 Ultra and matches it once `qmv_wide` is off (issue
//!   #4109; `nvfp4_vector_and_multi_row_paths_sum_rows_identically` in
//!   `mlxcel-core` pins the narrow state on Metal and the shipped kernels
//!   on CUDA).
//! - `get_qmv_batch_limit` decides where the matrix-matrix kernel takes
//!   over, and it is 10, 12, 18 or 32 depending on architecture size and
//!   generation, not one number. With both operands above 4096 it is 12
//!   on an M1 Ultra (`arch_size == 'd'`) and 10 on an M5 Max (the
//!   `default` branch), so a wide enough block forfeits byte-identity
//!   even on a generation whose `qmv` path is otherwise exact, and
//!   `--draft-block-size` is user-settable. This threshold is only
//!   observable where `use_qmv_wide` is false: from generation 15 the
//!   `M >= 2` split fires first and hides it.
//!
//! Encoding those rules on our side would be correct today and would go
//! stale the next time MLX retunes a threshold, which is the same failure
//! mode as the static gate this replaces. So the gate **measures** the
//! property on the loaded model instead of predicting it: run one verify
//! block and the equivalent single-token chain from the same state, and
//! compare the logits byte for byte.
//!
//! ## What a passing probe does and does not prove
//!
//! A diverging probe is conclusive: the arms provably differ, and no
//! amount of further sampling can make them agree.
//!
//! A passing probe is weaker than it first looks. Byte-equal logits do
//! not prove both arms took the same kernel: two *different* kernels can
//! still produce byte-identical output on a particular input when their
//! disagreement is small enough. Measured at op level on
//! 2026-08-17: mxfp4 group 32 at 5120 -> 5120 moves 1 to 11 bytes of
//! 10240 depending only on the operand draw, while the affine row at the
//! same shape moves about 39%. In that low-amplitude regime a single
//! input is a coin toss, and one M5 Max harness did read it as equal
//! before a seed sweep showed otherwise.
//!
//! So the probe compares several independent inputs
//! (`PROBE_DRAWS` in `models::qwen3_5`) and only reports equality when
//! every one of them agrees. Model-level amplification helps too: a
//! per-projection last-ulp difference propagates through 60-odd layers
//! before it reaches the logits, so the amplitude at the point of
//! comparison is far above the fragile regime. Neither argument is a
//! proof for every future input; together they are what this gate rests
//! on, and the failure they guard against is a false *pass*.
//!
//! ## Failure policy
//!
//! Fail closed. A model whose probe diverges declines MTP and runs
//! classic decode, because a silent loss of byte-identity is worse than a
//! lost speedup. `MLXCEL_MTP_ALLOW_INEXACT=1` overrides that for
//! throughput research on hardware where MTP pays but the probe fails
//! (Apple GPU generation 15 and newer today); it is loud, and it is the
//! only way to opt out.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Outcome of one block-vs-chain probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockChainExactness {
    /// Every verify position was byte-identical to its single-token step.
    Equal,
    /// At least one position differed. Carries the first one.
    Diverges {
        /// Zero-based position inside the verify block, or, for a probe
        /// that walks several blocks (Qwen 3.5's CUDA long draw), inside
        /// the walk.
        position: usize,
        /// Bytes that differ at that position.
        differing_bytes: usize,
        /// Bytes compared at that position (one row of logits).
        total_bytes: usize,
    },
    /// A failing startup probe rerun with operation capture identified where
    /// the block first departed from the single-token chain.
    Localized {
        verdict: Box<BlockChainExactness>,
        location: String,
    },
    /// The probe could not run (no Metal device, degenerate block width).
    /// Treated as a decline, same as a divergence, so an un-runnable probe
    /// never reads as a pass.
    NotRun(&'static str),
}

impl BlockChainExactness {
    pub fn is_equal(&self) -> bool {
        matches!(self, Self::Equal)
    }

    /// One-line reason, for the decline log and the CLI error.
    /// Used by: Gemma 4 and Qwen 3.5 startup gates, scheduler health and CLI.
    pub fn reason(&self) -> String {
        match self {
            Self::Equal => "verify block is byte-identical to the single-token chain".to_string(),
            Self::Diverges {
                position,
                differing_bytes,
                total_bytes,
            } => format!(
                "verify block position {position} differs from the single-token \
                 chain in {differing_bytes} of {total_bytes} logit bytes"
            ),
            Self::Localized { verdict, location } => format!("{}; {location}", verdict.reason()),
            Self::NotRun(why) => format!("exactness probe did not run: {why}"),
        }
    }
}

/// Identity of a probe result, so one process can hold verdicts for more
/// than one block width (the offline CLI can be re-run in-process by
/// tests) without re-measuring.
///
/// The model discriminator is coarse. The family is part of it (#4401): two
/// targets of different architectures can share a hidden size, layer count
/// and width, and the cache is process-wide, so dimensions alone could hand
/// one target the other's memoized verdict. Nothing in the key identifies
/// the weights, though, so two checkpoints of one family with equal
/// dimensions, such as a 4-bit and a bf16 export, still share a verdict
/// although their quantized-matmul kernels differ. A single-model server
/// loads one target. Router mode (`--models-dir` or `--models-preset` with
/// `--model-draft`) can load both, at once or one after another, and the
/// second then reuses the first's verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProbeKey {
    /// The target's architecture family.
    pub family: ProbeFamily,
    pub block_size: u32,
    pub hidden_size: u32,
    pub num_hidden_layers: u32,
}

/// The architecture family of a [`ProbeKey`], one variant per target that
/// runs the block-versus-chain gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProbeFamily {
    Gemma4,
    Glm4MoeLite,
    Inkling,
    Inkling2,
    Laguna,
    Lfm2,
    Llama,
    Mellum,
    MuseGlimmer,
    NemotronH,
    Qwen3,
    Qwen35,
    Qwen4Exp,
    Raon1Mini,
}

/// `MLXCEL_MTP_ALLOW_INEXACT`: engage MTP even when the probe says the
/// verify block is not byte-identical to classic decode.
///
/// Read once per process, mirroring the other `MLXCEL_*` switches. Off by
/// default: the exactness contract is the reason the gate exists.
pub fn allow_inexact() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("MLXCEL_MTP_ALLOW_INEXACT")
            .map(|v| {
                let v = v.trim().to_ascii_lowercase();
                matches!(v.as_str(), "1" | "true" | "yes" | "on")
            })
            .unwrap_or(false)
    })
}

/// Memoized outcome of one gate run: the decision, plus the decline reason
/// when there was one, so observability surfaces can say why MTP is not
/// running without re-probing (issue #1298).
#[derive(Debug, Clone)]
struct CachedDecision {
    decision: bool,
    decline_reason: Option<String>,
}

fn verdict_cache() -> &'static Mutex<HashMap<ProbeKey, CachedDecision>> {
    static CACHE: OnceLock<Mutex<HashMap<ProbeKey, CachedDecision>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The memoized gate decision for `key`, without running a probe: `None`
/// when no gate run (or test seed) has recorded one yet. The decision
/// already folds in the `qmv_wide` retry and `MLXCEL_MTP_ALLOW_INEXACT`,
/// exactly as [`mtp_exactness_gate`] returned it.
///
/// Used by: the request-time batched DFlash width lookup, which must never
/// probe on the model worker while requests wait (issue #4172), and the
/// Qwen4-Exp DFlash target's `b1_exact_widths`, which logs a failing
/// narrower width once, on its first probe (issue #4400).
pub fn cached_exactness_verdict(key: ProbeKey) -> Option<bool> {
    verdict_cache()
        .lock()
        .ok()?
        .get(&key)
        .map(|cached| cached.decision)
}

/// Record `decision` as the memoized gate outcome for `key`, bypassing the
/// probe, the `qmv_wide` retry, `MLXCEL_MTP_ALLOW_INEXACT` and the logging,
/// so a test can make a model's exactness gate answer either way without
/// touching process-wide kernel switches.
///
/// Used by: the server DFlash burst and routing tests (#2442).
#[cfg(test)]
pub(crate) fn seed_decision_for_test(key: ProbeKey, decision: bool) {
    let decline_reason = (!decision).then(|| "seeded by a test".to_string());
    verdict_cache().lock().expect("verdict cache").insert(
        key,
        CachedDecision {
            decision,
            decline_reason,
        },
    );
}

/// The one-line reason the gate declined MTP at `block_size`, when it did.
///
/// Keyed by block width alone, unlike [`ProbeKey`]: a single-model server
/// serves one target, so the width is the only discriminator its consumer
/// has, or needs. A router-mode process can hold verdicts for several loaded
/// targets, and there this may return another target's reason at the same
/// width. `None` when no gate run at that width has declined, including when
/// the probe has not run at all.
///
/// Used by: the scheduler's `/v1/internal/mtp-policy` publish (issue #1298).
pub fn decline_reason(block_size: u32) -> Option<String> {
    let cache = verdict_cache().lock().ok()?;
    cache
        .iter()
        .find(|(key, cached)| key.block_size == block_size && cached.decline_reason.is_some())
        .and_then(|(_, cached)| cached.decline_reason.clone())
}

/// Whether MTP may engage for `key`, running `probe` at most once per key.
///
/// `probe` is only invoked on a cache miss, so the measurement cost (two
/// short prefills plus `K + 1` forwards; measured 4.9 s for the first
/// call and 1.3 s for a later one on a 27B target on an M1 Ultra, the
/// difference being MLX's one-time kernel compilation) is paid once per
/// process and never on the request path after that. The decision, not the raw verdict, is what gets cached: with
/// `MLXCEL_MTP_ALLOW_INEXACT` set a diverging probe still returns `true`,
/// and the log line says so.
/// Whether the operator pinned `MLXCEL_QMV_WIDE` themselves.
///
/// An explicit setting wins over the gate's own retry: someone who asked for
/// a kernel selection gets it, and finds out from the decline message that
/// the contract was unreachable under it, rather than silently getting the
/// other one.
fn qmv_wide_pinned_by_operator() -> bool {
    static PINNED: OnceLock<bool> = OnceLock::new();
    *PINNED.get_or_init(|| std::env::var("MLXCEL_QMV_WIDE").is_ok())
}

/// The `qmv_wide` switch, indirected so the gate's control flow is testable
/// without touching a process-wide kernel selection.
///
/// Under `cfg(test)` this is a thread-local, so a test that drives the retry
/// cannot perturb the numeric tests libtest runs beside it. That matters here:
/// turning the switch off makes concurrent block-vs-chain comparisons *more*
/// exact, so a leaked toggle would flip unrelated known-failing tests to
/// passing at random and cost the suite its determinism. The live path is
/// covered by the CLI runs recorded on #1187, not by these unit tests.
#[cfg(not(test))]
fn qmv_wide_switch_get() -> bool {
    mlxcel_core::qmv_wide_enabled()
}

#[cfg(not(test))]
fn qmv_wide_switch_set(enabled: bool) {
    mlxcel_core::set_qmv_wide(enabled);
}

/// Whether flipping `qmv_wide` can change the kernel at all on this process.
///
/// `qmv_wide` is a Metal kernel; a build or host without the Metal backend
/// ignores [`mlxcel_core::set_qmv_wide`] and reports it as enabled. Retrying
/// there re-runs the whole probe for an identical verdict and then logs
/// "disabling qmv_wide did not make it exact either", which reads as if the
/// lever had been tried when it never existed (measured on GB10 / CUDA with
/// Gemma 4 31B: same divergence, one extra probe).
#[cfg(not(test))]
fn qmv_wide_retry_applicable() -> bool {
    mlxcel_core::metal_is_available()
}

#[cfg(test)]
fn qmv_wide_retry_applicable() -> bool {
    TEST_QMV_WIDE_APPLICABLE.with(|c| c.get())
}

#[cfg(test)]
thread_local! {
    static TEST_QMV_WIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    static TEST_QMV_WIDE_APPLICABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

#[cfg(test)]
fn qmv_wide_switch_get() -> bool {
    TEST_QMV_WIDE.with(|c| c.get())
}

#[cfg(test)]
fn qmv_wide_switch_set(enabled: bool) {
    TEST_QMV_WIDE.with(|c| c.set(enabled));
}

/// Re-probe with `qmv_wide` disabled, keeping it off when that is what makes
/// the block byte-identical.
///
/// `qmv_wide` is MLX's faster kernel for `M >= 2` quantized matmuls on Apple
/// GPU generation 15 and later, and it reduces along K in a different order
/// than the `qmv` that `M == 1` takes. That difference is the whole reason a
/// verify block stops matching the single-token chain on this hardware, so
/// turning it off is the one lever that buys the contract back without
/// giving up speculative decoding (#1187).
///
/// Returns the retry's own verdict, or `None` when the retry was skipped.
/// An exact retry leaves the switch off for the rest of the process. It is
/// deliberately not restored: it is a per-process kernel selection, the exact
/// arm stays correct for every other
/// caller, and re-enabling it would break the very block this gate just
/// approved. The cost is real and measured, about 17 to 20 percent on the
/// verify forward, so the log line says what was traded for what.
fn retry_without_qmv_wide<F>(
    key: ProbeKey,
    probe: &mut F,
    first: &BlockChainExactness,
) -> Option<BlockChainExactness>
where
    F: FnMut() -> BlockChainExactness,
{
    if !qmv_wide_retry_applicable() || qmv_wide_pinned_by_operator() || !qmv_wide_switch_get() {
        return None;
    }

    qmv_wide_switch_set(false);
    let retry = probe();
    if retry.is_equal() {
        // The costs were measured in #1188.
        tracing::info!(
            block_size = key.block_size,
            "MTP exactness probe failed under qmv_wide ({}) and passed without it. \
             Disabling qmv_wide for this process to keep the temperature-0 \
             byte-identity contract; the verify forward costs about 17 to 20 \
             percent more on the Qwen 3.5 family and about 23 percent on \
             Gemma 4. Set MLXCEL_QMV_WIDE=1 to pin the faster kernel \
             and decline MTP instead.",
            first.reason()
        );
    } else {
        qmv_wide_switch_set(true);
    }
    Some(retry)
}

/// Used by: declined policy snapshots and both ordinary/inexact warning logs.
/// Keep the retry's location and count separate from the initial wide verdict.
fn failed_probe_reason(
    verdict: &BlockChainExactness,
    retry: Option<&BlockChainExactness>,
    pinned: bool,
) -> String {
    match retry {
        Some(retry) => format!(
            "Initial probe: {}. Retry with qmv_wide disabled: {}.",
            verdict.reason(),
            retry.reason()
        ),
        None if pinned => format!(
            "{}. The qmv_wide retry was skipped because MLXCEL_QMV_WIDE is pinned.",
            verdict.reason()
        ),
        None => format!("{}.", verdict.reason()),
    }
}

pub fn mtp_exactness_gate<F>(key: ProbeKey, mut probe: F) -> bool
where
    F: FnMut() -> BlockChainExactness,
{
    if let Ok(cache) = verdict_cache().lock()
        && let Some(cached) = cache.get(&key)
    {
        return cached.decision;
    }

    let verdict = probe();
    let retried = if verdict.is_equal() {
        None
    } else {
        retry_without_qmv_wide(key, &mut probe, &verdict)
    };
    let exact = verdict.is_equal() || retried.as_ref().is_some_and(BlockChainExactness::is_equal);
    let decision = exact || allow_inexact();
    let failure_reason = (!exact)
        .then(|| failed_probe_reason(&verdict, retried.as_ref(), qmv_wide_pinned_by_operator()));
    // The policy endpoint and console must describe the same measured arms.
    let decline_reason = (!decision).then(|| failure_reason.clone().unwrap());

    if verdict.is_equal() {
        tracing::info!(
            block_size = key.block_size,
            "MTP exactness probe passed: {}",
            verdict.reason()
        );
    } else if exact {
        // The retry logged what it traded; nothing to add here.
    } else if decision {
        tracing::warn!(
            block_size = key.block_size,
            "MTP exactness probe FAILED but MLXCEL_MTP_ALLOW_INEXACT is set: {} \
             Temperature-0 speculative output will NOT be byte-identical to \
             classic decode on this host.",
            failure_reason.as_deref().unwrap()
        );
    } else {
        tracing::warn!(
            block_size = key.block_size,
            "Speculative drafting declined: {} Falling back to classic decode. Set \
             MLXCEL_MTP_ALLOW_INEXACT=1 to engage anyway and forfeit the \
             temperature-0 byte-identity contract.",
            failure_reason.as_deref().unwrap()
        );
    }

    if let Ok(mut cache) = verdict_cache().lock() {
        cache.insert(
            key,
            CachedDecision {
                decision,
                decline_reason,
            },
        );
    }
    decision
}

/// Compare one verify block's per-position logits against the
/// single-token chain's, both supplied as raw little-endian bytes.
///
/// Split out from the model-driving code so the comparison itself is
/// unit-testable without a Metal device or a checkpoint.
pub fn compare_block_against_chain(
    block_positions: &[Vec<u8>],
    chain_positions: &[Vec<u8>],
) -> BlockChainExactness {
    if block_positions.len() != chain_positions.len() {
        return BlockChainExactness::NotRun("arm lengths differ");
    }
    if block_positions.is_empty() {
        return BlockChainExactness::NotRun("no positions compared");
    }
    for (position, (block, chain)) in block_positions.iter().zip(chain_positions).enumerate() {
        if block.len() != chain.len() {
            return BlockChainExactness::NotRun("arm logit widths differ");
        }
        let differing_bytes = block.iter().zip(chain).filter(|(a, b)| a != b).count();
        if differing_bytes > 0 {
            return BlockChainExactness::Diverges {
                position,
                differing_bytes,
                total_bytes: block.len(),
            };
        }
    }
    BlockChainExactness::Equal
}

#[cfg(test)]
#[path = "speculative_exactness_tests.rs"]
mod speculative_exactness_tests;
