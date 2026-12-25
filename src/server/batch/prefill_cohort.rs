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

//! Cohort planning for batched prefill (#332).
//!
//! A collected prefill window can mix requests that the padded batched-prefill
//! path supports with requests that it does not. Historically one incompatible
//! request forced the *whole* window back to sequential prefill, wasting the
//! eligible concurrent work. This module turns that all-or-nothing decision
//! into a cohort split: the cold text requests that can share a single padded
//! forward pass are grouped into a batched cohort, while incompatible requests
//! (adopted prompt-cache prefixes, VLM / custom embeddings, length-incompatible
//! rows on equal-length-only models) are routed to the offset-aware
//! single-sequence path.
//!
//! The planner is a pure function over per-row classifications so its
//! correctness invariants can be pinned by unit tests without a real model:
//!
//! - **Order preserving.** Concatenating the members of the returned cohorts in
//!   order reproduces the input window order exactly. The window is drained in
//!   priority order (high lane, then normal, then low; FIFO within a lane), so
//!   preserving window order is exactly what keeps request priority / FIFO
//!   fairness intact across cohort boundaries.
//! - **Offset isolation.** A [`PrefillCohortKind::BatchedCold`] cohort contains
//!   only rows flagged `is_cold`, i.e. rows with a zero KV-history offset and no
//!   custom embeddings. The padded batched path assumes a zero cache offset for
//!   every row, so this guarantees it never receives an adopted-prefix row whose
//!   KV must resume at a non-zero offset.
//! - **Contiguity.** Cold rows batch only where they are *contiguous* in the
//!   window. A cold row separated from other cold rows by an incompatible row is
//!   prefilled sequentially rather than reordered into a distant batch, so the
//!   split never hoists a lower-priority request ahead of a higher-priority one.

/// How a contiguous group of prefill-window rows is executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillCohortKind {
    /// Two or more cold text rows (zero KV-history offset, no custom
    /// embeddings) that share a single padded batched-prefill forward pass.
    BatchedCold,
    /// Rows prefilled one at a time on the offset-aware single-sequence path:
    /// adopted prompt-cache prefixes, VLM / custom-embedding rows, isolated
    /// cold rows, and (on equal-length-only models) length-incompatible cold
    /// rows.
    Sequential,
}

/// A planned cohort: its execution kind and the window indices of its member
/// rows, in priority (window) order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PrefillCohort {
    pub kind: PrefillCohortKind,
    pub members: Vec<usize>,
}

/// Per-row inputs to [`plan_prefill_cohorts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefillRow {
    /// Eligible for the padded batched path: zero KV-history offset AND no
    /// custom / VLM embeddings. Adopted-prefix and embedding-bearing rows are
    /// not cold.
    pub is_cold: bool,
    /// Prompt length in tokens. Only consulted for equal-length-only models
    /// (`can_pad == false`), where a batched cohort must share one length.
    pub prompt_len: usize,
}

/// Partition a priority-ordered prefill window into execution cohorts.
///
/// `can_batch` is the model-level `supports_batched_prefill()` capability and
/// `can_pad` is `supports_padded_cohort_prefill()`. When `can_batch` is false the
/// model cannot batch any prefill, so the whole window is one sequential cohort.
///
/// See the module documentation for the order-preservation, offset-isolation,
/// and contiguity guarantees.
pub(crate) fn plan_prefill_cohorts(
    rows: &[PrefillRow],
    can_batch: bool,
    can_pad: bool,
) -> Vec<PrefillCohort> {
    let n = rows.len();
    if n == 0 {
        return Vec::new();
    }

    // Model cannot batch prefill at all: every row takes the single-sequence
    // path, in window order. This reproduces the pre-cohort fallback.
    if !can_batch {
        return vec![PrefillCohort {
            kind: PrefillCohortKind::Sequential,
            members: (0..n).collect(),
        }];
    }

    let mut cohorts: Vec<PrefillCohort> = Vec::new();
    // Incompatible (or isolated-cold) rows seen since the last flush, kept in
    // window order so the eventual Sequential cohort preserves priority.
    let mut pending_seq: Vec<usize> = Vec::new();
    let mut i = 0usize;
    while i < n {
        if !rows[i].is_cold {
            pending_seq.push(i);
            i += 1;
            continue;
        }

        // Maximal contiguous run of cold rows starting at `i`.
        let run_start = i;
        while i < n && rows[i].is_cold {
            i += 1;
        }
        let run: Vec<usize> = (run_start..i).collect();

        // A run batches only when it has at least two rows AND the model can
        // pad to a common length (or every row already shares one length, the
        // only case an equal-length-only model can batch). Otherwise every row
        // of the run falls through to the sequential path, in order.
        let run_batches = run.len() >= 2 && (can_pad || all_equal_len(rows, &run));
        if run_batches {
            flush_sequential(&mut cohorts, &mut pending_seq);
            cohorts.push(PrefillCohort {
                kind: PrefillCohortKind::BatchedCold,
                members: run,
            });
        } else {
            pending_seq.extend(run);
        }
    }
    flush_sequential(&mut cohorts, &mut pending_seq);
    cohorts
}

/// Whether every indexed row shares the same prompt length.
fn all_equal_len(rows: &[PrefillRow], idx: &[usize]) -> bool {
    match idx.first() {
        None => true,
        Some(&first) => {
            let len0 = rows[first].prompt_len;
            idx.iter().all(|&j| rows[j].prompt_len == len0)
        }
    }
}

/// Emit the accumulated sequential rows (if any) as one ordered cohort.
fn flush_sequential(cohorts: &mut Vec<PrefillCohort>, pending: &mut Vec<usize>) {
    if pending.is_empty() {
        return;
    }
    cohorts.push(PrefillCohort {
        kind: PrefillCohortKind::Sequential,
        members: std::mem::take(pending),
    });
}

// ---------------------------------------------------------------------------
// Batched-prefill token-budget cap (#715).
//
// `plan_prefill_cohorts` decides *which contiguous rows* may batch together;
// this cap decides *how many* of them a single drained window may hold so the
// padded batched transient stays bounded. The padded path (`run_padded_batched_prefill`)
// pads every row of a cohort to the window's longest prompt `L` and runs a
// `[B, L, hidden]` forward, plus a stacked `[B, L, L]` FP32 attention mask on
// families that need one. On those, left uncapped, `B` long prompts arriving together allocate an `O(B*L^2)` mask (four
// 8k prompts => a `[4, 8192, 8192]` FP32 mask ~= 1 GiB), a transient the serving
// path does not model in its steady-state KV budget and which aborts the process
// on OOM (an uncatchable MLX C++ throw). Bounding `B*L` (`rows * max_len`) to a
// token budget bounds both transients: the mask is `B*L^2 = (B*L)*L` elements,
// and for any window of `B >= 2` rows `L <= (B*L)/2`, so the mask stays within
// `budget^2 / 2` elements (`~budget^2` bytes at FP16, `~2*budget^2` at FP32). At
// the default budget of `2 * max_batch_prefill * min(prefill_chunk_size, 512)`
// (2 * 4 * 512 = 4096) that is at most ~34 MiB of FP32 mask, negligible beside
// model activation memory.
// ---------------------------------------------------------------------------

/// Whether a batched-prefill window that currently holds `count` rows padded to
/// `cur_max` tokens may admit one more row of `next_len` tokens without pushing
/// the padded window cost (`rows * max_len`) past `max_tokens`.
///
/// `max_tokens == 0` disables the cap (uncapped). The first row (`count == 0`)
/// is always admitted so a drain makes forward progress even for a head that
/// alone exceeds the budget; the scheduler's dispatch-time guard keeps such a
/// long head out of the batched path in the first place, so a taken window's
/// `max_len` is bounded by `max_tokens / 2`.
pub(crate) fn batched_window_admits(
    count: usize,
    cur_max: usize,
    next_len: usize,
    max_tokens: usize,
) -> bool {
    if max_tokens == 0 || count == 0 {
        return true;
    }
    let new_max = cur_max.max(next_len);
    count.saturating_add(1).saturating_mul(new_max) <= max_tokens
}

/// Whether a batched-prefill window whose head carries the runtime-LoRA scale
/// snapshot `head` may admit a row carrying `next` (issue #1439).
///
/// b10621's `can_batch_with` requires an equal adapter set, and mlxcel's
/// unfused path runs a padded batched forward under one set of shared scale
/// handles, so two snapshots in one window would serve both rows under
/// whichever was written last. `partitioned` is false when the server has no
/// runtime-LoRA state, where every row is trivially compatible and the
/// comparison is skipped entirely.
pub(crate) fn batched_window_admits_lora(
    partitioned: bool,
    head: Option<&std::sync::Arc<Vec<f32>>>,
    next: Option<&std::sync::Arc<Vec<f32>>>,
) -> bool {
    if !partitioned {
        return true;
    }
    match (head, next) {
        (Some(a), Some(b)) => **a == **b,
        (None, None) => true,
        _ => false,
    }
}

/// Return how many leading rows of `prompt_lens` (in dequeue order) a batched
/// prefill window may drain under the row-count cap `max_rows` and the
/// padded-token budget `max_tokens` (0 = uncapped). Always returns at least 1
/// when a row is available; see [`batched_window_admits`].
///
/// The scheduler drains incrementally via [`batched_window_admits`] (it peeks
/// one queued row at a time rather than materializing all lengths); this
/// aggregate form pins the same recurrence for the cap unit tests.
#[cfg(test)]
pub(crate) fn batched_prefill_window_len(
    prompt_lens: &[usize],
    max_rows: usize,
    max_tokens: usize,
) -> usize {
    let mut cur_max = 0usize;
    let mut take = 0usize;
    for (i, &len) in prompt_lens.iter().take(max_rows).enumerate() {
        if !batched_window_admits(i, cur_max, len, max_tokens) {
            break;
        }
        cur_max = cur_max.max(len);
        take = i + 1;
    }
    take
}

/// Per-row token basis of the derived batched-prefill budget: a row's share
/// never exceeds this, whatever the prefill chunk.
///
/// The budget used to scale with `--prefill-chunk-size` alone, which was 512
/// by default. ADR 0007 (#2170) moved the chunk default to 2048 for the
/// single-sequence TTFT it measured; scaling the batched budget with it would
/// have quadrupled the budget to 16384 and the worst-case cohort mask sixteen
/// times (`~2 * budget^2` bytes, ~34 MiB to ~512 MiB of FP32), and let two 8k
/// prompts batch unchunked where they spilled to the chunked path before. The
/// cap keeps the #715 bound where it was measured.
const BATCHED_PREFILL_ROW_TOKENS: usize = 512;

/// Derived default padded-token budget for a batched-prefill window when the
/// operator sets neither `--max-batch-prefill-tokens` nor
/// `MLXCEL_MAX_BATCH_PREFILL_TOKENS`:
/// `2 * max_batch_prefill * min(prefill_chunk_size, 512)`. Falls back to 512
/// tokens per row when chunking is disabled (`prefill_chunk_size == 0`); see
/// [`BATCHED_PREFILL_ROW_TOKENS`] for the cap.
///
/// The factor of 2 is headroom for padding slop: real "chunk-sized" prompts
/// (chat template plus a nominal 512-token body) land slightly OVER
/// `prefill_chunk_size`, and a budget of exactly `max_batch_prefill *
/// prefill_chunk_size` then spills the last row of the motivating short-prompt
/// batch, staggering prefill and doubling p95 TTFT (measured on M1 Ultra:
/// 4 x ~520-token prompts against a 2048 budget ran as a split window at p95
/// 6.6s vs 2.9s for one cohort). At the default `2 * 4 * 512 = 4096` the FP32
/// mask stays bounded by `~2 * budget^2` bytes = ~34 MiB, still negligible
/// next to model memory, while 4 x 8k prompts (~39k padded tokens) spill to
/// the chunked path exactly as before.
pub(crate) fn default_batched_prefill_token_budget(
    prefill_chunk_size: usize,
    max_batch_prefill: usize,
) -> usize {
    let per_row = if prefill_chunk_size == 0 {
        BATCHED_PREFILL_ROW_TOKENS
    } else {
        prefill_chunk_size.min(BATCHED_PREFILL_ROW_TOKENS)
    };
    max_batch_prefill
        .max(1)
        .saturating_mul(per_row)
        .saturating_mul(2)
}

/// The prefill caps an unconfigured server applies to a model that prefills
/// padded cohorts (`supports_batched_prefill` and
/// `supports_padded_cohort_prefill`): SGLang's per-forward limits on a large
/// GPU, no row cap below 64 and 16384 tokens (`max_prefill_tokens` and
/// `chunked_prefill_size`). A wave of concurrent prompts then prefills as one
/// forward and decode is not interrupted again until the next wave. On Gemma 4
/// 31B NVFP4 (B200) with the idle-wake admission window, c=8 512x128 went
/// from about 811 to 844.5 tok/s and 2048x128 from 211.6 to 388.5 tok/s;
/// c=1 was unchanged, and c=16 kept its throughput at a higher TTFT (Gemma 4
/// sm_100 report, Steps 80 and 81).
pub(crate) const COHORT_PREFILL_MAX_ROWS: usize = 64;
/// See [`COHORT_PREFILL_MAX_ROWS`].
pub(crate) const COHORT_PREFILL_MAX_TOKENS: usize = 16384;

/// `(max_batch_prefill, max_batch_prefill_tokens)` for the scheduler. The
/// operator's values are kept unless they are the defaults (`default_rows`
/// rows, no token cap, `MLXCEL_MAX_BATCH_PREFILL_TOKENS` unset) and the model
/// prefills padded cohorts, in which case the cohort caps apply.
/// `cohort_caps_env` is `MLXCEL_PREFILL_COHORT_CAPS`; `0` keeps the defaults.
/// An explicit `--max-batch-prefill` equal to the default is read as the
/// default; pass `--max-batch-prefill-tokens` to pin it.
///
/// Used by: the model worker's scheduler construction.
pub(crate) fn resolve_prefill_caps(
    max_batch_prefill: usize,
    max_batch_prefill_tokens: Option<usize>,
    default_rows: usize,
    tokens_env_set: bool,
    cohort_caps_env: Option<&str>,
    padded_cohorts: bool,
) -> (usize, Option<usize>) {
    let off = cohort_caps_env.is_some_and(|v| v.trim() == "0");
    if padded_cohorts
        && !off
        && max_batch_prefill == default_rows
        && max_batch_prefill_tokens.is_none()
        && !tokens_env_set
    {
        (COHORT_PREFILL_MAX_ROWS, Some(COHORT_PREFILL_MAX_TOKENS))
    } else {
        (max_batch_prefill, max_batch_prefill_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cohort_capable_models_get_the_cohort_caps_only_at_the_defaults() {
        let r = |rows, tokens, env_set, caps_env, padded| {
            resolve_prefill_caps(rows, tokens, 4, env_set, caps_env, padded)
        };
        assert_eq!(
            r(4, None, false, None, true),
            (COHORT_PREFILL_MAX_ROWS, Some(COHORT_PREFILL_MAX_TOKENS))
        );
        // A model without padded cohorts keeps the defaults.
        assert_eq!(r(4, None, false, None, false), (4, None));
        // Any operator setting wins.
        assert_eq!(r(8, None, false, None, true), (8, None));
        assert_eq!(r(4, Some(2048), false, None, true), (4, Some(2048)));
        assert_eq!(r(4, None, true, None, true), (4, None));
        assert_eq!(r(4, None, false, Some("0"), true), (4, None));
        assert_eq!(
            r(4, None, false, Some("1"), true),
            (COHORT_PREFILL_MAX_ROWS, Some(COHORT_PREFILL_MAX_TOKENS))
        );
    }

    /// Build a window from `(is_cold, prompt_len)` tuples.
    fn rows(spec: &[(bool, usize)]) -> Vec<PrefillRow> {
        spec.iter()
            .map(|&(is_cold, prompt_len)| PrefillRow {
                is_cold,
                prompt_len,
            })
            .collect()
    }

    /// Flatten the cohort plan back into the dispatch order of window indices.
    fn dispatch_order(cohorts: &[PrefillCohort]) -> Vec<usize> {
        cohorts
            .iter()
            .flat_map(|c| c.members.iter().copied())
            .collect()
    }

    /// Every plan must dispatch each input row exactly once, in the original
    /// window (priority) order. This is the fairness invariant: no row is
    /// dropped, duplicated, or hoisted past a row that preceded it.
    fn assert_order_preserved(rows: &[PrefillRow], cohorts: &[PrefillCohort]) {
        let order = dispatch_order(cohorts);
        let expected: Vec<usize> = (0..rows.len()).collect();
        assert_eq!(
            order, expected,
            "cohort dispatch order must equal window order (priority preserved)"
        );
    }

    /// A BatchedCold cohort must never contain a non-cold row. This is the
    /// cache-offset-correctness guarantee: the padded batched path only ever
    /// sees zero-offset rows, so an adopted prefix can never have its KV
    /// resumed at the wrong position by being folded into a batch.
    fn assert_batched_cohorts_are_cold(rows: &[PrefillRow], cohorts: &[PrefillCohort]) {
        for cohort in cohorts {
            if cohort.kind == PrefillCohortKind::BatchedCold {
                assert!(
                    cohort.members.len() >= 2,
                    "a BatchedCold cohort must hold at least two rows"
                );
                for &idx in &cohort.members {
                    assert!(
                        rows[idx].is_cold,
                        "row {idx} in a BatchedCold cohort must be cold (zero offset, no embeddings)"
                    );
                }
            }
        }
    }

    #[test]
    fn empty_window_yields_no_cohorts() {
        let plan = plan_prefill_cohorts(&[], true, true);
        assert!(plan.is_empty());
    }

    #[test]
    fn all_cold_window_forms_one_batched_cohort() {
        // No-regression: a window with no incompatible request batches exactly
        // as before (every row in one padded batched pass).
        let w = rows(&[(true, 10), (true, 20), (true, 30)]);
        let plan = plan_prefill_cohorts(&w, true, true);
        assert_eq!(
            plan,
            vec![PrefillCohort {
                kind: PrefillCohortKind::BatchedCold,
                members: vec![0, 1, 2],
            }]
        );
        assert_order_preserved(&w, &plan);
        assert_batched_cohorts_are_cold(&w, &plan);
    }

    #[test]
    fn all_incompatible_window_is_one_sequential_cohort() {
        // Every row adopted/VLM: each is handled on the single-sequence path,
        // in order. No batched cohort exists, but no row is lost.
        let w = rows(&[(false, 10), (false, 20), (false, 30)]);
        let plan = plan_prefill_cohorts(&w, true, true);
        assert_eq!(
            plan,
            vec![PrefillCohort {
                kind: PrefillCohortKind::Sequential,
                members: vec![0, 1, 2],
            }]
        );
        assert_order_preserved(&w, &plan);
        assert_batched_cohorts_are_cold(&w, &plan);
    }

    #[test]
    fn mixed_cold_and_adopted_splits_into_cohorts() {
        // The headline case: a window of cold rows followed by adopted-prefix
        // rows splits into a batched cold cohort and a sequential cohort. The
        // cold cohort runs batched even though the window contains incompatible
        // requests, and the batched cohort holds only cold rows.
        let w = rows(&[(true, 10), (true, 12), (false, 40), (false, 41)]);
        let plan = plan_prefill_cohorts(&w, true, true);
        assert_eq!(
            plan,
            vec![
                PrefillCohort {
                    kind: PrefillCohortKind::BatchedCold,
                    members: vec![0, 1],
                },
                PrefillCohort {
                    kind: PrefillCohortKind::Sequential,
                    members: vec![2, 3],
                },
            ]
        );
        assert_order_preserved(&w, &plan);
        assert_batched_cohorts_are_cold(&w, &plan);
    }

    #[test]
    fn adopted_prefix_before_cold_keeps_priority_order() {
        // A high-priority adopted row at the head must be dispatched before the
        // lower-priority cold rows that follow, so the sequential cohort comes
        // first in dispatch order.
        let w = rows(&[(false, 50), (true, 10), (true, 11)]);
        let plan = plan_prefill_cohorts(&w, true, true);
        assert_eq!(
            plan,
            vec![
                PrefillCohort {
                    kind: PrefillCohortKind::Sequential,
                    members: vec![0],
                },
                PrefillCohort {
                    kind: PrefillCohortKind::BatchedCold,
                    members: vec![1, 2],
                },
            ]
        );
        assert_order_preserved(&w, &plan);
        assert_batched_cohorts_are_cold(&w, &plan);
    }

    #[test]
    fn isolated_cold_row_between_incompatible_stays_sequential() {
        // A lone cold row surrounded by incompatible rows cannot batch without
        // reordering, so it joins the sequential cohort and order is preserved.
        let w = rows(&[(false, 50), (true, 10), (false, 60)]);
        let plan = plan_prefill_cohorts(&w, true, true);
        assert_eq!(
            plan,
            vec![PrefillCohort {
                kind: PrefillCohortKind::Sequential,
                members: vec![0, 1, 2],
            }]
        );
        assert_order_preserved(&w, &plan);
        assert_batched_cohorts_are_cold(&w, &plan);
    }

    #[test]
    fn two_separated_cold_runs_form_two_batches() {
        // Cold runs split by an incompatible row form independent batches; the
        // incompatible row is dispatched between them, preserving order.
        let w = rows(&[(true, 10), (true, 11), (false, 40), (true, 12), (true, 13)]);
        let plan = plan_prefill_cohorts(&w, true, true);
        assert_eq!(
            plan,
            vec![
                PrefillCohort {
                    kind: PrefillCohortKind::BatchedCold,
                    members: vec![0, 1],
                },
                PrefillCohort {
                    kind: PrefillCohortKind::Sequential,
                    members: vec![2],
                },
                PrefillCohort {
                    kind: PrefillCohortKind::BatchedCold,
                    members: vec![3, 4],
                },
            ]
        );
        assert_order_preserved(&w, &plan);
        assert_batched_cohorts_are_cold(&w, &plan);
    }

    #[test]
    fn single_cold_row_is_sequential_not_batched() {
        // A cold cohort of one has no batching benefit and takes the single
        // path (matching the pre-cohort single-request fast path).
        let w = rows(&[(true, 10)]);
        let plan = plan_prefill_cohorts(&w, true, true);
        assert_eq!(
            plan,
            vec![PrefillCohort {
                kind: PrefillCohortKind::Sequential,
                members: vec![0],
            }]
        );
        assert_order_preserved(&w, &plan);
    }

    #[test]
    fn model_without_batched_prefill_is_all_sequential() {
        // Even an all-cold window is fully sequential when the model does not
        // support batched prefill.
        let w = rows(&[(true, 10), (true, 20), (true, 30)]);
        let plan = plan_prefill_cohorts(&w, false, true);
        assert_eq!(
            plan,
            vec![PrefillCohort {
                kind: PrefillCohortKind::Sequential,
                members: vec![0, 1, 2],
            }]
        );
        assert_order_preserved(&w, &plan);
    }

    #[test]
    fn equal_length_only_model_batches_only_equal_lengths() {
        // can_pad == false (equal-length-only model). A run of equal lengths
        // batches; a run with mixed lengths falls back to sequential.
        let equal = rows(&[(true, 16), (true, 16), (true, 16)]);
        let plan_equal = plan_prefill_cohorts(&equal, true, false);
        assert_eq!(
            plan_equal,
            vec![PrefillCohort {
                kind: PrefillCohortKind::BatchedCold,
                members: vec![0, 1, 2],
            }]
        );
        assert_batched_cohorts_are_cold(&equal, &plan_equal);

        let mixed = rows(&[(true, 16), (true, 24)]);
        let plan_mixed = plan_prefill_cohorts(&mixed, true, false);
        assert_eq!(
            plan_mixed,
            vec![PrefillCohort {
                kind: PrefillCohortKind::Sequential,
                members: vec![0, 1],
            }]
        );
    }

    #[test]
    fn padded_model_batches_mixed_lengths() {
        // can_pad == true: mixed lengths still batch (the padded path pads to
        // the longest prompt). This is the qwen3 / llama3 path.
        let w = rows(&[(true, 16), (true, 24)]);
        let plan = plan_prefill_cohorts(&w, true, true);
        assert_eq!(
            plan,
            vec![PrefillCohort {
                kind: PrefillCohortKind::BatchedCold,
                members: vec![0, 1],
            }]
        );
        assert_batched_cohorts_are_cold(&w, &plan);
    }

    // --- #715: batched-prefill token-budget cap ---

    #[test]
    fn window_uncapped_takes_up_to_row_cap() {
        // budget == 0 disables the cap: the row-count cap is the only limit.
        assert_eq!(
            batched_prefill_window_len(&[8000, 8000, 8000, 8000], 4, 0),
            4
        );
        assert_eq!(batched_prefill_window_len(&[8000; 8], 4, 0), 4);
        assert_eq!(batched_prefill_window_len(&[], 4, 0), 0);
    }

    #[test]
    fn window_fits_within_budget() {
        // 4 short rows (4 * 500 = 2000) fit the default 2048-token budget.
        assert_eq!(
            batched_prefill_window_len(&[500, 500, 500, 500], 4, 2048),
            4
        );
    }

    #[test]
    fn window_spills_rows_past_budget() {
        // The 5th row would push the padded cost to 5 * 500 = 2500 > 2048, so
        // only the first four are drained; the rest spill to the next tick.
        assert_eq!(
            batched_prefill_window_len(&[500, 500, 500, 500, 500], 8, 2048),
            4
        );
    }

    #[test]
    fn window_boundary_is_inclusive() {
        // Exactly at the budget (4 * 512 = 2048) is admitted; one more spills.
        assert_eq!(
            batched_prefill_window_len(&[512, 512, 512, 512], 4, 2048),
            4
        );
        assert_eq!(
            batched_prefill_window_len(&[512, 512, 512, 512, 512], 8, 2048),
            4
        );
    }

    #[test]
    fn window_growing_max_len_recomputes_cost() {
        // The window pads to the running max, so a longer later row retroactively
        // raises the whole window's cost: [500, 1000, 1000] with budget 2048
        // admits the first two (2 * 1000 = 2000) but not the third
        // (3 * 1000 = 3000 > 2048).
        assert_eq!(batched_prefill_window_len(&[500, 1000, 1000], 4, 2048), 2);
    }

    #[test]
    fn window_long_head_always_makes_progress() {
        // Even a head longer than the whole budget is taken (the drain must make
        // progress); the second row is rejected. The scheduler's dispatch guard
        // normally routes such a head to the chunked single-sequence path before
        // this is ever reached.
        assert_eq!(batched_prefill_window_len(&[8000, 100], 4, 2048), 1);
        assert_eq!(batched_prefill_window_len(&[8000], 4, 2048), 1);
    }

    #[test]
    fn window_admits_predicate_edges() {
        // Head always admitted (progress); uncapped always admitted.
        assert!(batched_window_admits(0, 0, 999_999, 2048));
        assert!(batched_window_admits(3, 8000, 8000, 0));
        // Boundary: (count + 1) * max(cur, next) == budget is inclusive.
        assert!(batched_window_admits(3, 512, 512, 2048)); // 4 * 512 == 2048
        assert!(!batched_window_admits(4, 512, 512, 2048)); // 5 * 512 > 2048
        // A longer next row raises the window max: 2 * 1000 = 2000 still fits,
        // but 2 * 1100 = 2200 tips it over.
        assert!(batched_window_admits(1, 500, 1000, 2048));
        assert!(!batched_window_admits(1, 500, 1100, 2048));
    }

    #[test]
    fn default_budget_scales_with_batch_and_chunk() {
        // Default = 2 * max_batch_prefill * prefill_chunk_size (the #714
        // defaults yield 2 * 4 * 512 = 4096); the 2x headroom keeps a full
        // batch of slightly-over-chunk-sized prompts in one window.
        assert_eq!(default_batched_prefill_token_budget(512, 4), 4096);
        // Chunking disabled falls back to 512 tokens per row.
        assert_eq!(default_batched_prefill_token_budget(0, 4), 4096);
        assert_eq!(default_batched_prefill_token_budget(256, 8), 4096);
        assert_eq!(default_batched_prefill_token_budget(512, 1), 1024);
        // The ADR 0007 chunk default (2048) and any larger chunk keep the
        // 512-per-row basis, so the shipped budget stays 4096 (#2170).
        assert_eq!(default_batched_prefill_token_budget(2048, 4), 4096);
        assert_eq!(default_batched_prefill_token_budget(8192, 4), 4096);
        assert_eq!(
            default_batched_prefill_token_budget(
                mlxcel_core::prefill_plan::DEFAULT_PREFILL_CHUNK,
                4
            ),
            4096
        );
    }

    // ── Runtime-LoRA window partitioning (#1439) ────────────────────────────

    fn snap(values: &[f32]) -> std::sync::Arc<Vec<f32>> {
        std::sync::Arc::new(values.to_vec())
    }

    /// Without runtime-LoRA state every row is compatible, so the comparison
    /// never runs and the pre-#1439 window behavior is unchanged.
    #[test]
    fn unpartitioned_window_admits_every_snapshot() {
        assert!(batched_window_admits_lora(false, None, Some(&snap(&[1.0]))));
        assert!(batched_window_admits_lora(
            false,
            Some(&snap(&[1.0])),
            Some(&snap(&[0.0]))
        ));
    }

    /// Equal snapshots share a padded forward; distinct ones must not, which is
    /// what keeps two concurrent requests naming different adapter sets from
    /// leaking into each other.
    #[test]
    fn partitioned_window_admits_only_an_equal_snapshot() {
        assert!(batched_window_admits_lora(
            true,
            Some(&snap(&[1.0, 0.5])),
            Some(&snap(&[1.0, 0.5]))
        ));
        assert!(!batched_window_admits_lora(
            true,
            Some(&snap(&[1.0, 0.5])),
            Some(&snap(&[0.5, 1.0]))
        ));
        assert!(!batched_window_admits_lora(
            true,
            Some(&snap(&[0.0])),
            Some(&snap(&[1.0]))
        ));
    }

    /// Equality is by value, not by `Arc` identity: two requests that
    /// snapshotted the same server default at different moments hold different
    /// allocations and must still batch together.
    #[test]
    fn partitioned_window_compares_snapshots_by_value_not_identity() {
        let a = snap(&[0.25, 0.75]);
        let b = snap(&[0.25, 0.75]);
        assert!(!std::sync::Arc::ptr_eq(&a, &b));
        assert!(batched_window_admits_lora(true, Some(&a), Some(&b)));
    }

    /// A missing snapshot is its own class: a row admitted without one (a
    /// disaggregated handoff) resolves the server default at application time,
    /// which is not necessarily what the head snapshotted.
    #[test]
    fn partitioned_window_separates_a_missing_snapshot_from_a_present_one() {
        assert!(batched_window_admits_lora(true, None, None));
        assert!(!batched_window_admits_lora(true, None, Some(&snap(&[1.0]))));
        assert!(!batched_window_admits_lora(true, Some(&snap(&[1.0])), None));
    }
}
