# Technical Report: PR #3539 - Record the Llama SDPA fixture and the Qwen3 cold/warm cache case

**Date**: 2026-11-29
**Status**: PR open, draft (closes #2174 and #2175). Docs only. Nothing was re-run or rebuilt; every figure is the reporter's
**Languages**: Rust
**Risk Level**: Low

## Executive Summary

The PR files two contributor reports from the #2128 follow-up under the behavior mlxcel already documents, without changing any code. The Llama-3.2-1B 4-bit fixture from #2174 is recorded as covered by the `MLXCEL_SDPA_DETERMINISTIC` opt-in. The Qwen3-1.7B cold versus prompt-cache-hit difference from #2175 is classified as the documented split-prefill rounding limitation, which that switch does not address. Default execution stays performance-first and neither report is treated as a bug.

## 1. Problem Statement

Two reports had no recorded disposition:

- **#2174.** Fresh-process variability on `mlx-community/Llama-3.2-1B-Instruct-4bit` (head_dim 64) on the default path. The upstream note only said Llama variability had been reported in other runs, cause not established.
- **#2175.** On `mlx-community/Qwen3-1.7B-4bit` served by `mlxcel-server`, a request served from the prompt-prefix cache returned different text from the cold one. The environment-variable row mentioned this in one clause with no reproduction or pointer.

Without a recorded answer, either report could be reopened as a determinism bug in the opt-in or as cache corruption.

## 2. Change Summary

| File | Change |
|---|---|
| `docs/upstream/mlx-cuda-sdpa-stream-k-nondeterminism.md` | New "Llama-3.2-1B fixture" section: model revision, mlxcel commit, GB10 runtime (cuDNN 9.13.0), command, and the five-arm table of 5 fresh processes each. Default path with graphs off gave two outputs (4 and 1, first difference at generated token 546); every arm with the switch on, and the cuDNN-SDPA-off arm, gave one output. The observable-effect paragraph now points to it. |
| `docs/environment-variables.md` | One sentence in the `MLXCEL_SDPA_DETERMINISTIC` row naming the fixture as covered, and a pointer to the llama-server-compat section for the cache-hit difference. |
| `docs/llama-server-compat.md` | A concrete Qwen3-1.7B case under "Reproducible greedy output": cold requests gave one 347-token reply, real prefix-cache hits (32 cached tokens) gave another 447-token reply, `cache_prompt: false` and `--no-prompt-cache` both gave the cold reply, and the split was identical with the switch at 0 and 1. |

3 files, +18 / -2.

## 3. Technical Decisions

- **Classification, not a fix.** For #2174 the default path varied and the opt-in did not, which is the intended contract. For #2175 the split was the same with the switch on and off, and the measured decode path was the paged gather fallback with the fused_v2 and cascade counters at zero, so the stream-K reduction in cuDNN is not involved. A cache hit is a split prefill, and split prefill rounds differently from a one-shot prefill; the page already documents this.
- **Stated as consistent, not proven.** The reporter did not run a `--prefill-chunk-size 1` control or localize the first divergent token. The text says the evidence matches the split-prefill explanation and does not claim more.
- **Limits kept next to the data.** Five identical runs are a bounded observation, the 4 to 1 split is not a frequency estimate, and the Llama operator behind the divergence is not localized. The runtime was cuDNN 9.13.0 and the commit a post-#2162 snapshot, not the 9.27 environment the rest of the page describes, so both are named.
- **Workaround.** `cache_prompt: false` (or `--no-cache-prompt`) for cache-independent output.

## 4. Unverified

- No figure was reproduced locally; all come from the contributor's evidence bundle (linked from both pages).
- The Llama default-path divergence cause and the first divergent token for Qwen3 remain open. A `--prefill-chunk-size 1` run on the Qwen3 case would confirm or refute the split-prefill reading.
- Contract checks (`check_used_by`, `check_cross_repo_refs`, `check_env_var_docs`, `check_technical_reports_layout`) and `cargo fmt --check` are reported passing in the PR body.
