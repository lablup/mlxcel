# PR #4585 — NVFP4 SM121 qualification evidence

**Date**: 2026-12-28
**Reviewer**: -
**Status**: Partial; additional measurements required
**Languages**: Markdown, CSV
**Risk Level**: Medium (the report governs a future high-risk numerical default but changes no runtime behavior)

## Executive Summary

PR #4585 consolidates the NVFP4 quality evidence available for issue #4547 into a machine-readable table and a reproducible benchmark record. The evidence supports one conservative decision: keep automatic selection on W4A16. It does not complete #4547 because exact checkpoint revisions, decode and verification widths, a trusted model-wide W4A4 reference, downstream quality, repeated local and server performance, memory, graph replay, and non-SM121 hardware remain unverified.

The report separates three facts that must not be conflated: a requested mode, the operation that actually executed, and the numerical effect of that operation. Current production policy keeps the two static dense checkpoints on W4A16 even under an explicit W4A4 request. Routed W4A4 executes for Gemma 4 26B-A4B and Qwen3 30B-A3B, but only the Qwen arm avoids decided-position flips in the captured width-512 trace.

## 1. Problem Statement

The FP4 epic produced quality traces across several implementation commits, while the final execution policy changed which paths were production-admissible. Reading a matching output without its execution trace could count a W4A16 fallback as W4A4 coverage; reading the early dense-kernel experiment as current behavior would bypass the later static-activation guard. Single forward timings also looked like performance results despite lacking repetitions, dispersion, server metrics, or memory.

Issue #4547 requires a broader matrix than the shared GB10 could safely run during this documentation pass. The durable artifact therefore had to preserve what the existing evidence proves, state what it does not prove, and provide executable missing cells without converting unavailable hardware or skipped GPU work into passes.

## 2. Change Summary

| Artifact | Purpose |
|---|---|
| `docs/benchmark_results/nvfp4-qualification-sm121-2026-12-28.md` | Records provenance, decisions, production and exploratory quality tables, high-margin flip inspection, diagnostic timing observations, the missing matrix, and copyable follow-up commands. |
| `docs/benchmark_results/nvfp4-sm121-quality-2026-12-28.csv` | Retains 12 compact measurement rows with checkpoint fingerprints, candidate commit, requested arm, observed execution, kernel, disagreement, logit-error, perplexity, and non-finite fields. |

No Rust, CUDA, model-loading, dispatch, environment-variable, dependency, or default behavior changes in this PR.

## 3. Technical Decisions

### Keep production-policy and kernel-exploration evidence separate

The current static dense path is represented by the later production-policy traces: Gemma 4 31B and Qwen3 8B both report W4A16 fallback under explicit W4A4 and remain identical to the W4A16 reference. Earlier `a461c6a08` rows are retained as exploratory native-kernel evidence only. They prove that `nvfp4_cublaslt_block_scaled_prefill` ran and quantify its effect, but they do not authorize the static checkpoints on current `main`.

### Reject broad automatic promotion

| Candidate | Decided flips | Perplexity delta | Decision |
|---|---:|---:|---|
| Gemma 4 31B dense exploration | 88/743 | +82.376% | Reject; current production fallback is required. |
| Qwen3 8B dense exploration | 1/567 | +0.070% | Keep fallback; one high-margin flip and no current admitted path. |
| Gemma 4 26B-A4B routed | 46/630 | +1.540% | Reject automatic W4A4. |
| Qwen3 30B-A3B routed | 0/568 | +0.101% | Promising, but explicit-only until the missing matrix is measured. |
| Nemotron 3 Nano mixed path | 0/543 | +0.305% | Weight-only auto negative control; not routed-W4A4 qualification. |

All captured automatic arms matched the explicit W4A16 reference at all 1,024 positions per model, and every compared trace had zero non-finite values. The largest rejected flips were 14.188 logits for Gemma 4 31B and 9.000 logits for Gemma 4 26B-A4B, so their disagreement cannot be classified as near-tie rounding alone.

### Publish missing work as runnable cells

The benchmark record supplies locked commands for width 1/4/32 teacher-forced traces behind a 512-token context, a config-only weight-only negative control, five repeated local runs at 32/512/8192 prompt tokens, and three repeated 512/128 serving ladders at c=1/8/32. The commands use the existing FP4 trace validator, logit comparator, decode benchmark, serving comparator, and GB10 GPU lock instead of introducing a campaign-specific harness.

## 4. Verification and Limits

The documentation diff passed whitespace checking, cross-repository reference validation, and the raw-benchmark-artifact policy. The 12 CSV rows parsed with one 22-column schema. The documented serving ladder passed the harness's dry-run and expanded to the expected warm-up and measured c=1/8/32 client commands.

No build or GPU command ran in this PR. The parent CUDA suite owned the shared GB10. Existing quality evidence covers SM121, two independent width-512 chunks with no prefill, TF32 disabled, top-eight logits, and local config hashes. It does not record graph mode or checkpoint repository revisions. The one-sample second-chunk forward times are explicitly diagnostic and are not accepted throughput results.

## 5. Learning Points

- A requested W4A4 mode is not execution evidence; the dispatch trace must identify the effective mode, operation, kernel, and fallback reason.
- A kernel-quality experiment can remain useful after policy integration refuses that path, but its scope must be labeled so it cannot be mistaken for current production behavior.
- Zero decided-position flips at one wide prefill shape does not qualify decode, verification, serving, or a model-wide default.
- Missing checkpoint revisions and absent dispersion are provenance failures, not details that can be reconstructed from a favorable result.

## 6. Follow-up Actions

- Run the width 1/4/32 paired traces for the routed Gemma and Qwen checkpoints and preserve execution-trace validation for every arm.
- Run the config-only weight-only automatic negative control and a trusted checkpoint-compatible model-wide W4A4 reference.
- Measure repeated short, 512-token, and long-prompt local performance plus 512/128 c=1/8/32 serving, including TTFT, TPOT, output throughput, peak memory, OOMs, and dispersion.
- Repeat the available cells on SM100/103/110/120 and classify unavailable hardware separately.
- Keep #4547 open and automatic W4A4 disabled until the missing quality and performance evidence is reviewed.

## References

- [NVFP4 SM121 qualification record](../../docs/benchmark_results/nvfp4-qualification-sm121-2026-12-28.md)
- [Machine-readable quality rows](../../docs/benchmark_results/nvfp4-sm121-quality-2026-12-28.csv)
- [FP4 execution evidence method](../../docs/fp4-execution.md#repeatable-correctness-and-quality-evidence)
- [PR #4569 dense NVFP4 report](4569-nvfp4-dense-w4a4-20261228.en.md)
- [PR #4572 routed NVFP4 report](4572-nvfp4-routed-experts-20261228.en.md)
- [PR #4576 shared dense policy report](4576-shared-dense-fp4-execution-20261228.en.md)
- [PR #4581 routed adapter report](4581-routed-fp4-model-adapters-20261228.en.md)
- Issues #4525, #4534 and #4547
