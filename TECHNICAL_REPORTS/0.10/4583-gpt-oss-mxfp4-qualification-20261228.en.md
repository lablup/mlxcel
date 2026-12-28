# PR #4583 — GPT-OSS MXFP4 W4A4 qualification

**Date**: 2026-12-28

**Status**: Partial — per-model default decisions recorded; required performance and final 120B integration cells remain open

**Languages**: Markdown, shell commands

**Risk Level**: Medium (quantization default decision record; no runtime behavior changes)

## Executive Summary

PR #4583 records the retained GB10 teacher-forced evidence for GPT-OSS 20B and 120B under weight-only W4A16, automatic policy, and explicit MXFP4 W4A4. Automatic execution remains W4A16 for both checkpoints. The 20B explicit arm raises corpus perplexity by 16.379%; the 120B arm raises it by 0.628% but lacks a final shared-adapter rerun and the required width, context, task-accuracy, throughput, latency, and memory matrices.

The PR does not enable a default or close issue #4548. It publishes exact checkpoint revisions, source provenance, execution kernels, quality statistics, missing-cell status, and GPU-locked reproduction commands so later hardware runs can extend one record without reinterpreting the existing traces.

## 1. Problem Statement

GPT-OSS expert weights are MXFP4, but their checkpoint metadata is weight-only. A weight tag alone does not authorize activation quantization, so `auto` must retain W4A16 unless model-specific evidence demonstrates acceptable quality and performance. GPT-OSS 20B and 120B also differ in expert count and memory footprint; evidence from one size cannot promote the other.

The implementation PRs proved that explicit W4A4 can reach the grouped MXFP4 kernel while preserving affine attention, 8-bit router projections, per-expert biases, and the custom clamped/alpha-scaled SwiGLU. They did not complete issue #4548's repeated serving matrix. The retained traces also mix final 20B shared-adapter evidence with a padding-hardened, pre-refactor 120B candidate, so provenance must remain visible.

## 2. Change Summary

| Area | Change |
|---|---|
| Decision | Keeps `auto` on W4A16 separately for 20B and 120B; explicit W4A4 remains an experiment on supported hardware and shapes. |
| Provenance | Pins both Hugging Face checkpoint revisions, local metadata hashes, the W4A16 baseline commit, final adapter commit, pre-commit 120B padding-clear working tree, corpus hash, TF32 setting, and trace shape. |
| Quality | Records top-1 and decided-position flips, largest flipped gap, reference-choice logit error quantiles, perplexity change, non-finite counts, effective path, and kernel. |
| Performance | Marks every c=1/8/32 latency, throughput, and memory cell as not run rather than interpreting one-shot trace wall times. |
| Reproduction | Provides commands for exact retained-cell replay, widths 1/4/32 behind 512/4096-token chunked contexts, serving repetitions, and B=1 prefill/decode plus peak-memory capture. |
| Hardware | Records GB10/SM121 as the only runtime-tested target and SM100/103, SM110, and SM120 as unavailable. |

## 3. Technical Decisions

### Keep automatic policy conservative for both sizes

The issue's acceptance rule starts from W4A16 for weight-only metadata and requires explicit evidence and approval for an exception. The 20B perplexity regression is sufficient to reject promotion. The 120B reading is smaller, but it cannot approve promotion because the final adapter, task accuracy, multi-width fidelity, serving performance, and memory evidence are missing. This is a separate decision per checkpoint, not a family-wide inference.

### Treat execution trace and output comparison as independent evidence

The `auto` controls report W4A16 with a fallback reason and agree with the baseline at every position. Explicit W4A4 reports `mxfp4_cutlass_grouped_gemm`. Matching logits alone would not prove W4A4 execution, and a requested W4A4 mode without the execution record would not count as coverage.

### Do not turn trace timing into a performance claim

The retained logs contain per-chunk wall times, but the arms came from different binaries and cache states and were not repeated or counterbalanced. The PR therefore publishes a zero-filled status matrix and uses the established serving and decode harnesses for future measurements.

### Preserve incomplete final-integration provenance

The 20B W4A4 TSV is byte-identical before and after the shared adapter refactor. The retained 120B W4A4 trace predates that refactor. The report does not infer final 120B parity from shared code; it leaves the integrated cell open.

## 4. Quality Evidence

All rows use 1,024 teacher-forced positions from the same 6,262-token corpus, top-8 logits, TF32 disabled, and a decided-position threshold of 2.0 logits.

| Model | Candidate | Arm and kernel | Top-1 flips | Decided flips | Largest gap | Logit delta p50 / p90 / p99 / max | Perplexity change | Non-finite |
|---|---|---|---:|---:|---:|---|---:|---:|
| 20B | final shared adapter `3c1e3ac7b` | auto, W4A16 `dequant_grouped_gemm` | 0 / 1,024 | 0 / 439 | none | 0 / 0 / 0 / 0 | +0.000% | 0 / 0 |
| 20B | final shared adapter `3c1e3ac7b` | explicit W4A4 `mxfp4_cutlass_grouped_gemm` | 134 / 1,024 | 1 / 439 | 2.312 | 0.500 / 2.250 / 4.875 / 9.250 | +16.379% | 0 / 0 |
| 120B | pre-commit padding-clear `mxr-cleared` working tree | auto, W4A16 `fp_gather_qmv` | 0 / 1,024 | 0 / 474 | none | 0 / 0 / 0 / 0 | +0.000% | 0 / 0 |
| 120B | pre-commit padding-clear `mxr-cleared` working tree | explicit W4A4 `mxfp4_cutlass_grouped_gemm` | 64 / 1,024 | 1 / 474 | 2.625 | 0.250 / 0.875 / 2.875 / 6.250 | +0.628% | 0 / 0 |

The 120B binary was built at 07:27 KST from the full-plane-clear working tree immediately before that change was committed as `09104bc30` at 07:34 KST; the report therefore does not assert that it is a clean commit build. The operation-level arithmetic tolerance remains the independently defined `gamma(K) * sum(abs(a_i * w_i))` plus one ULP of the output dtype. PRs #4573 and #4581 recorded the per-expert arithmetic oracle, swapped-scale negative control, route validation, bias order, and SwiGLU boundary tests. This documentation pass did not rebuild or rerun them.

## 5. Performance and Compatibility

No performance result is claimed. GB10/SM121 is the only runtime target in the retained evidence. Serving c=1/8/32 at pp512/tg128 and pp4096/tg128, repeated TTFT, TPOT, output throughput, prefill/decode rates, and peak memory remain unrun for both sizes and all three modes. SM100/103, SM110, and SM120 remain hardware-unavailable cells.

The 120B checkpoint fit the GB10 host for the retained teacher-forced trace. That establishes a reproducible larger-memory correctness run, not c=32 capacity or throughput. CPU, Metal, ROCm, and OpenXLA behavior is unchanged and outside this CUDA qualification.

## 6. Learning Points

- **Weight format and activation policy are separate contracts.** An MXFP4 checkpoint can correctly remain W4A16 in automatic mode.
- **A quality result needs provenance at the integration level.** A kernel trace from an earlier implementation cannot silently stand in for a final model-adapter rerun.
- **Decided-position flips and perplexity answer different questions.** 20B changes only one high-margin decision but materially worsens corpus likelihood.
- **Missing measurements are part of the result.** Recording an explicit not-run matrix prevents one-shot trace timing or unsupported hardware from becoming an accidental performance claim.

## 7. Verification and Change Statistics

Before the technical reports, the PR added one 182-line benchmark decision record and no production code, tests, dependencies, or environment variables. The following documentation checks passed:

- `python3 scripts/ci/check_benchmark_raw_logs.py`
- `python3 scripts/ci/check_cross_repo_refs.py`
- `git diff --check`

No build, GPU command, task evaluation, serving benchmark, or memory benchmark ran in this documentation-only pass.

## 8. Follow-up Actions

- Run the final integrated 120B W4A16/auto/W4A4 comparison.
- Run widths 1, 4, and 32 behind 512 and 4,096 tokens with 512-token chunked prefill and actual-kernel validation.
- Predeclare a task suite, dataset revision, prompt settings, seeds, and per-model accuracy threshold before evaluating either arm.
- Run three serving repetitions for c=1/8/32 and B=1 prefill/decode plus peak-memory capture for both checkpoints and all modes.
- Keep issue #4548 open until the missing cells are measured or explicitly waived; do not promote either automatic default from this PR.

## References

- [Detailed benchmark decision record](../../docs/benchmark_results/gpt-oss-mxfp4-qualification-gb10-2026-12-28.md)
- [FP4 execution and evidence contract](../../docs/fp4-execution.md)
- [Benchmark methodology](../../docs/benchmarks.md#judging-a-change-that-moves-the-numbers)
- [Grouped MXFP4 GPT-OSS implementation report](4573-grouped-mxfp4-gpt-oss-20261228.en.md)
- [Shared routed-adapter report](4581-routed-fp4-model-adapters-20261228.en.md)
- Epic #4534 and issue #4548
