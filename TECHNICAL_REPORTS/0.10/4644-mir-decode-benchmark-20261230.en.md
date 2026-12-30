# PR #4644 — Measuring MIR decode modes on GB10

2026-12-30 · Rust and Python · Low risk · [Pull request](https://github.com/lablup/mlxcel/pull/4644)

## Summary

MIR self-speculation reached 19.08 tok/s on the LRU prompt, compared with 7.76 for MIR AR and 9.72 for Gemma 4 12B IT AR. The first difference between self-speculation and MIR AR occurred at token 107 in all three repetitions.

## Problem

The decode benchmark sent MIR through its AR engine. The separate mode sweep used CLI processes with different timing conventions and model-dependent stopping points. These differences made throughput comparisons sensitive to warmup, early EOS and the treatment of the first token.

## Design and implementation

The benchmark calls the existing MIR generator for both the discarded warmup and the measured sequence. Each repetition loads one model once. Greedy generation suppresses EOS for a fixed 384-token comparison. A causal argmax from prefill supplies the first output of AR and self-speculation. Their decode rate therefore counts 383 tokens. Block diffusion discards that argmax and generates 384 tokens inside the window. Draft, verification, denoising and commit passes contribute time, while only committed tokens count.

The Python runner accepts an AR baseline and a custom prompt. It rejects short fixed-budget runs and records the actual device, phase durations and output statistics per repetition. Token IDs are opt-in and compared only within MIR. The benchmark adds no server endpoint or new inference kernel.

## Validation and limitations

All twelve BF16 runs on GB10 reached 384 tokens. The new Rust tests and the Python tooling suite passed. The full CUDA suite failed one Q4 attention bitwise comparison. The core code was unchanged and the same test executable reproduced the row-zero mismatch in both worktrees.

Block diffusion reached 7.93 tok/s with only 48.29% distinct four-token windows. This result warrants checking the generated text before generalizing to other prompts. A follow-up can examine the first self-speculation divergence with a teacher-forced logit trace.

[Measurements and reproduction](../../docs/benchmark_results/mir-modes-gb10-2026-12-30.md) · [Raw CSV](../../benchmarks/mir-modes-gb10-2026-12-30.csv)
