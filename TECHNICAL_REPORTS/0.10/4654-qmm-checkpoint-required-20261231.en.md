# Require a checkpoint for the selected CUDA QMM model test

PR #4654 · Issue #1558 · 2026-12-31

## Why the direct invocation mattered

The Make target already set `MLXCEL_REQUIRE_MODELS=1`. Running the ignored test directly with `--include-ignored` could still pass without evaluating a single logit. The QMM resolver now requires a directory on both lookup paths. The normal suite continues to ignore the real-model test. Other callers of the shared resolver retain their existing behavior.

## Evidence for the prefill result

[PR #4105](https://github.com/lablup/mlxcel/pull/4105) ran the suite twice on a V100. Each of the 20 kernel cases gave one output over ten calls within each process. The traces covered the Sm70 and Scalar paths, including the K residue case. The 64-token prefill and eight decode steps on Llama-3.2-1B-Instruct-4bit also produced matching logits across iterations within each process.

[PR #2537](https://github.com/lablup/mlxcel/pull/2537) found stable direct kernel results on GB10. The old test retained model-owned KV state, changing the input to each Gemma iteration. Resetting that state restored reproducibility. Neither study established a kernel race. The original Gemma 4 12B case remains unverified on V100.

## Checks

A standalone Rust harness on Linux exercised the resolver and shared lookup with a missing default, a file override and a directory override. All three cases passed with the requirement variable unset, zero and one. Targeted formatting, environment documentation and cross-repository reference checks passed. This ROCm host could not run CUDA or the real-model test.
