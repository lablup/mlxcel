# Technical Report: PR #3635 - Nemotron VoiceChat top-p sampling

**Date**: 2026-12-01
**Status**: Completed
**Languages**: Rust
**Risk Level**: Low

## Summary

The VoiceChat speech decoder samples a Gaussian mixture component for each prediction. This change keeps the most probable component available even at very small positive top-p thresholds.

## Problem

With a threshold of `1e-8`, the previous cutoff `1 - top_p` rounds to exactly one when converted to float32. Testing whether the cumulative probability exceeds this cutoff can mask every logit. Applying softmax to the resulting vector of negative infinities produces an invalid distribution.

## Change

The filter sorts probabilities in ascending order and computes a reverse exclusive cumulative sum. Each resulting value is the total probability of components that rank higher. The top-ranked component therefore has a sum of zero. A positive lower bound on the float32 cutoff also covers callers passing a positive float64 too small to survive conversion.

For logits `[0, 1, 3, 2]`, the regression test checks that thresholds of `f64::MIN_POSITIVE`, `1e-8`, and `1e-3` retain only the logit 3. At `0.7`, it checks that both 3 and 2 retain their original values and every other logit becomes negative infinity.
