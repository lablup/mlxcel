# Technical Report: PR #3636 - · Clippy coverage for OpenXLA

**Date**: 2026-12-01
**Status**: Completed
**Languages**: Rust
**Risk Level**: Low

2026-12-01 · [Issue #3394](https://github.com/lablup/mlxcel/issues/3394) · [Pull request #3636](https://github.com/lablup/mlxcel/pull/3636)

## Executive summary

The OpenXLA CI job now lints the standalone backend and the CUDA IREE backend with test utilities. Developers can run the corresponding feature checks with Make.

## Problem statement

The worker startup failure handler and several Molmo parity helpers compiled even when their IREE callers were disabled. Enabling test support also exposed three ragged prefill methods whose arguments were crate-private. The existing CI compile checks missed both feature combinations.

## Change summary

The handler and parity helpers now share their callers’ feature gate. The prefill methods are visible within the XLA crate, where the batch engine calls them. The all-target lint pass also caught a manual zero search in the LFM3 Omni schedule validator, which now uses slice membership.

The same pass found redundant indexing in the Mamba2 and Nemotron-H slot tests, a manual range check in the Gemma 3 margin test, and a redundant binding in the Kimi Linear oracle. The fixes preserve the prompts, thresholds and generated values used by those tests.

Run `make verify-clippy-xla` for the standalone backend. For `make verify-clippy-xla-iree`, load the platform IREE environment first. CI includes CUDA in its IREE lint step to cover the self-hosted runner configuration.
