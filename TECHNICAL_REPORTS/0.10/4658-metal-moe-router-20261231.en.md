# PR #4658 — Compiling wide MoE routers for IREE Metal

2026-12-31 · Rust · Medium risk · [Pull request](https://github.com/lablup/mlxcel/pull/4658)

## Problem

IREE 3.14.0 fused expert index generation into a reduction and tried to allocate a workgroup buffer with elements of type `index`. Metal SPIR-V lowering rejected that allocation even with default fusion. The first failure at 64 experts and top-1 in both routers pointed to the sum that extracts a selected score.

## Design and implementation

The single-sequence and ragged loaders select constant expert IDs on Metal. Each graph with at least 64 experts shares an i32 vector between the layers. The softmax loop uses the sigmoid router's single-result argmax to avoid a second generated index vector inside the tuple reduction. Both paths still pick NaNs first and break ties by lower expert ID.

An experimental pairwise rank reduction failed to compile on all 300 cases. A 320-expert constant vector uses 1,280 bytes independent of prefill length. Its pairwise i32 comparison tensor would span 12.5 GiB at 32,768 rows.

## Validation and limitations

On Linux, Metal cross-compilation improved from 60 to 300 successes in 300 trials. Each router covered 64, 128, 192, 256 and 320 experts at top-k 1, 2, 4, 6 and 8, in f16 and f32, with one-row decode, four-row decode and 256-token prefill. All failures before the change were at top-k below eight. All twelve f16 graphs for the released Nemotron-3-Nano, GLM-4.7-Flash, DeepSeek-V2-Lite Chat and GigaChat3 configs compiled.

The CPU execution test preserved all eight picks across two rows with ties and multiple NaNs. All registered graph goldens matched. The 32-token checkpoint comparison on a Metal device remains outstanding.
