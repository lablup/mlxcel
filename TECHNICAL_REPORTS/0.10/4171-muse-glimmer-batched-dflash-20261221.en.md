# Technical Report: PR #4171 - Batched DFlash windows for Muse Glimmer

**Date**: 2026-12-21
**Status**: Complete (closes #4132, part of epic #4136)
**Languages**: Rust, Markdown
**Risk Level**: Medium (new scheduler routing and a changed window-admission rule; the window itself is gated by an exactness probe and declines by default on M3 Ultra)

## Executive Summary

Concurrent text-only Muse Glimmer requests that use the assistant drafter can now share one batched DFlash window: one draft forward and one verify forward per round serve every row. Under `MLXCEL_MTP_ALLOW_INEXACT=1` on M3 Ultra a width-4 window reached 128.3 and 154.1 aggregate tok/s at 2 and 4 requests, against 80.2 and 78.3 for one B = 1 burst per request and 41.9 and 45.9 for classic decode, with every row's text equal to its solo classic run. By default the window declines on M3 Ultra, because the B = 1 Glimmer verify already differs from the decode chain on this host.

## 1. Problem

Each Glimmer request with a drafter ran its own B = 1 DFlash burst, so concurrent requests serialized on the model worker and aggregate throughput stayed flat as concurrency rose (80.1 tok/s at one request, 78.3 at four).

## 2. Technical Decisions

- **Prefill per row, then stack.** Each row is prefilled alone, exactly as its B = 1 burst does, and the per-row caches are stacked along the batch axis. This keeps each row's prefill numerics identical to the solo path.
- **Uniform accept.** Glimmer's rotating caches keep one write index per layer, so per-row accept lengths cannot be rewound independently. The window takes the minimum accept across rows (the contract from #2353) and rewinds with one trim; a ragged accept is refused loudly.
- **Width gate.** The window verifies at the widest of 4, 3, 2 whose B = 1 probe and a new per-row batched probe both pass. The batched probe compares each row of a B-row block with that row's own single-token decode chain, using the same draw plan as the B = 1 probe, including a draw past the 2048-token sliding window. Verdicts are cached per process.
- **Token bias admission.** Rows with equal token biases may now share a window; before, both had to be empty, which excluded every Glimmer request because Glimmer suppresses its placeholder ids through the bias. Both DFlash round loops now apply the bias before the verify argmax. Gemma 4 batched MTP and Qwen 3.5 batched DFlash already applied it.
- **Routing.** A queued head takes the burst path when a window would engage, even where its own B = 1 burst would decline. Near the context bound the last blocks narrow instead of verifying positions that would be discarded.
- **Controls.** `MLXCEL_DFLASH_GLIMMER_BATCH` (default on) and `MLXCEL_DFLASH_GLIMMER_BATCH_WIDTH` (pin a width).

## 3. Review Findings

- **Security, HIGH, fixed.** Each row's last logits row was an MLX slice, which shares its parent's buffer, so a window kept B full `[1, L, 202048]` logits buffers alive (about 0.8 GB per row per 2k prompt tokens in bf16). Rows are now copied into owned buffers, bit for bit; `owned_copy_releases_the_parent_slab` covers it.
- **Correctness, HIGH, fixed.** The batched probe first ran only short draws, so it never checked a block over wrapped rotating caches. It now uses the B = 1 draw plan.

## 4. Verification (M3 Ultra, Metal)

- `models::muse_glimmer` 34 passed (1 ignored), `dflash` 42, `sampling_config_eq` 12, `server::batch::speculative_burst` 76, `scheduler_muse_glimmer` 7; mlxcel-core `drafter::dflash::{muse, round_loop, sampled_verify}` 15, 32, 4.
- The real-checkpoint survey (ignored test) with `MLXCEL_QMV_WIDE=0`.
- fmt, clippy on both crates with `-D warnings`, `mlx_test_guard_coverage`, `check_used_by.py`.
- Server benchmark: four 21-token prompts, 128 tokens, temperature 0, median of 3; record in `docs/benchmark_results/muse-glimmer-batched-dflash-m3ultra-2026-12-21.md`. Measured before the two review fixes; not re-measured after.

## 5. Known Limits

- On M3 Ultra the B = 1 Glimmer verify differs from the decode chain at widths 3 and 4 and on every width past the sliding window, so the window declines by default and requests run on classic decode. Each row of a B-row block is byte-identical to its own one-row block, so this is a B = 1 numerics issue, not batching.
- The batched probe runs on the worker thread the first time each window size and width appears.
- `nonfinite_rows` adds one GPU sync per draft round, and one non-finite draft fails every request in its window.
- Widths narrowed near the end of the emission budget are not probed, a gap the B = 1 path shares.
- CUDA, Linux, and the ExecuTorch reference were not run.
