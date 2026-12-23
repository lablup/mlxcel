# Technical Report: PR #4153 - Key seeded Gumbel noise by seed and position

**Date**: 2026-12-20
**Status**: Complete (closes #4135; MTP and Metal/ROCm verification follow up in #4154)
**Languages**: Rust, C++ (one FFI op), Markdown
**Risk Level**: Medium (every sampled decode path is touched; unseeded and filtered rows keep the old path, but seeded unfiltered output changes versus previous releases)

## Executive Summary

A seeded request drew its sampling noise from MLX's process-global key sequence, so its continuation depended on which rows shared its steps and on how many draft tokens a speculative round proposed, even with identical logits. Seeded rows without a truncation filter now draw Gumbel noise keyed by (seed, absolute position, token id), so with fixed logits the same seed gives the same tokens alone, in a batch, through pipelined submits and across draft counts. One op-based implementation serves every backend; it was built and tested on CUDA only.

## 1. Problem

The scheduler reseeded the global RNG per row before a row's first sample (#347), and the fused batch kernel (#900) drew one noise tensor per step. Any change in batch composition or in the number of verify positions moved the key sequence under a seeded row.

## 2. Technical Decisions

- **Noise source.** A host splitmix64 mix of (seed, position) gives one Threefry key per row. A new FFI op, `random_bits_row_keys`, builds MLX's existing `RandomBits` primitive with a `[B, 2]` key array. Review checked the CPU, Metal, CUDA and ROCm implementations at the MLX pin: each gives every key a contiguous share of the output, so row r depends only on key r. The token is `argmax(logits / T - log(-log(u)))`, with `u` built from 23 bits plus a half step so it never reaches 0 or 1. No backend kernel was written.
- **Scope.** Seed set, temperature above 0, no top-k, top-p, min-p or other truncation or adaptive sampler. Bias, penalties and grammar masks still apply first. Unseeded and filtered rows keep the global path. `mlxcel-server`'s default filters (`--top-k 40 --top-p 0.95 --min-p 0.05`) keep a request that sets only `seed` and `temperature` out of scope; the docs say so.
- **Position** is `prompt_len + generated.len()` on every path: per-row chain, fused batch (keyed and unkeyed rows selected per row), decode-graph steps (keys and mask staged each step, so replay gets fresh keys), lookahead submits (+1 while a token is in flight), prompt-lookup verify and DFlash sampled verify (a proposal is accepted exactly when it equals the keyed draw), and the DFlash first bonus.
- **MTP stays fully unkeyed.** The batched Gemma 4 MTP target calls `sample_seed_rows`, which review restored to main's behavior; a keyed `sample_seed_rows_keyed` serves only the batched DFlash burst. No request mixes keyed and global draws. Keying MTP needs a position on the MTP target trait (#4154).
- **Global key consumption.** Graph steps advance the host key counter as on main even when every row is keyed. Outside graphs a keyed row consumes no global key, so an unkeyed row sharing a per-row step with it sees a different key than on main; such rows were already batch-dependent.

## 3. Verification (CUDA, GB10, `MLX_ENABLE_TF32=0`)

- `sampling_keyed_tests` (9) and `engine::keyed_draw_tests` (3): key uniqueness, per-row key independence, chi-square against the tempered softmax across seeds and positions, adjacent-position independence, a seeded row identical alone and in mixed batches, through a step in flight, and across draft counts 0 to 4.
- `decode_graphs_tests::a_keyed_step_replays_with_each_steps_own_keys`: replay equals eager evaluation for all-keyed and mixed batches, and the next host key matches an unkeyed run.
- mlxcel-core `decode_graphs|sampling|engine::|drafter::dflash`: 520 passed. Root `server::batch::|gemma4_mtp_target|commands::`: 834 passed. Clippy on mlxcel-core with `-D warnings`, `cargo fmt --check`, `make verify-used-by` pass.
- No test or fixture pins literal token output of a seeded unfiltered request, so no Metal or ROCm expectation changes unseen.

## 4. Known Limits

- Metal and ROCm were not built or run (#4154).
- Seeded MTP output still depends on batch and draft count (#4154).
- Invariance holds only up to logit numerics: batched logits still differ from B = 1 without batch-invariant kernels.
- Drafter-score coupling is left for #4133.
