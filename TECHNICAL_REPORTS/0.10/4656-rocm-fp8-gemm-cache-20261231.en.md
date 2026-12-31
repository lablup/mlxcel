# PR #4656 — Separating FP8 GEMM algorithms by operand layout

2026-12-31 · ROCm, C++ and Rust · [Pull request](https://github.com/lablup/mlxcel/pull/4656) · [Issue #4554](https://github.com/lablup/mlxcel/issues/4554)

## Problem

The FP8 hipBLASLt path times candidate algorithms and reuses the winner across layers. With equal dimensions and device, a transposed weight and a non-transposed weight shared one entry even though the column-major GEMM passes the weight operation as `op_a`. Code review identified the collision. Its effect on real model output is unknown.

## Change

Both operand operations now enter equality and hashing. The separate FP8 cache uses the same 8192-entry limit as the bf16 and f16 algorithm cache. A lookup refreshes recency and copies the winner while holding the mutex, so later eviction cannot invalidate the value in use. The existing QMM trace includes the operation pair and lookup result.

## Validation and limits

A host probe exercised all four operation pairs with the production key and LRU map. Removing either operation from equality and hashing produced a collision. The ROCm integration test uses one-hot bf16 rows and binary affine weights to check each result against a host reference. At 64 rows and then 96 rows it reverses which layout runs first. Each size requires two misses followed by two hits, even if both selections return the same algorithm.
On gfx1151 the guarded `make verify-rocm` run passed on 50a81ffc3 after restoring the default SIGINT disposition inherited by the guard’s background command. The initial run failed only the child signal test. The Qwen3 0.6B 4-bit smoke generated 32 tokens. The FP8 test explicitly skipped E4M3 because hipBLASLt lacks support on this GPU.
