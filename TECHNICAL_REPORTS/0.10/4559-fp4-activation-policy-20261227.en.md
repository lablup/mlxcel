# PR #4559 — FP4 activation policy

2026-12-27 · Rust and CUDA C++ · Medium numerical risk · #4535

## Summary

A single process setting now controls the existing NVFP4 activation switches. Leaving it unset preserves the decisions on the base branch. The new pure resolver can distinguish NVFP4 and MXFP4, static and dynamic calibration, and excluded projections.

## Problem and technical review

The Rust loader decides whether to keep calibration tensors, while the CUDA overlay can independently quantize inputs during prefill and decode. A rollback applied only to the loader would leave those dynamic paths active. An incorrect decision can change logits silently.

The setting accepts a finite list of values. Malformed input disables W4A4. The change adds no service endpoint. The loader consults the routed capability lazily once per repack. The forward path relies on layer admission and the CUDA primitive's device check to avoid repeated device queries.

## Decisions and implementation

- Unset and `auto` retain legacy choices. Explicit `w4a16` overrides local requests, while `w4a4` still requires an eligible kernel.
- `fp4_policy.rs` separates the process setting from per-projection facts. `fp4_policy.h` mirrors the override for standalone CUDA execution. Both parsers accept the same case and whitespace rules.
- `sanitize.rs` and `switch_layers.rs` apply the override before retaining static scales. The existing MXFP4 weight path is unchanged.

## Evidence and lessons

On GB10, the ignored load-order test compared hashes of all logits for 64 input IDs on Gemma 4 26B-A4B NVFP4 and Qwen3 8B NVFP4. Both orders agreed in forced W4A4 and auto with the routed switch enabled. Forced W4A16 changed only Gemma. Five QMM determinism cases passed.

The pre-sync workspace run had 22,587 passes, 681 ignored and three failures. The scheduler and Q4 attention assertions matched the base build. The server shutdown test failed once and passed three complete group retries on each revision. A separate CPU MXFP4 to Raon filter crash reproduced on the base build. Record test order when investigating device state.

## Follow-up and rollback

Use `MLXCEL_FP4_MODE=w4a16` before restarting to disable activation quantization. See [the inventory](../../docs/fp4-execution.md) for the rollout. #4536 connects checkpoint declarations, #4537 addresses device-specific discovery, and #4546 tracks hardware validation. This change establishes no quality or throughput claim.
