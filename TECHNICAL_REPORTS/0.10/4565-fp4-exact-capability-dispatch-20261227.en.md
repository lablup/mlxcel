# PR #4565 — Exact CUDA FP4 capability dispatch

2026-12-27 · Rust and CUDA C++ · High compatibility risk · #4537

## Summary

FP4 selection now combines the live physical device, the feature-specific images compiled into the binary, and linked kernel families. Dense and gated SM100 CUTLASS kernels accept exact SM100a, exact SM103a, or the compatible SM100f family image; grouped routed kernels remain exact SM120 or SM121 selections. Unknown and incomplete combinations fail closed before launch.

## Problem and technical review

A generic CUDA cubin or forward-compatible PTX image proves that a program can load, not that an FP4 MMA instruction set is compatible. The former major-only checks admitted every SM10x or SM12x minor and could not distinguish a missing feature-specific image from a missing optional entry point. Process-wide pointer and autotune caches also lacked a physical-device dimension.

The registry exposes format, activation scheme, operation, dtype, layout, alignment, workspace, and capture requirements. CUDA attributes are read once when physical devices are enumerated; projection dispatch reads MLX's current device index and cached facts. Weight-scale and tuning caches now include the device and kernel variant.

## Decisions and implementation

- The Rust capability layer reuses `fp4_policy`'s format, activation, and operation types and converts a validated device capability into the policy capability consumed by the shared resolver.
- CUDA 12.9 introduced family targets. A plain `100` therefore gains an SM100f image on CUDA 12.9 or later, while older compilers retain SM100a. Explicit `100a`, `100f`, and `103a` inputs are preserved without duplicate images.
- SM100f is shared by compatible compute capabilities 10.0, 10.3, and later 10.x devices. SM100a remains exact to 10.0. The pinned CUTLASS configuration also enables its MXF4/NVF4 MMA template under SM103a, which is registered as an exact 10.3 alternative.
- The independent cuBLASLt dequantized NVFP4/MXFP8 fallback remains available on SM10x even when an exact CUTLASS FP4 image is absent.
- The MLX `nvfp4_quantize.cuh` overlay admits `__CUDA_ARCH_FAMILY_SPECIFIC__` wherever its caller already admitted the family target. This fixes the otherwise undefined fast converter in an SM100f compile.

## Verification and limits

The synthetic capability suite passed 8 cases covering CC 9.0, 10.0, 10.3, 11.0, 12.0, 12.1, later targets, non-CUDA, missing images and symbols, mixed devices, and no-launch fallbacks. A single-architecture GB10 runtime run passed all 9 selected tests: the probe reported device `0:12.1`, compiled target mask `0x20`, symbol mask `0x7`, dense and gated unavailable, and grouped SM121 available; the fused grouped kernel also matched its quantizing reference. The modified dense and grouped host objects compiled with CUDA 13.0.88 and pinned CUTLASS v4.4.2.

An actual `100f-real` compile of `fp_qmv.cu` emitted 56 FP4 UTCOMMA instructions: 24 single-CTA and 32 two-CTA. A separate actual `103a-real` compile of the unchanged kernel emitted the same 24/32 instruction split. Both are compile-only evidence. No B200 or B300 runtime result is claimed.

Configure-only probes covered `100;100a`, `100;100f`, the fat list `100f-real;103a-real;121a-real`, and a reduced `121` list. The last exposed only grouped SM121 and its runtime capability-to-entry-point agreement is now verified on GB10. The representative full fat build was still running when this report was updated, so it has no result yet. Numerical checkpoint and logit-trace acceptance belongs to #4538.

## Learning points

CUDA's `a` suffix is architecture-specific, while CUDA 12.9's `f` suffix defines a compatible architecture family. Feature compatibility must be represented separately from generic code loading. Compile definitions are useful as a build manifest only when they are cross-checked against the actual CUTLASS gates that produced each object.

## Change summary and follow-up

The PR adds the Rust and C++ capability registries, bridge masks, exact dispatch gates, per-device cache keys, CUDA family-target construction, tests, and FP4 execution documentation. It adds no dependency or environment variable.

Before making the draft ready, finish the representative full fat build and run the capability probe on each additional available hardware family. Preserve the compile-only label for SM103a until a B300 run exists. See [FP4 execution](../../docs/fp4-execution.md), #4534, #4536, and #4538.
