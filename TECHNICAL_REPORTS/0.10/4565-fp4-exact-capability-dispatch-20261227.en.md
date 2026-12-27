# PR #4565 — Exact CUDA FP4 capability dispatch

2026-12-27 · Rust and CUDA C++ · High compatibility risk · #4537

## Summary

FP4 selection now combines the live physical device, the feature-specific images compiled into the binary, and linked kernel families. Dense and gated SM100 CUTLASS kernels accept exact SM100a, exact SM103a, or the compatible SM100f family image; grouped routed kernels remain exact SM120 or SM121 selections. Unknown and incomplete combinations fail closed before launch.

## Problem and technical review

A generic CUDA cubin or forward-compatible PTX image proves that a program can load, not that an FP4 MMA instruction set is compatible. The former major-only checks admitted every SM10x or SM12x minor and could not distinguish a missing feature-specific image from a missing optional entry point. Process-wide pointer and autotune caches also lacked a physical-device dimension.

The registry exposes format, activation scheme, operation, dtype, layout, alignment, workspace, and capture requirements. CUDA attributes are read once when physical devices are enumerated; projection dispatch reads MLX's current device index and cached facts. Weight-scale and tuning caches now include the device and kernel variant.

## Decisions and implementation

- The Rust capability layer reuses `fp4_policy`'s format, activation, and operation types and converts a validated device capability into the policy capability consumed by the shared resolver.
- A plain `100` retains its generic target and gains an exact SM100a image only on the FP4 translation units. This preserves the CUDA 12.8 path and avoids changing unrelated CUDA objects. CUDA 12.9 or later users can request `100f` explicitly for the compatible family image. If plain `100` and real `100f` are requested together, compute_100 PTX is retained while the colliding generic real image is suppressed.
- SM100f is shared by compatible compute capabilities 10.0, 10.3, and later 10.x devices. SM100a remains exact to 10.0. The pinned CUTLASS configuration also enables its MXF4/NVF4 MMA template under SM103a, which is registered as an exact 10.3 alternative.
- The independent cuBLASLt dequantized NVFP4/MXFP8 fallback remains available on SM10x even when an exact CUTLASS FP4 image is absent.
- The MLX `nvfp4_quantize.cuh` overlay admits `__CUDA_ARCH_FAMILY_SPECIFIC__` wherever its caller already admitted the family target. This fixes the otherwise undefined fast converter in an SM100f compile.

## Verification and limits

The synthetic capability suite passed 8 cases covering CC 9.0, 10.0, 10.3, 11.0, 12.0, 12.1, later targets, non-CUDA, missing images and symbols, mixed devices, and no-launch fallbacks. Both the single-architecture and representative fat GB10 runtime runs passed all 9 selected tests. The fat probe reported device `0:12.1`, compiled target mask `0xe5`, symbol mask `0x7`, dense and gated unavailable, and grouped SM121 available; the fused grouped kernel also matched its quantizing reference. The modified dense and grouped host objects compiled with CUDA 13.0.88 and pinned CUTLASS v4.4.2.

An actual `100f-real` compile of `fp_qmv.cu` emitted 56 FP4 UTCOMMA instructions: 24 single-CTA and 32 two-CTA. A separate actual `103a-real` compile of the unchanged kernel emitted the same 24/32 instruction split. Both are compile-only evidence. No B200 or B300 runtime result is claimed.

Configure-only probes covered `100;100a`, `100;100f`, the family-explicit list `100f-real;103a-real;121a-real`, and a reduced `121` list. The representative `100;103;121` fat build completed successfully and `cuobjdump` found six distinct real images in `fp_qmv.cu.o`: SM100, SM100a, SM103, SM103a, SM121, and SM121a. Both the SM100a and SM103a images contain 56 UTCOMMA instructions. The generic images therefore coexist with their exact FP4 images without the duplicate SM100-family error, while only the exact images are registered as dense and gated capabilities. These are compile and GB10 dispatch results; no B200 or B300 runtime result is claimed. Numerical checkpoint and logit-trace acceptance belongs to #4538.

## Learning points

CUDA's `a` suffix is architecture-specific, while CUDA 12.9's `f` suffix defines a compatible architecture family. Feature compatibility must be represented separately from generic code loading. Compile definitions are useful as a build manifest only when they are cross-checked against the actual CUTLASS gates that produced each object.

## Change summary and follow-up

The PR adds the Rust and C++ capability registries, bridge masks, exact dispatch gates, per-device cache keys, CUDA family-target construction, tests, and FP4 execution documentation. It adds no dependency or environment variable.

Before making the draft ready, run the capability probe on each additional available hardware family. Preserve the compile-only label for SM100a, SM100f, and SM103a until B200 and B300 runs exist. See [FP4 execution](../../docs/fp4-execution.md), #4534, #4536, and #4538.
