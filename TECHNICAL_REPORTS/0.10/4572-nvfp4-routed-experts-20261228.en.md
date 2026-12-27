# PR #4572 — Routed NVFP4 across Blackwell

2026-12-28 · Rust and CUDA C++ · High numerical and compatibility risk · #4542

## Summary

The opt-in routed NVFP4 expert primitive now has exact CUDA images for SM100a (B200), SM103a (B300), SM110a, SM120a, and SM121a. SM100, SM103, and SM110 share one CUTLASS Sm100 grouped-kernel definition, while SM120 and SM121 retain the existing Sm120 definition. The route remains disabled by default and does not infer compatibility from SM100f, a generic image, or an unknown compute-capability minor.

## Problem and technical review

The original fused path was coupled to the SM12x kernel definition even though routing, row grouping, activation packing, scale tiling, activation, and weighted combination are architecture-independent. Extending the route by compute-capability major alone would have been unsafe: Blackwell family and architecture images have different compatibility rules, and a linked symbol does not prove that the current device has a matching native target.

The grouped projection also needs a stronger oracle than one balanced top-k configuration. Rows can straddle the internal pair boundary, experts can receive no rows or repeated selections, and gate/up/down planes may carry independent global scales. Both GeGLU and SwiGLU consumers must retain their activation contract. Review additionally found that the checkpoint sanitizer kept expert `input_scale` metadata only when the selected enum was SM12x; the new exact backends now retain it whenever routed execution is actually selected.

## Decisions and implementation

- The shared CUDA source owns architecture-neutral route construction, activation quantization, scale tiling, grouped projection setup, activation, and weighted combination. It selects an explicit CUTLASS Sm100 or Sm120 grouped GEMM type at runtime only after exact build and device capability checks succeed.
- CMake adds exact `a` images only to the routed translation unit for plain SM100, SM103, SM110, SM120, and SM121 requests. Capability bits stay separate for every exact image, and SM100f does not admit the grouped route.
- SM100a, SM103a, and SM110a reuse the same Sm100 pointer-array NVFP4 kernel definition. SM120a and SM121a keep the Sm120 kernel and its two tactics. The public fused-op signature is unchanged.
- The Rust selector reports separate SM100x, SM110, and SM12x backends while requiring the shared grouped symbol and the exact target bit. Unsupported 10.x, 11.x, and 12.x minors preserve the existing expert path.
- The reference fixture quantizes independently for every expert plane and covers pair counts 63, 64, and 65; top-k 1 and 8; duplicate, empty, and uneven expert routes; and GeGLU and SwiGLU activation.
- Gemma 4 retains the measured down-scale headroom established by #4493 as a model-local value. It is not promoted to a generic routed-expert default, and no automatic FP4 policy changes.

## Verification and limits

On an NVIDIA GB10 (SM121), CUDA 13.0.88, the authorized narrow `mlxcel-core` CUDA test binary compiled for architecture 121. Under the mandatory GPU lock and with one test thread, the route-boundary oracle passed, the strict quantize-like-the-kernels reference passed, the #4493 out-of-range headroom regression passed, and the runtime capability probe reported the real linked build without launching an expert projection. Exact-target capability tests also passed.

The final shared CUDA source was compiled directly for SM100a, SM103a, and SM110a by taking the generated compilation command, replacing only the architecture image, target definition, output, and dependency flags. Independent `cuobjdump --dump-sass` inspection found eight native block-scaled `UTCOMMA` instructions in each object. The first observed forms were `UTCOMMA.4X` for SM100a, `UTCOMMA.BLOCK16` for SM103a, and `UTCOMMA.4X` for SM110a.

SM100a, SM103a, and SM110a hardware was unavailable, so the direct compilation and SASS evidence is not a runtime correctness or performance claim for SM10/SM11. A real-checkpoint teacher-forced logit trace was not run in this unit; the parent epic owns that acceptance. Root-crate Gemma and switch-layer tests, a broad suite, release build, Clippy run, and other CUDA targets were not run. SM121 is the only runtime-tested target.

## Learning points

Exact-image capability must be tracked independently from symbol linkage and device identity. Native instructions in a cubin prove that the intended architecture-specific source compiled, but only matching hardware can validate launch behavior and performance. Keeping route construction and numerical policy shared while isolating the grouped GEMM type makes this boundary auditable.

## Change summary and follow-up

The PR adds exact SM100a, SM103a, and SM110a routed registrations, a shared Sm100 grouped NVFP4 projection, exact capability resolution, generalized numerical fixtures, sanitizer metadata retention, SASS evidence, attribution, and documentation. It preserves the SM120/SM121 path, the flag-off fallback, #4493 behavior, and all automatic defaults.

The epic acceptance batch should run teacher-forced traces on real checkpoints and execute the grouped route on B200 and B300 before making hardware-performance claims or considering any automatic enablement. SM110 runtime acceptance likewise remains open until matching hardware is available.

GB10 real-checkpoint comparison at e2bfe7149 used Gemma 4 26B-A4B IT NVFP4 on the README at abc520dab, TF32 disabled, two 512-position chunks, top 8. Auto ran W4A16 with 0/1,024 top-1 differences against e8b07ca23. Forced W4A4 traced `fused_moe_sm12x` handling 513 rows. It changed 237/1,024 top-1 tokens, including 46/630 with a reference margin of at least 2. The largest flipped margin was 9.0. Both runs had zero non-finite values. Forced output matched 46714de31 byte for byte. Keep auto unchanged pending quality qualification.
