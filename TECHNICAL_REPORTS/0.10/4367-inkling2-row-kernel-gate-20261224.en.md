# Technical Report: PR #4367 - Gate the Inkling 2 exactness claim on the row kernel

**Date**: 2026-12-24
**Status**: Complete, report recorded before merge (closes #4205)
**Languages**: Rust, documentation
**Risk Level**: Low (off Metal, prompt lookup is now refused on Inkling 2; Metal is unchanged at the default setting)

## Executive Summary

Inkling 2 claimed on every host that a speculative verify block is byte-identical to single-token decode. The claim depends on the row-invariant matvec, which exists only on Metal. On CUDA the block diverges at every width measured, so the model now makes the claim only where that kernel runs. Off Metal, prompt lookup is refused and a DSpark burst keeps its requested width.

## 1. Problem Statement

The model decided its row kernel from `MLXCEL_INKLING2_KERNELS` alone and returned `true` for both `supports_speculative_verify_rewind` and `exact_at_every_verify_width`. The first flag admits prompt lookup, which has no exactness probe. The second lets the DSpark round loop choose widths that the probe never checked. PR #4137 fixed the same problem in Inkling 1.

## 2. Measurements

GB10, `probe_block_chain_exactness`. The issue required measuring first and gating only if a width diverged. Every verdict is a divergence at block position 0, with the same byte counts whether the variable is unset or `0`.

| Model | Bytes per position | Differing bytes at width 2 / 4 / 8 / 16 |
|---|---|---|
| Tiny, 1 pass | 120 | 23 / 27 / 25 / 26 |
| Tiny, 3 passes | 120 | 25 / 28 / 31 / 32 |
| `inkling-2-mini` (native) | 800,232 | 551,417 / 551,417 / 459,064 / 459,064 |
| `inkling-2-mini-4bit` | 400,116 | 71,838 / 71,838 / 91,165 / 91,165 |

The PR body lists the first diverging layer for each case.

The divergence reaches the output. Without the gate, 200 greedy tokens from native Mini with `--prompt-lookup` differ from plain decode. The 4-bit model gave the same text on the one prompt tried.

## 3. Technical Decisions

| Option | Assessment |
|---|---|
| Leave the claim and add a CUDA test for equality | Rejected by the measurement: no width is equal |
| Gate on `inkling2_kernels::available()` | Rejected in the issue: exactness depends on the row-invariant matvec, not on the three Mini kernels |
| Make CUDA exact | Out of scope |
| **Adopted: `kernels::enabled() && row_invariant::available()`** | Same gate as Inkling 1. The variable can only turn the kernel off |

## 4. Implementation

| File | Change |
|---|---|
| `src/models/inkling2.rs` | The gate, and `row_kernel_enabled()` |
| `src/models/inkling2/runtime.rs`, `src/models/inkling2_speculative.rs` | Both flags return `row_kernel_enabled()`. The image-language model delegates to them |
| `src/models/inkling2/tiny_tests.rs` | New test for the text and image-language models |
| `src/models/inkling2_speculative_tests.rs` | The Metal exactness test also asserts both flags |
| `src/models/inkling2/exactness_diag_tests.rs` | The tiny diagnostic covers all four widths and prints each verdict |
| `docs/environment-variables.md`, `docs/supported-models.md` | No longer say that a block stays exact with the kernel off |

## 5. Verification

GB10, CUDA.

- The new test fails without the gate and passes with it. Tests matching `inkling`: 220 passed, 4 ignored.
- With the gate, `--prompt-lookup` is refused on both Mini checkpoints, also with `MLXCEL_INKLING2_KERNELS=1`. Plain decode text is the same with and without the gate.
- The bundled DSpark drafter is declined by its probe at width 8, before and after.
- Clippy for the main crate, fmt and the env-var docs check are clean.

## 6. Caveats and Follow-ups

- Off Metal two existing tests expect less: one skips its gate assertions, and one expects no undrafted round. Their Metal expectations are the same.
- Full-model drafters go through the same check, so they are refused in the same cases. A server configured with one leaves chat unavailable at startup.
- With a fixed width, the token budget can still narrow the last blocks of a burst to a width that was not probed. This matters only if the probe passes at the requested width or `MLXCEL_MTP_ALLOW_INEXACT=1` is set. CUDA declines the burst by default.
- The refusal message is the shared one about model-owned caches, as for Inkling 1. It does not name the row kernel.
- Metal, ROCm and CPU were not run, including the assertion added to the Metal exactness test. Inkling 2 Small was not run either: the MLX checkpoints checked are 195 GB or more, and the host has 121 GB of memory.
