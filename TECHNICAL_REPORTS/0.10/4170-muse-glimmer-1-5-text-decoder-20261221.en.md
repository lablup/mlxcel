# Technical Report: PR #4170 - Muse Glimmer 1.5 text decoder

**Date**: 2026-12-21
**Status**: Complete (closes #4129, part of epic #4136)
**Languages**: Rust, Markdown
**Risk Level**: Medium (new load path and numerics for 1.5; Glimmer 1.0 takes none of the new branches and was checked byte-identical)

## Executive Summary

`meta-models/Muse-Glimmer-1.5-30B-INT4` now loads straight from its packed INT4 release and decodes with the ExecuTorch reference numerics. Against the reference's eager decoder on 256 teacher-forced positions, mlxcel agrees on the top token at every position where the reference's top-two gap is at least 2, and the logit delta on the reference's choice has a median of 0.149. Glimmer 1.0 output is byte-identical to main. Decode runs at about 24 tok/s on M3 Ultra, against 37 tok/s for 1.0 4-bit.

## 1. Problem

Glimmer 1.5 ships as quantization-aware-trained INT4 weights with INT8 activation fake quant, FP32 norm and SwiGLU arithmetic, and a 4-bit round trip on the global layers' K/V. Loading it as 1.0, as mlx-vlm does with BF16-derived conversions, drops all of that and drifts from the trained model.

## 2. Technical Decisions

- **Detection.** A checkpoint is 1.5 when `quantization_config.quant_method` is `fractional_q4` and `qat_quantization_spec.json` is present, checked as the reference converter checks it. It detects as the text-only `MuseGlimmer` type; the VLM loader refuses 1.5 by name until the vision encoder lands (#4130).
- **Direct load.** The packed uint8 codes are viewed as uint32, which is MLX's affine 4-bit layout. Each 256-wide FP16 scale and offset becomes two 128-wide groups with FP32 scale and `bias = offset * scale`, so weights dequantize bit-exactly to the trained values. No conversion step.
- **Numerics** (`MuseNumerics`): per-token INT8 activation fake quant with BF16 projection outputs, FP32 norm gains `bf16(bf16(w) + 1)` rounded once, SwiGLU in FP32 rounded once, query scale before RoPE, BF16 logits with the softcap in FP32. The residual stream stays BF16 by default, as in the reference.
- **Global-layer K/V.** `fractional_q4_qdq` (groups of 32) runs on the 13 global layers only, as a plain function on the attention path, so #4134 can swap it for real 4-bit storage. K groups dims by rotary halves to match the reference's interleaved Q/K row layout.
- **Drafter.** The 1.5 assistant is a DFlash2 drafter. Server startup refuses any DFlash2 drafter on Glimmer by name and points to #4133; the v1 assistant path never sees it.
- **reasoning_effort xhigh** reaches the 1.5 chat template through the existing kwargs path; a pinned template fixture covers it.

## 3. Review Findings

- **Correctness, HIGH, fixed.** The global-layer K round trip grouped dims in the wrong order for the reference's interleaved layout.
- **Correctness, MEDIUM, fixed.** With `residual_fp32`, the embedding now rounds to BF16 first, as the reference does.
- **Security, HIGH, fixed.** An odd K/V group size in the QAT spec would abort at the first forward; it is refused at load. Zero-width packed codes and a 0-d norm weight are refused too.

## 4. Verification (M3 Ultra, Metal)

- Reference: ExecuTorch 3c0b0e2a0c eager decoder on CPU torch with the release weights. 0 of 80 decided positions disagree on top-1; 17 of 256 overall, all with the reference's top two within 1.011. Perplexity 8.13 (reference) vs 8.52. The same build's prefill and decode paths differ from each other by a similar amount, so the gap is at the rounding floor.
- Greedy, 16 tokens: 2 of 3 prompts match the reference; the third diverges at a token where the reference's top-two gap is 0.058.
- Glimmer 1.0: teacher-forced logit trace (256 positions, top-8 and NLL) byte-identical between main and the branch; greedy CLI output identical.
- Tests: `muse_glimmer` 142, `detection` 322, `batched_decode_coverage_tests` 14, `mlx_test_guard_coverage` 6, `check_used_by.py`, fmt, clippy `-D warnings`. Re-run after merging main (which brought #4171) before merge.

## 5. Known Limits

- 1.5 conversions made from BF16 weights (for example affine group-64 MLX conversions with no QAT spec) carry no 1.5 marker and load with 1.0 numerics.
- Decode is slower than 1.0 because of the extra elementwise launches for the fake-quant and FP32 chains; fusing them is a follow-up.
- NVFP4 is out of scope (the reference exports it for CUDA only). CUDA and Linux were not run.
