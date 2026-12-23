# Technical Report: PR #4175 - 4-bit KV storage for Muse Glimmer global layers

**Date**: 2026-12-21
**Status**: Complete (closes #4134, part of epic #4136)
**Languages**: Rust, Markdown
**Risk Level**: Medium (new KV mode and attention path; Glimmer 1.5 global layers switch to it by default, Glimmer 1.0 and every other family keep FP16 unless asked)

## Executive Summary

A new KV mode, `q4` (`--kv-cache-mode q4`, or `--cache-type-k q4 --cache-type-v q4`), stores K/V as 4-bit codes in groups of 32 with an FP16 scale and zero point per group, the `q4_gs32_zpf16` format muse-inference uses on Metal. Muse Glimmer applies it to its 13 global layers and keeps the sliding layers FP16, so global-layer K/V drops to 31% of FP16 (1.70 GB to 0.53 GB at 128k). Glimmer 1.5 stores Q4 by default because the format is exactly its trained K/V round trip; 1.0 uses it only when asked.

## 1. Problem

Glimmer's 13 global layers hold the whole context, so their FP16 K/V dominates cache memory at long context. Glimmer 1.5 also runs a separate 4-bit round trip on those layers (added in #4170), which costs time without saving any memory.

## 2. Technical Decisions

- **Codec.** `src/lib/mlxcel-core/src/cache/q4_kv.rs` packs codes in the layout MLX's dequantize and quantized_matmul kernels read, so attention reads the packed rows without a custom kernel.
- **Storage reuses the Int8 slots** of `KVCache`, so trim, front trim, gather, detach and prompt-cache snapshots carry Q4 rows with no new code. Snapshots use mode tag 7 and are width-checked on restore.
- **Attention.** Decode steps and verify blocks of up to 16 rows use one quantized_matmul per row (`cache/q4_attention.rs`), so a verify block is bit-identical to the same tokens decoded one at a time and the DFlash exactness probe keeps holding. Prefill chunks dequantize the window in f32.
- **One per-layer table** (`src/models/muse_glimmer_kv_modes.rs`) feeds every Glimmer cache builder: scheduler state, CLI fallback, DFlash verify caches and batched DFlash stacking.
- **Glimmer 1.5.** Global layers store Q4 under every table and skip the separate round trip. K stays in the reference's interleaved grouping and Q gets the same permutation, which leaves every Q.K product unchanged.
- **Other families** resolve `q4` to FP16 with a warning.
- **Dropped approaches.** Dequantizing the whole window every decode step raised 128k peak memory 3.3 GB above FP16 and slowed decode 15 to 25%. A batched multi-row quantized_matmul took 5.2 ms per layer at 128k against 0.46 ms for one product per row.

## 3. Measurements (M3 Ultra, `mlxcel-bench-decode`, 64 decode tokens)

| Model, context | KV | Global KV | Decode tok/s | MLX peak |
|---|---|---|---|---|
| 1.0, 32k | fp16 / q4 | 0.44 / 0.14 GB | 33.74 / 32.91 | 17.02 / 16.76 GB |
| 1.0, 128k | fp16 / q4 | 1.70 / 0.53 GB | 29.68 / 26.46 | 18.43 / 18.90 GB |
| 1.5, 32k | before / q4 | 0.44 / 0.14 GB | 24.36 / 23.69 | 17.98 / 17.70 GB |
| 1.5, 128k | before / q4 | 1.70 / 0.53 GB | 21.70 / 18.42 | 19.27 / 18.47 GB |

Prefill speed is unchanged. Greedy agreement over 11 prompts (200 tokens, up to about 29k prompt tokens): 1.0 q4 vs fp16 diverges on all 11 after 16 to 58 words, both sides coherent; 1.5 q4 vs before matches exactly on the 29k prompt and diverges on the others at near ties. On 1.5, prefill matches the old round trip bit for bit; decode reads f32-dequantized rows where the old path rounded K/V to BF16 first, so it differs at the ulp level.

## 4. Review and Verification

- pr-reviewer fixed two HIGH issues: the 1.5 prefill fetch was a BF16 ulp off on 37% of elements (now dequantized in f32), and batched DFlash refused to stack Q4 layers.
- pr-security-checker: no CRITICAL or HIGH findings.
- Tests: core `cache::q4` and related (56), lib Glimmer, KV mode, registry, snapshot and prompt-cache selectors (325), `kv_banner`, `cli_help_consistency` (27), `mlx_test_guard_coverage`, `check_used_by.py`, fmt, clippy `-D warnings`. Re-run after merging main (which brought the 1.5 vision encoder, #4177) before merge.

## 5. Known Limits

- 1.0 with q4 is lossy and slower at 128k, and its 128k peak does not drop, so FP16 stays the 1.0 default.
- A 16-row verify block builds an f32 score matrix of about 2 GB per layer at 1M tokens on 1.5; splitting it into sub-blocks or a fused Q4 SDPA kernel would fix this and the per-step scale rebuild that slows 128k decode.
- `kv_arch` and the memory estimate still count Q4 layers as FP16.
- CUDA and Linux were not run.
